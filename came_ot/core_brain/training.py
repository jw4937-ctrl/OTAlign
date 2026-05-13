from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import random
from pathlib import Path
from typing import Literal

import numpy as np
import scanpy as sc
import torch
import torch.nn.functional as F

from .proto_align import CellOTAligner


@dataclass
class DataConfig:
    human_path: str
    mouse_path: str
    joint_path: str
    dataset_col: str = "dataset"
    region_col: str = "region_name"
    celltype_col: str = "celltype"
    sort_by: tuple[str, str] = ("dataset", "region_name")
    human_dataset_name: str = "Human"
    mouse_dataset_name: str = "Mouse"
    max_weight_ratio: float = 0.1
    normalize_features: bool = True
    dtype: str = "float32"


@dataclass
class ModelConfig:
    input_dim: int = 128
    n_pc: int | None = None
    pc_size: int = 64
    init_method: Literal["data", "xavier"] = "data"
    anchor_region_names: list[str] = field(default_factory=list)
    hidden_dim: int = 128
    out_dim: int = 128
    sinkhorn_entropy: float = 0.5
    opt_method: str = "sinkhorn_stabilized"
    rescale_cost: bool = False
    sinkhorn_max_it: int = 1000
    cost_distance: Literal["l2", "dot"] = "l2"
    unbalanced: bool = False
    nce_coef: float = 1.0
    normalize_prototypes_after_init: bool = True


@dataclass
class OptimizerConfig:
    lr_proto: float = 2e-3
    lr_out: float = 5e-3


@dataclass
class TrainConfig:
    mode: Literal["prototype", "alignment"] = "prototype"
    num_epochs: int = 101
    reg_weight: float = 8.0
    grad_clip_norm: float = 1.0
    log_every: int = 1
    print_grad_stats: bool = False


@dataclass
class RuntimeConfig:
    device: str = "cpu"
    seed: int = 42


@dataclass
class ExperimentConfig:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


@dataclass
class SpeciesData:
    features: torch.Tensor
    scope: list[tuple[int, int]]
    abundance: list[np.ndarray]
    region_names: list[str]
    dataset_name: str


@dataclass
class BrainDataBundle:
    adata_joint: object
    adata_sorted: object
    human: SpeciesData
    mouse: SpeciesData


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_serializable_dict(config: ExperimentConfig) -> dict:
    return asdict(config)


def print_experiment_config(config: ExperimentConfig) -> None:
    print("=" * 80)
    print("Experiment Config")
    print("=" * 80)
    print(json.dumps(_to_serializable_dict(config), indent=2, ensure_ascii=False))
    print("=" * 80)


def get_scope_and_abundance(
    sub_adata,
    region_col: str,
    celltype_col: str,
    max_weight_ratio: float = 0.1,
) -> tuple[list[tuple[int, int]], list[np.ndarray], list[str]]:
    regions = sub_adata.obs[region_col].values
    cell_types = sub_adata.obs[celltype_col].values

    scope: list[tuple[int, int]] = []
    abundance_list: list[np.ndarray] = []
    region_names: list[str] = []
    curr = 0

    import itertools

    for region_name, group in itertools.groupby(regions):
        group_list = list(group)
        length = len(group_list)
        scope.append((curr, length))
        region_names.append(region_name)

        region_types = cell_types[curr : curr + length]
        unique_types, counts = np.unique(region_types, return_counts=True)
        type_to_weight = {cell_type: 1.0 / count for cell_type, count in zip(unique_types, counts)}
        weights = np.array([type_to_weight[cell_type] for cell_type in region_types], dtype=np.float64)
        weights = weights / weights.sum()

        if length > 5:
            weights = np.clip(weights, 0, max_weight_ratio)
            weights = weights / weights.sum()

        abundance_list.append(weights)
        curr += length

    return scope, abundance_list, region_names


def _resolve_data_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute() and path.exists():
        return path

    package_root = Path(__file__).resolve().parent.parent
    candidates = [
        Path.cwd() / path,
        package_root / path,
        package_root / "data_brain" / path.name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    searched = [str(candidate) for candidate in candidates]
    raise FileNotFoundError(
        "Could not locate data file: "
        f"{path_str}. Searched: {searched}"
    )


def _resolve_output_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path

    package_root = Path(__file__).resolve().parent.parent
    project_root = package_root.parent

    cwd_candidate = (Path.cwd() / path).resolve()
    try:
        cwd_candidate.relative_to(project_root)
        return cwd_candidate
    except ValueError:
        pass

    normalized_parts = [part for part in path.parts if part not in ("..", ".")]
    normalized_path = Path(*normalized_parts) if normalized_parts else Path(path.name)
    return (project_root / normalized_path).resolve()


def _read_joint_adata(config: DataConfig):
    human_path = _resolve_data_path(config.human_path)
    mouse_path = _resolve_data_path(config.mouse_path)
    joint_path = _resolve_data_path(config.joint_path)

    print(f"[data] human_path={human_path}")
    print(f"[data] mouse_path={mouse_path}")
    print(f"[data] joint_path={joint_path}")

    adata_human = sc.read_h5ad(human_path)
    adata_mouse = sc.read_h5ad(mouse_path)
    adata_joint = sc.read_h5ad(joint_path)

    if adata_joint.n_obs == (adata_mouse.n_obs + adata_human.n_obs):
        adata_joint.obs[config.region_col] = np.concatenate(
            [
                adata_mouse.obs[config.region_col].values,
                adata_human.obs[config.region_col].values,
            ]
        )
        if "acronym" in adata_mouse.obs.columns and "acronym" in adata_human.obs.columns:
            adata_joint.obs["acronym"] = np.concatenate(
                [
                    adata_mouse.obs["acronym"].values,
                    adata_human.obs["acronym"].values,
                ]
            )
    return adata_joint


def _as_tensor(matrix, dtype: str, device: str) -> torch.Tensor:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    np_dtype = np.float32 if dtype == "float32" else np.float64
    tensor = torch.tensor(np.asarray(matrix, dtype=np_dtype))
    return tensor.to(device)


def prepare_brain_data(config: DataConfig, device: str = "cpu") -> BrainDataBundle:
    adata_joint = _read_joint_adata(config)
    adata_sorted = adata_joint[adata_joint.obs.sort_values(list(config.sort_by)).index].copy()

    human_mask = adata_sorted.obs[config.dataset_col] == config.human_dataset_name
    mouse_mask = adata_sorted.obs[config.dataset_col] == config.mouse_dataset_name

    scope_h, abundance_h, region_names_h = get_scope_and_abundance(
        adata_sorted[human_mask],
        region_col=config.region_col,
        celltype_col=config.celltype_col,
        max_weight_ratio=config.max_weight_ratio,
    )
    scope_m, abundance_m, region_names_m = get_scope_and_abundance(
        adata_sorted[mouse_mask],
        region_col=config.region_col,
        celltype_col=config.celltype_col,
        max_weight_ratio=config.max_weight_ratio,
    )

    X_h = _as_tensor(adata_sorted[human_mask].X, dtype=config.dtype, device=device)
    X_m = _as_tensor(adata_sorted[mouse_mask].X, dtype=config.dtype, device=device)

    if config.normalize_features:
        X_h = F.normalize(X_h, p=2, dim=1)
        X_m = F.normalize(X_m, p=2, dim=1)

    return BrainDataBundle(
        adata_joint=adata_joint,
        adata_sorted=adata_sorted,
        human=SpeciesData(
            features=X_h,
            scope=scope_h,
            abundance=abundance_h,
            region_names=region_names_h,
            dataset_name=config.human_dataset_name,
        ),
        mouse=SpeciesData(
            features=X_m,
            scope=scope_m,
            abundance=abundance_m,
            region_names=region_names_m,
            dataset_name=config.mouse_dataset_name,
        ),
    )


def build_anchor_regions(
    features: torch.Tensor,
    scope: list[tuple[int, int]],
    region_names: list[str],
    anchor_region_names: list[str],
) -> list[torch.Tensor]:
    anchor_regions: list[torch.Tensor] = []
    for name in anchor_region_names:
        if name not in region_names:
            print(f"[anchor] skip missing region: {name}")
            continue
        idx = region_names.index(name)
        start, length = scope[idx]
        anchor_regions.append(features.narrow(0, start, length))
        print(f"[anchor] use region={name} cells={length}")

    if not anchor_regions:
        raise ValueError("No valid anchor regions were found. Check model.anchor_region_names.")
    return anchor_regions


def build_model(config: ModelConfig, human_data: SpeciesData, device: str = "cpu") -> CellOTAligner:
    anchor_regions = None
    if config.init_method == "data":
        anchor_regions = build_anchor_regions(
            human_data.features,
            human_data.scope,
            human_data.region_names,
            config.anchor_region_names,
        )

    model = CellOTAligner(
        input_dim=config.input_dim,
        n_pc=config.n_pc,
        pc_size=config.pc_size,
        init_method=config.init_method,
        anchor_regions=anchor_regions,
        hidden_dim=config.hidden_dim,
        out_dim=config.out_dim,
        sinkhorn_entropy=config.sinkhorn_entropy,
        opt_method=config.opt_method,
        rescale_cost=config.rescale_cost,
        sinkhorn_max_it=config.sinkhorn_max_it,
        cost_distance=config.cost_distance,
        unbalanced=config.unbalanced,
        nce_coef=config.nce_coef,
    ).to(device)

    if config.normalize_prototypes_after_init:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "pc_list" in name:
                    param.copy_(F.normalize(param, p=2, dim=1))
    return model


def build_optimizer(model: CellOTAligner, config: OptimizerConfig) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        [
            {
                "params": [param for name, param in model.named_parameters() if "pc_list" in name],
                "lr": config.lr_proto,
            },
            {
                "params": [param for name, param in model.named_parameters() if "W_out" in name or "W_dist_h" in name],
                "lr": config.lr_out,
            },
        ]
    )


def hoyer_sparsity(x: torch.Tensor) -> float:
    if x.dim() == 1:
        x = x.unsqueeze(0)
    n_features = x.shape[1]
    sqrt_n = torch.sqrt(torch.tensor(float(n_features), device=x.device))
    l1 = torch.norm(x, p=1, dim=1)
    l2 = torch.norm(x, p=2, dim=1)
    sparsity = (sqrt_n - l1 / (l2 + 1e-9)) / (sqrt_n - 1)
    return sparsity.mean().item()


def prototype_center_regularization(model: CellOTAligner) -> torch.Tensor:
    centers = torch.stack([prototype.mean(dim=0) for prototype in model.pc_list])
    centers = F.normalize(centers, p=2, dim=1)
    sim_matrix = torch.mm(centers, centers.t())
    eye = torch.eye(model.n_pc, device=sim_matrix.device)
    return torch.mean((sim_matrix - eye) ** 2)


def _collect_grad_stats(model: CellOTAligner) -> dict[str, float]:
    proto_grads = [
        param.grad.norm().item()
        for name, param in model.named_parameters()
        if "pc_list" in name and param.grad is not None
    ]
    out_grads = [
        param.grad.norm().item()
        for name, param in model.named_parameters()
        if ("W_out" in name or "W_dist_h" in name) and param.grad is not None
    ]
    return {
        "proto_grad": float(sum(proto_grads) / len(proto_grads)) if proto_grads else 0.0,
        "out_grad": float(sum(out_grads) / len(out_grads)) if out_grads else 0.0,
    }


def train_step(
    model: CellOTAligner,
    optimizer: torch.optim.Optimizer,
    data: SpeciesData,
    train_config: TrainConfig,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad()

    details = model(
        data.features,
        data.scope,
        abundance_weights=data.abundance,
        phase=train_config.mode,
        return_details=True,
    )

    reg_loss = prototype_center_regularization(model)
    primary_key = "nce_loss" if train_config.mode == "prototype" else "ot_loss"
    primary_loss = details[primary_key]
    total_loss = primary_loss + train_config.reg_weight * reg_loss

    if torch.isnan(total_loss):
        raise ValueError("NaN detected in total_loss.")

    total_loss.backward()
    grad_stats = _collect_grad_stats(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_config.grad_clip_norm)
    optimizer.step()

    metrics = {
        "total_loss": float(total_loss.item()),
        "primary_loss": float(primary_loss.item()),
        "ot_loss": float(details["ot_loss"].item()),
        "nce_loss": float(details["nce_loss"].item()),
        "reg_loss": float(reg_loss.item()),
        "sparsity": float(hoyer_sparsity(details["prob_fingerprints"])),
        "proto_grad": grad_stats["proto_grad"],
        "out_grad": grad_stats["out_grad"],
    }

    if train_config.print_grad_stats:
        print(
            "[grad]"
            f" proto={metrics['proto_grad']:.6f}"
            f" out={metrics['out_grad']:.6f}"
        )
    return metrics


def log_epoch(epoch: int, mode: str, dataset_name: str, metrics: dict[str, float]) -> None:
    print(
        f"[epoch {epoch:03d}]"
        f" mode={mode}"
        f" dataset={dataset_name}"
        f" total={metrics['total_loss']:.6f}"
        f" primary={metrics['primary_loss']:.6f}"
        f" ot={metrics['ot_loss']:.6f}"
        f" nce={metrics['nce_loss']:.6f}"
        f" reg={metrics['reg_loss']:.6f}"
        f" sparsity={metrics['sparsity']:.6f}"
        f" grad_proto={metrics['proto_grad']:.6f}"
        f" grad_out={metrics['out_grad']:.6f}"
    )


def train_model(
    model: CellOTAligner,
    optimizer: torch.optim.Optimizer,
    data: SpeciesData,
    train_config: TrainConfig,
) -> list[dict[str, float]]:
    print("-" * 80)
    print(
        f"Training start | mode={train_config.mode} | dataset={data.dataset_name}"
        f" | epochs={train_config.num_epochs}"
    )
    print("-" * 80)

    history: list[dict[str, float]] = []
    for epoch in range(train_config.num_epochs):
        metrics = train_step(model, optimizer, data, train_config)
        metrics["epoch"] = epoch
        history.append(metrics)
        if epoch % train_config.log_every == 0:
            log_epoch(epoch, train_config.mode, data.dataset_name, metrics)
    return history


def alternating_train_model(
    model: CellOTAligner,
    optimizer: torch.optim.Optimizer,
    human_data: SpeciesData,
    mouse_data: SpeciesData,
    train_config: TrainConfig,
) -> list[dict[str, float]]:
    print("-" * 80)
    print(
        f"Alternating training start | mode={train_config.mode}"
        f" | human={human_data.dataset_name} | mouse={mouse_data.dataset_name}"
        f" | epochs={train_config.num_epochs}"
    )
    print("-" * 80)

    history: list[dict[str, float]] = []
    for epoch in range(train_config.num_epochs):
        human_metrics = train_step(model, optimizer, human_data, train_config)
        mouse_metrics = train_step(model, optimizer, mouse_data, train_config)
        epoch_metrics = {
            "epoch": epoch,
            "human_total_loss": human_metrics["total_loss"],
            "mouse_total_loss": mouse_metrics["total_loss"],
            "human_primary_loss": human_metrics["primary_loss"],
            "mouse_primary_loss": mouse_metrics["primary_loss"],
            "human_sparsity": human_metrics["sparsity"],
            "mouse_sparsity": mouse_metrics["sparsity"],
        }
        history.append(epoch_metrics)
        if epoch % train_config.log_every == 0:
            print(
                f"[epoch {epoch:03d}]"
                f" mode={train_config.mode}"
                f" human_total={human_metrics['total_loss']:.6f}"
                f" mouse_total={mouse_metrics['total_loss']:.6f}"
                f" human_primary={human_metrics['primary_loss']:.6f}"
                f" mouse_primary={mouse_metrics['primary_loss']:.6f}"
                f" human_sparsity={human_metrics['sparsity']:.6f}"
                f" mouse_sparsity={mouse_metrics['sparsity']:.6f}"
            )
    return history


def save_checkpoint(model: CellOTAligner, save_path: str) -> None:
    path = _resolve_output_path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Checkpoint saved to: {path}")


def setup_experiment(config: ExperimentConfig) -> tuple[BrainDataBundle, CellOTAligner, torch.optim.Optimizer]:
    set_seed(config.runtime.seed)
    print_experiment_config(config)
    data_bundle = prepare_brain_data(config.data, device=config.runtime.device)
    model = build_model(config.model, data_bundle.human, device=config.runtime.device)
    optimizer = build_optimizer(model, config.optimizer)

    print(
        f"Prepared data | human_regions={len(data_bundle.human.scope)}"
        f" | mouse_regions={len(data_bundle.mouse.scope)}"
        f" | prototypes={model.n_pc}"
        f" | device={config.runtime.device}"
    )
    return data_bundle, model, optimizer
