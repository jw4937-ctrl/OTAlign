from __future__ import annotations

from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
import umap.umap_ as umap
from typing import Sequence, Iterable

SUPER_GROUPS_HUMAN = {
    "Hippocampus & Thalamus": [
        "CA1 field",
        "CA2 field",
        "CA3 field",
        "CA4 field",
        "thalamus",
        "hypothalamus",
        "amygdala",
        "caudate nucleus",
        "putamen",
        "dentate gyrus",
        "subiculum",
        "nucleus accumbens",
        "globus pallidus",
    ],
    "Cortex": [
        "precentral gyrus",
        "postcentral gyrus",
        "superior temporal gyrus",
        "lingual gyrus",
        "precuneus",
        "superior frontal gyrus",
        "occipital pole",
        "middle frontal gyrus",
        "inferior frontal gyrus",
        "middle temporal gyrus",
        "inferior temporal gyrus",
        "fusiform gyrus",
        "insula",
        "cingulate gyrus",
        "frontal pole",
        "orbital gyrus",
        "cuneus",
        "paracentral lobule",
    ],
    "Limbic & Ventral": [
        "piriform cortex",
        "claustrum",
        "parahippocampal gyrus",
        "planum polare",
        "septal nuclei",
        "substantia innominata",
    ],
    "Brainstem & Cerebellum": [
        "superior colliculus",
        "pons",
        "myelencephalon",
        "midbrain tegmentum",
        "cerebellar nuclei",
        "vermal",
        "III",
        "IV",
        "V",
        "VI",
        "VII",
        "VIII",
        "IX",
        "X",
        "crus",
    ],
}

SUPER_GROUPS_MOUSE = {
    "Hippocampus & Thalamus": [
        "Field CA",
        "Dentate gyrus",
        "Subiculum",
        "Presubiculum",
        "Postsubiculum",
        "Parasubiculum",
        "Thalamus",
        "Hypothalamus",
        "Caudoputamen",
        "Pallidum",
        "Striatum",
        "amygdalar",
        "Fasciola cinerea",
        "Induseum griseum",
    ],
    "Cortex": [
        "area",
        "areas",
        "Visual",
        "somatosensory",
        "motor",
        "Auditory",
        "insular",
        "cingulate",
        "Orbital",
        "association",
        "Prelimbic",
        "Infralimbic",
        "Entorhinal",
        "Perirhinal",
        "Ectorhinal",
        "Gustatory",
        "Visceral",
        "Retrosplenial",
    ],
    "Limbic & Ventral": [
        "olfactory",
        "Piriform",
        "septal",
        "Claustrum",
        "Endopiriform",
        "Taenia tecta",
        "Nucleus of the lateral olfactory tract",
    ],
    "Brainstem & Cerebellum": [
        "Pons",
        "Medulla",
        "Midbrain",
        "Cerebellum",
        "lobule",
        "Culmen",
        "Flocculus",
        "Barringtons nucleus",
    ],
}

DEFAULT_GROUP_ORDER = [
    "Hippocampus & Thalamus",
    "Cortex",
    "Limbic & Ventral",
    "Brainstem & Cerebellum",
    "Others",
]


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def get_prototype_centers(model) -> np.ndarray:
    """Aggregate and normalize prototype centers from `model.pc_list`."""
    model.eval()
    with torch.no_grad():
        p_centers = torch.stack([p.mean(0) for p in model.pc_list])
        p_centers = F.normalize(p_centers, p=2, dim=1)
    return p_centers.detach().cpu().numpy()


def get_super_group(
    region_name: str,
    super_groups: dict[str, Sequence[str]] | None = None,
) -> str:
    super_groups = SUPER_GROUPS_HUMAN if super_groups is None else super_groups
    region_name = str(region_name)
    for group, regions in super_groups.items():
        for candidate in regions:
            if candidate.lower() in region_name.lower():
                return group
    return "Others"


def get_mouse_super_group(region_name: str) -> str:
    region_name = str(region_name)
    r_lower = region_name.lower()

    for group, keywords in SUPER_GROUPS_MOUSE.items():
        for keyword in keywords:
            if keyword.lower() in r_lower:
                return group

    if any(x in r_lower for x in ["fiber tracts", "ventricular", "undefined"]):
        return "Others"

    return "Others"


def build_super_group_labels(
    scope_h: Iterable[Sequence[int]],
    h_region_names: Sequence[str],
    super_groups: dict[str, Sequence[str]] | None = None,
) -> np.ndarray:
    scope_h = list(scope_h)
    if len(scope_h) != len(h_region_names):
        raise ValueError(
            f"`scope_h` 和 `h_region_names` 长度不一致: "
            f"{len(scope_h)} vs {len(h_region_names)}"
        )

    full_super_labels = []
    for i, (_, length) in enumerate(scope_h):
        group_name = get_super_group(h_region_names[i], super_groups=super_groups)
        full_super_labels.extend([group_name] * int(length))

    return np.asarray(full_super_labels, dtype=object)


def build_mouse_super_group_labels(
    scope_m: Iterable[Sequence[int]],
    m_region_names: Sequence[str],
) -> np.ndarray:
    scope_m = list(scope_m)
    if len(scope_m) != len(m_region_names):
        raise ValueError(
            f"`scope_m` 和 `m_region_names` 长度不一致: "
            f"{len(scope_m)} vs {len(m_region_names)}"
        )

    full_super_labels = []
    for i, (_, length) in enumerate(scope_m):
        group_name = get_mouse_super_group(m_region_names[i])
        full_super_labels.extend([group_name] * int(length))

    return np.asarray(full_super_labels, dtype=object)

def build_mouse_region_super_group(m_region_names: Sequence[str]) -> np.ndarray:
    super_group_labels = []
    
    # 遍历每个脑区，获取对应大类
    for region in m_region_names:
        # 直接调用你已有的 get_super_group 函数
        group = get_mouse_super_group(region)
        super_group_labels.append(group)
    
    return np.asarray(super_group_labels, dtype=object)

def build_human_region_super_group(h_region_names: Sequence[str]) -> np.ndarray:
    super_group_labels = []
    
    # 遍历每个脑区，获取对应大类
    for region in h_region_names:
        # 直接调用你已有的 get_super_group 函数
        group = get_super_group(region, super_groups=SUPER_GROUPS_HUMAN)
        super_group_labels.append(group)
    
    return np.asarray(super_group_labels, dtype=object)
     


def plot_human_umap(
    X_h_norm,
    scope_h: Iterable[Sequence[int]],
    h_region_names: Sequence[str],
    *,
    p_centers=None,
    model=None,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    random_state: int = 42,
    figsize: tuple[float, float] = (12, 9),
    palette: str = "Set2",
    point_size: float = 10,
    alpha: float = 0.4,
    title: str = "UMAP: Human Brain Regions",
    super_groups: dict[str, Sequence[str]] | None = None,
    group_order: Sequence[str] | None = None,
    prototype_label: str = "Prototypes",
    prototype_color: str = "red",
    prototype_marker: str = "*",
    prototype_size: float = 100,
    prototype_edgecolor: str = "black",
    prototype_linewidth: float = 1.5,
    annotate_prototypes: bool = True,
    annotation_offset: tuple[float, float] = (0.15, 0.15),
    annotation_fontsize: float = 7,
    ax=None,
    show: bool = True,
):
    """
    Plot a single-species UMAP colored by human brain super-groups.

    Parameters
    ----------
    X_h_norm
        Human feature matrix of shape (n_samples, n_features). Accepts numpy array
        or torch tensor.
    scope_h
        Region scope list. Each item should be `(start, length)`.
    h_region_names
        Region name for each scope entry.
    p_centers
        Prototype centers of shape (n_prototypes, n_features). If not provided,
        `model` will be used to compute them from `model.pc_list`.
    model
        Model containing `pc_list`, used only when `p_centers` is not provided.

    Returns
    -------
    fig, ax, embedding, feat_emb, proto_emb, full_super_labels
    """
    h_feat = _to_numpy(X_h_norm)
    if h_feat.ndim != 2:
        raise ValueError(f"`X_h_norm` 必须是二维矩阵，当前 shape={h_feat.shape}")

    if p_centers is None:
        if model is None:
            raise ValueError("请提供 `p_centers`，或提供包含 `pc_list` 的 `model`。")
        p_centers = get_prototype_centers(model)
    else:
        p_centers = _to_numpy(p_centers)

    if p_centers.ndim != 2:
        raise ValueError(f"`p_centers` 必须是二维矩阵，当前 shape={p_centers.shape}")
    if h_feat.shape[1] != p_centers.shape[1]:
        raise ValueError(
            f"`X_h_norm` 和 `p_centers` 特征维度不一致: "
            f"{h_feat.shape[1]} vs {p_centers.shape[1]}"
        )

    full_super_labels = build_super_group_labels(
        scope_h,
        h_region_names,
        super_groups=super_groups,
    )
    if len(full_super_labels) != len(h_feat):
        raise ValueError(
            f"`scope_h` 展开后的样本数与 `X_h_norm` 行数不一致: "
            f"{len(full_super_labels)} vs {len(h_feat)}"
        )

    if np.isnan(h_feat).any() or np.isnan(p_centers).any():
        raise ValueError("`X_h_norm` 或 `p_centers` 中包含 NaN，无法计算 UMAP。")

    combined = np.vstack([h_feat, p_centers])

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
    )
    embedding = reducer.fit_transform(combined)
    feat_emb = embedding[: len(h_feat)]
    proto_emb = embedding[len(h_feat) :]

    group_order = list(DEFAULT_GROUP_ORDER if group_order is None else group_order)
    for label in np.unique(full_super_labels):
        if label not in group_order:
            group_order.append(label)

    group_palette = sns.color_palette(palette, len(group_order))
    group_to_color = dict(zip(group_order, group_palette))

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for group in group_order:
        mask = full_super_labels == group
        if mask.any():
            ax.scatter(
                feat_emb[mask, 0],
                feat_emb[mask, 1],
                c=[group_to_color[group]],
                s=point_size,
                alpha=alpha,
                label=group,
                edgecolors="none",
            )

    ax.scatter(
        proto_emb[:, 0],
        proto_emb[:, 1],
        c=prototype_color,
        marker=prototype_marker,
        s=prototype_size,
        label=prototype_label,
        edgecolor=prototype_edgecolor,
        linewidth=prototype_linewidth,
        zorder=30,
    )

    if annotate_prototypes:
        dx, dy = annotation_offset
        for i in range(len(proto_emb)):
            ax.text(
                proto_emb[i, 0] + dx,
                proto_emb[i, 1] + dy,
                str(i),
                fontsize=annotation_fontsize,
                fontweight="bold",
                zorder=31,
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.5),
            )

    ax.set_title(title)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax, embedding, feat_emb, proto_emb, full_super_labels


def plot_mouse_umap(
    X_m_norm,
    scope_m: Iterable[Sequence[int]],
    m_region_names: Sequence[str],
    *,
    p_centers=None,
    model=None,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    random_state: int = 42,
    figsize: tuple[float, float] = (12, 9),
    palette: str = "Set2",
    point_size: float = 10,
    alpha: float = 0.4,
    title: str = "UMAP: Mouse Brain Regions",
    group_order: Sequence[str] | None = None,
    prototype_label: str = "Prototypes",
    prototype_color: str = "red",
    prototype_marker: str = "*",
    prototype_size: float = 100,
    prototype_edgecolor: str = "black",
    prototype_linewidth: float = 1.5,
    annotate_prototypes: bool = True,
    annotation_offset: tuple[float, float] = (0.15, 0.15),
    annotation_fontsize: float = 7,
    ax=None,
    show: bool = True,
):
    """Plot a single-species mouse UMAP with prototypes."""
    m_feat = _to_numpy(X_m_norm)
    if m_feat.ndim != 2:
        raise ValueError(f"`X_m_norm` 必须是二维矩阵，当前 shape={m_feat.shape}")

    if p_centers is None:
        if model is None:
            raise ValueError("请提供 `p_centers`，或提供包含 `pc_list` 的 `model`。")
        p_centers = get_prototype_centers(model)
    else:
        p_centers = _to_numpy(p_centers)

    if p_centers.ndim != 2:
        raise ValueError(f"`p_centers` 必须是二维矩阵，当前 shape={p_centers.shape}")
    if m_feat.shape[1] != p_centers.shape[1]:
        raise ValueError(
            f"`X_m_norm` 和 `p_centers` 特征维度不一致: "
            f"{m_feat.shape[1]} vs {p_centers.shape[1]}"
        )

    full_super_labels = build_mouse_super_group_labels(scope_m, m_region_names)
    if len(full_super_labels) != len(m_feat):
        raise ValueError(
            f"`scope_m` 展开后的样本数与 `X_m_norm` 行数不一致: "
            f"{len(full_super_labels)} vs {len(m_feat)}"
        )

    if np.isnan(m_feat).any() or np.isnan(p_centers).any():
        raise ValueError("`X_m_norm` 或 `p_centers` 中包含 NaN，无法计算 UMAP。")

    combined = np.vstack([m_feat, p_centers])

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
    )
    embedding = reducer.fit_transform(combined)
    feat_emb = embedding[: len(m_feat)]
    proto_emb = embedding[len(m_feat) :]

    group_order = list(DEFAULT_GROUP_ORDER if group_order is None else group_order)
    for label in np.unique(full_super_labels):
        if label not in group_order:
            group_order.append(label)

    group_palette = sns.color_palette(palette, len(group_order))
    group_to_color = dict(zip(group_order, group_palette))

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for group in group_order:
        mask = full_super_labels == group
        if mask.any():
            ax.scatter(
                feat_emb[mask, 0],
                feat_emb[mask, 1],
                c=[group_to_color[group]],
                s=point_size,
                alpha=alpha,
                label=group,
                edgecolors="none",
            )

    ax.scatter(
        proto_emb[:, 0],
        proto_emb[:, 1],
        c=prototype_color,
        marker=prototype_marker,
        s=prototype_size,
        label=prototype_label,
        edgecolor=prototype_edgecolor,
        linewidth=prototype_linewidth,
        zorder=30,
    )

    if annotate_prototypes:
        dx, dy = annotation_offset
        for i in range(len(proto_emb)):
            ax.text(
                proto_emb[i, 0] + dx,
                proto_emb[i, 1] + dy,
                str(i),
                fontsize=annotation_fontsize,
                fontweight="bold",
                zorder=31,
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.5),
            )

    ax.set_title(title)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax, embedding, feat_emb, proto_emb, full_super_labels



def plot_joint_species_umap(
    X_h_norm, scope_h, h_region_names,
    X_m_norm, scope_m, m_region_names,
    *,
    p_centers=None,
    model=None,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    random_state: int = 42,
    figsize: tuple[float, float] = (14, 10),
    palette: str = "Set2",
    point_size: float = 8,
    alpha_h: float = 0.3, # 人类点透明度
    alpha_m: float = 0.5, # 小鼠点透明度
    title: str = "Joint UMAP: Human vs Mouse Alignment",
    group_order: Sequence[str] | None = None,
    annotate_prototypes: bool = True,
    show: bool = True,
):
    """
    联合绘制人鼠 UMAP。
    人类：圆形标记 (o)
    小鼠：叉号标记 (x)
    """
    # 1. 准备数据
    h_feat = _to_numpy(X_h_norm)
    m_feat = _to_numpy(X_m_norm)
    if p_centers is None:
        p_centers = get_prototype_centers(model)
    p_centers = _to_numpy(p_centers)

    # 2. 生成统一的 Super-group 标签
    # 这里假设你已经有了 build_super_group_labels 函数
    h_labels = build_super_group_labels(scope_h, h_region_names)
    m_labels = build_mouse_super_group_labels(scope_m, m_region_names)

    # 3. 合并所有特征进行统一降维
    n_h, n_m, n_p = len(h_feat), len(m_feat), len(p_centers)
    combined = np.vstack([h_feat, m_feat, p_centers])

    reducer = umap.UMAP(
        n_neighbors=n_neighbors, min_dist=min_dist,
        metric=metric, random_state=random_state
    )
    embedding = reducer.fit_transform(combined)

    # 拆分嵌入结果
    h_emb = embedding[:n_h]
    m_emb = embedding[n_h : n_h + n_m]
    p_emb = embedding[n_h + n_m :]

    # 4. 颜色与图例准备
    all_labels = np.unique(np.concatenate([h_labels, m_labels]))
    if group_order is None:
        group_order = [g for g in ["Cortex", "Hippocampus & Thalamus", "Limbic & Ventral", "Brainstem & Cerebellum"] if g in all_labels]
        for l in all_labels:
            if l not in group_order: group_order.append(l)

    group_palette = sns.color_palette(palette, len(group_order))
    group_to_color = dict(zip(group_order, group_palette))

    # 5. 开始绘图
    fig, ax = plt.subplots(figsize=figsize)

    for group in group_order:
        color = group_to_color[group]
        
        # 绘制人类位点 (o)
        h_mask = (h_labels == group)
        if h_mask.any():
            ax.scatter(h_emb[h_mask, 0], h_emb[h_mask, 1],
                       c=[color], marker='o', s=point_size, alpha=alpha_h, 
                       edgecolors='none', label=f"Human: {group}")
        
        # 绘制小鼠位点 (x)
        m_mask = (m_labels == group)
        if m_mask.any():
            ax.scatter(m_emb[m_mask, 0], m_emb[m_mask, 1],
                       c=[color], marker='x', s=point_size + 2, alpha=alpha_m, 
                       label=f"Mouse: {group}")

    # 6. 绘制原型红星
    ax.scatter(p_emb[:, 0], p_emb[:, 1], c='red', marker='*', s=150, 
               edgecolor='black', linewidth=1.5, zorder=30, label="Prototypes")

    if annotate_prototypes:
        for i in range(n_p):
            ax.text(p_emb[i, 0] + 0.1, p_emb[i, 1] + 0.1, str(i), 
                    fontsize=9, fontweight='bold', zorder=31,
                    bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))

    ax.set_title(title, fontsize=15)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    
    # 优化图例：防止图例太满，可以分列显示
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=True, ncol=1)
    
    fig.tight_layout()
    if show: plt.show()
    return fig, ax