# CAME-OT Brain Alignment Pipeline

## Overview

This project implements a cross-species brain alignment framework using Optimal Transport (OT) and prototype learning. The pipeline supports configurable training, alignment refinement, visualization, and checkpoint saving.

Main notebook:

```text
training_pipeline.ipynb
```

---

# File Structure

```text
came_ot/
├── core_brain/
│   ├── training.py          # Training pipeline and experiment configuration
│   ├── proto_align.py       # Prototype alignment model
│   ├── ot_layers.py         # Optimal transport computation layers
│   ├── __init__.py          # Exported APIs
│
├── data_brain/  #find at: https://drive.google.com/drive/folders/1v-h9mVd_8zZuP0Ah7KWSUiW6AmfbsmWk?usp=sharing
│   ├── adata_human_processed.h5ad  
│   ├── adata_mouse_processed.h5ad
│   └── adt_hidden_cell.h5ad
│
├── checkpoints/             # Saved model checkpoints
│
└── training_pipeline.ipynb  # End-to-end training and evaluation notebook
```

---

# Training Modes

## 1. Prototype Mode

```python
mode = "prototype"
```

Uses:

* OT loss
* NCE/prototype supervision

Recommended for:

* prototype initialization
* interpretable representation learning

---

## 2. Alignment Mode

```python
mode = "alignment"
```

Uses:

* lightweight OT alignment only

Recommended for:

* cross-species refinement
* latent embedding alignment

---

# Main Parameters

## DataConfig

| Parameter      | Description                  |
| -------------- | ---------------------------- |
| `human_path`   | Human dataset path           |
| `mouse_path`   | Mouse dataset path           |
| `joint_path`   | Joint embedding dataset path |
| `dataset_col`  | Species label column         |
| `region_col`   | Brain region column          |
| `celltype_col` | Cell type column             |

---

## ModelConfig

| Parameter             | Description                                          |
| --------------------- | ---------------------------------------------------- |
| `input_dim`           | Input feature dimension                              |
| `hidden_dim`          | Hidden layer dimension                               |
| `out_dim`             | Output embedding dimension                           |
| `init_method`         | Prototype initialization method (`data` or `xavier`) |
| `anchor_region_names` | Anchor regions used for initialization               |
| `sinkhorn_entropy`    | OT entropy regularization                            |
| `cost_distance`       | OT cost metric                                       |
| `unbalanced`          | Whether to use unbalanced OT                         |

---

## OptimizerConfig

| Parameter  | Description                     |
| ---------- | ------------------------------- |
| `lr_proto` | Prototype learning rate         |
| `lr_out`   | Output projection learning rate |

---

## TrainConfig

| Parameter        | Description                     |
| ---------------- | ------------------------------- |
| `mode`           | `prototype` or `alignment`      |
| `num_epochs`     | Number of training epochs       |
| `reg_weight`     | Prototype regularization weight |
| `grad_clip_norm` | Gradient clipping threshold     |
| `log_every`      | Logging interval                |

---

## RuntimeConfig

| Parameter | Description     |
| --------- | --------------- |
| `device`  | `cpu` or `cuda` |
| `seed`    | Random seed     |

---

# Dependencies

Required packages:

```bash
pip install torch scanpy anndata numpy pandas matplotlib scikit-learn
```

Optional packages:

```bash
pip install jupyter seaborn umap-learn
```

---

# System Requirements

Recommended environment:

* Python >= 3.8
* PyTorch >= 2.0
* RAM >= 16 GB
* Linux or macOS recommended
* GPU optional but recommended for large datasets

Tested environment:

```text
Python 3.8
PyTorch 2.x
Ubuntu 22.04
```

---

# Running the Project

## 1. Open the Notebook

```bash
jupyter notebook training_pipeline.ipynb
```

---

## 2. Configure the Experiment

Edit:

```python
config = ExperimentConfig(...)
```

including:

* dataset paths
* training mode
* number of epochs
* learning rates
* device configuration

---

## 3. Run Training

Execute notebook cells sequentially.

The notebook includes:

* data loading
* model initialization
* prototype training
* alignment refinement
* visualization
* checkpoint saving

---

# Reproducing Results

Recommended workflow:

## Stage 1 — Prototype Training

```python
mode = "prototype"
num_epochs = 50
```

## Stage 2 — Alignment Refinement

```python
mode = "alignment"
num_epochs = 20
```

---

# Output

The pipeline generates:

* training logs
* OT/NCE losses
* UMAP visualizations
* prototype heatmaps
* saved checkpoints

Default checkpoint path:

```text
checkpoints/came_ot_training_pipeline.pt
```
