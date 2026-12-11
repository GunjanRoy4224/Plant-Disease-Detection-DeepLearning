# Reproducibility Guide

This guide provides exact technical instructions to reproduce the experiments, figures, and notebook analyses in [Research_Paper.pdf](Research_Paper.pdf) and [Supplementary_Material.pdf](Supplementary_Material.pdf).

## 1. Software and Hardware Environment

Verified execution environment:
- **OS:** Windows 11
- **GPU:** NVIDIA GeForce RTX 3050 (6 GB VRAM)
- **Python:** `3.11.9`
- **PyTorch / TorchVision:** `2.11.0+cu128` / `0.26.0+cu128` (CUDA `12.8`)
- **OpenCV:** `4.13.0`

Install dependencies into a clean virtual environment:
```bash
# 1. Install PyTorch for CUDA 12.8 (or CPU-only from pytorch.org)
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128

# 2. Install remaining dependencies
pip install -r requirements.txt
```
*(Fresh-machine installation from scratch has not been independently tested on Linux/macOS; paths in `src/` use `pathlib.Path` for cross-platform compatibility.)*

## 2. Dataset Placement and Physical-Leaf Splits

Follow [data/README.md](data/README.md) to place PlantVillage under `data/original/{color,grayscale,segmented}/` and external datasets under `data/external/` and `data/external_plantseg/`.

The group-isolated split manifests in `data/splits/` (`split_80_20_final.csv`, `split_50_50_final.csv`, `split_20_80_final.csv`, `Seed 42`) enforce zero shared `leaf_group_id`s across `train`, `val`, and `test`. `src/datasets.py` asserts zero group overlap at runtime before loading any batch.

## 3. External Preprocessing Pipeline

Generate `color_cleaned/` (caption/border-cropped `256x256` RGB) and `segmented/` (Lab+HSV+center-prior + 3-iteration GrabCut + morphological/CC filtering) images via `src/segment.py`:
```bash
python src/segment.py --manifest data/external/plantdoc_manifest.csv --ext-dir data/external
python src/segment.py --manifest data/external_plantseg/plantseg_manifest.csv --ext-dir data/external_plantseg
```

## 4. Controlled Training and Checkpoint Selection

Train any of the 27 configurations (`{alexnet, googlenet, resnet18}` × `{color, grayscale, segmented}` × `{80_20, 50_50, 20_80}`):
```bash
python src/train.py --model resnet18 --representation color --split 80_20 --batch-size 64 --workers 2
```
- **Hyperparameters (`src/config.py`):** `AdamW(lr=1e-4, weight_decay=1e-4)`, `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)`, `EPOCHS=10`, `EARLY_STOPPING_PATIENCE=0`, `FP16 AMP`, `SEED=42`.
- **Transforms (`src/transforms.py`):** `Resize((256, 256))`, train-only `RandomHorizontalFlip(0.5)`, `RandomRotation(15)`, representation-specific `ColorJitter` (omitted for `segmented`), ImageNet normalization.
- **Checkpoint selection:** Saves `checkpoint/<run_id>/best_model.pth` at highest `val_macro_f1`; logs per-epoch metrics to `result/<run_id>/epoch_history.csv`.
- **GoogLeNet parity (`src/models.py`):** `model.transform_input = True` is set explicitly even when `pretrained=False`.

## 5. Controlled and External Evaluation

Evaluate any saved checkpoint on the held-out PlantVillage test partition:
```bash
python src/evaluate.py --checkpoint checkpoint/resnet18_color_80_20_seed42/best_model.pth --partition test
```
External evaluations (`result/external_plantdoc/`, `result/external_plantseg/`) pair RGB-trained checkpoints with Raw/Cleaned RGB inputs and Segmented-trained checkpoints with GrabCut-Segmented inputs under both **full 38-class** and **class-masked** protocols.

## 6. Regenerating Figures and Running Notebooks

```bash
# Regenerate manuscript figures in report/figures/
python src/generate_figures.py

# Execute read-only analysis notebooks
jupyter nbconvert --to notebook --execute --inplace notebooks/03_model_training_analysis.ipynb notebooks/04_model_evaluation.ipynb
```

## 7. Known Limitations

- Single training seed (`Seed 42`) for all 27 controlled runs (~36.5 hours total GPU training time on RTX 3050).
- `11,794` PlantVillage images use heuristic sequence/copy grouping without a blinded human pair audit.
- No paired random image-level split baseline is included.
- Raw datasets and `.pth` checkpoints are not hosted in Git due to size and dataset redistribution terms.
