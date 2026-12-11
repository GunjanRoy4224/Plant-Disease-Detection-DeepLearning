# Dataset Acquisition, Public Manifests, and Local Placement

Original image datasets (PlantVillage, PlantDoc, and PlantSeg) are **not** included in this GitHub repository due to size and dataset redistribution terms. They are excluded via `.gitignore` and must be downloaded locally from their official sources.

---

## 1. Public Files Tracked in `data/splits/`

Three lightweight, project-generated CSV files are tracked in `data/splits/` for reproducibility:

| Tracked File | Rows | Size | Contents & Purpose |
| :--- | ---: | ---: | :--- |
| `class_mapping.csv` | 38 | ~4 KB | Canonical 38-class taxonomy (`class_idx`, `class_name`, `crop`, `condition`, `is_healthy`) mapped to PlantVillage counts and corresponding PlantDoc/PlantSeg class names. |
| `experiment_split_manifest.csv` | 54,305 | ~25 MB | Consolidated master manifest containing shared image/group metadata (`image_id`, `uuid`, `class_name`, filenames, `color_sha256`, `leaf_group_id`, provenance tags) plus all three group-isolated split columns (`partition_80_20`, `partition_50_50`, `partition_20_80`, Seed 42). |
| `all_newly_annotated_images.csv` | 11,794 | ~3.2 MB | Detailed provenance table for the 11,794 PlantVillage images grouped via heuristic sequence/copy rules or flagged for manual review (`cluster_size`, `annotation_method`, `confidence`, `review_status`). |

### Meaning of the Three Experiment Partitions in `experiment_split_manifest.csv`
- `partition_80_20`: `72%` train (`39,099`), `8%` val (`4,344`), `20%` test (`10,862`).
- `partition_50_50`: `45%` train (`24,437`), `5%` val (`2,715`), `50%` test (`27,153`).
- `partition_20_80`: `18%` train (`9,776`), `2%` val (`1,086`), `80%` test (`43,443`).

### Files Excluded from GitHub (Local Only)
- Individual per-split CSVs (`split_80_20_final.csv`, `split_50_50_final.csv`, `split_20_80_final.csv`), `physical_leaf_mapping_final.csv`, `correction_log.csv`, and `unresolved_manual_review.csv` remain local only and are ignored via `.gitignore`. `src/datasets.py` automatically loads `experiment_split_manifest.csv` when individual split CSVs are absent.
- All raw and preprocessed image folders (`data/original/`, `data/external/`, `data/external_plantseg/`) are excluded via `.gitignore`.

---

## 2. Official Dataset Sources

| Dataset | Role | Official Source / Reference |
| :--- | :--- | :--- |
| **PlantVillage** (54,305 images, 38 classes) | Controlled train/val/test | Hughes & Salathé (2015) [arXiv:1511.08060](https://arxiv.org/abs/1511.08060); Mohanty et al. (2016) [DOI: 10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419) |
| **PlantDoc** (2,578 raw / 2,571 valid, 28 classes) | External zero-shot field test | Singh et al. (2020) [DOI: 10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196) |
| **PlantSeg** (1,828-image 21-class subset) | External zero-shot in-the-wild test | Wei et al. (2026) [DOI: 10.1038/s41597-025-06513-4](https://doi.org/10.1038/s41597-025-06513-4) |

---

## 3. Expected Local Directory Structure

Place downloaded datasets locally under `data/` (relative to the repository root):

```text
data/
├── README.md
├── splits/                            # Tracked in GitHub
│   ├── class_mapping.csv
│   ├── experiment_split_manifest.csv
│   └── all_newly_annotated_images.csv
├── original/                          # Local only (ignored by Git)
│   ├── color/<class_name>/*.jpg
│   ├── grayscale/<class_name>/*.jpg
│   └── segmented/<class_name>/*.jpg
├── external/                          # Local only (ignored by Git)
│   ├── plantdoc_manifest.csv
│   ├── color/<class_name>/*.jpg
│   ├── color_cleaned/<class_name>/*.jpg
│   └── segmented/<class_name>/*.jpg
└── external_plantseg/                 # Local only (ignored by Git)
    ├── plantseg_manifest.csv
    ├── color/<class_name>/*.jpg
    ├── color_cleaned/<class_name>/*.jpg
    └── segmented/<class_name>/*.jpg
```

---

## 4. Generating Processed External Images

Once raw external RGB images and manifests are placed under `data/external/` and `data/external_plantseg/`, generate `color_cleaned/` (caption/border-cropped `256x256` RGB) and `segmented/` (Lab+HSV+GrabCut foreground-segmented) images reproducibly via:

```bash
python src/segment.py --manifest data/external/plantdoc_manifest.csv --ext-dir data/external
python src/segment.py --manifest data/external_plantseg/plantseg_manifest.csv --ext-dir data/external_plantseg
```
