# Physical-Leaf Group Evaluation and Lab-to-Field Generalization of Convolutional Neural Networks for Plant Disease Detection

**Author:** Gunjan Kumar  
**Affiliation:** Department of Environmental Science and Engineering, Indian Institute of Technology Bombay, Mumbai, India  
**Manuscript & Supplement:** [Research_Paper.pdf](Research_Paper.pdf) | [Supplementary_Material.pdf](Supplementary_Material.pdf)

---

## Overview

This repository provides the source code, physical-leaf group split manifests, preprocessing pipeline, saved evaluation outputs, and analysis notebooks for an empirical study of 38-class plant disease classification under physical-leaf group isolation and zero-shot laboratory-to-field transfer.

## Abstract

> Convolutional neural networks (CNNs) routinely exceed 99% accuracy on controlled laboratory leaf benchmarks, yet often struggle when evaluated on unconstrained field photographs. This study investigates how image representation (RGB, grayscale, segmented), CNN architecture (AlexNet, GoogLeNet, ResNet-18), and training-data split proportion (80/20, 50/50, 20/80) affect 38-class plant disease classification and zero-shot external generalization. Using 54,305 PlantVillage images partitioned with zero shared physical-leaf group identifiers (Seed 42), all 27 controlled configurations achieve high held-out test accuracy, led on 80/20 RGB splits by ResNet-18 (99.37% accuracy, 0.9913 Macro-F1) and GoogLeNet (99.28% accuracy, 0.9918 Macro-F1); group-level paired bootstrap resampling shows that this 0.09-percentage-point difference is not statistically distinguishable (95% CI: [−0.12, +0.33] pp). To test zero-shot transfer without target-domain fine-tuning, we conduct 54 external evaluations across 2,571 cleaned PlantDoc images (28 overlapping classes) and a 1,828-image diseased-leaf subset of PlantSeg (21 overlapping classes) under both full 38-class and closed-set class-masked inference. Top-1 accuracy of the 80/20 models drops by 76.9 to 84.2 percentage points, peaking at 22.21% masked (17.15% full 38-class) on PlantDoc (GoogLeNet, cleaned RGB) and 22.43% masked (21.17% full 38-class) on PlantSeg (ResNet-18, GrabCut-segmented). These results demonstrate that physical-leaf group isolation provides a cleaner controlled benchmark but does not, by itself, ensure strong generalization to field photographs, and single-seed controlled training remains a key limitation.

---

## Research Question and Objectives

**Central Research Question:**  
*How do image representation, CNN architecture, and training-data split proportions influence plant disease classification performance, and how well do the resulting models generalize to external field-image datasets?*

We evaluate a $3 \times 3 \times 3 = 27$ controlled factorial design (`Seed 42`) across **image representation** (RGB, grayscale, segmented), **architecture** (AlexNet, GoogLeNet, ResNet-18), and **training-data proportion** (80/20, 50/50, 20/80):

1. **Physical-leaf grouping and leakage prevention:** Document physical-leaf grouping across all 54,305 PlantVillage images (`42,511` source-verified across `7,945` groups; `11,794` heuristic/manual-review across `4,696` unique groups) and enforce zero shared `leaf_group_id`s across `train`, `val`, and `test`.
2. **Controlled factorial evaluation:** Compare all 27 controlled configurations consistently using accuracy and Macro-F1.
3. **External zero-shot evaluation:** Conduct 54 external evaluations (`9` checkpoints × `3` input pipelines × `2` datasets) on PlantDoc (`2,571` valid images, `28` classes) and a PlantSeg subset (`1,828` images, `21` disease classes) under full 38-class and class-masked protocols with bootstrap 95% CIs.
4. **Diagnostic error and preprocessing analysis:** Quantify absent-class predictions, cross-crop vs. same-crop errors, caption/border cropping, background-fill color (black vs. gray), and 70% center-cropping.

## Main Experimental Findings

- **Controlled PlantVillage (80/20 RGB):** ResNet-18 reaches **99.37%** accuracy (`0.9913` Macro-F1) and GoogLeNet reaches **99.28%** accuracy (`0.9918` Macro-F1). Group-level paired bootstrap (`n=10,862`, `2,529` groups) yields `+0.09 pp` (`95% CI: [-0.12, +0.33] pp`), spanning zero. Across all splits and architectures, `RGB > Segmented > Grayscale`.
- **External Zero-Shot Collapse (80/20):** Accuracy drops by **76.9–84.2 pp** without target-domain fine-tuning:
  - **PlantDoc (28 classes, `n=2,571`):** GoogLeNet Cleaned RGB peaks at **22.21%** `[20.81, 23.69]` masked (`0.181` Macro-F1) and **17.15%** full 38-class (`27.78%` masked on the `n=234` official test split).
  - **PlantSeg Subset (21 disease classes, `n=1,828`):** ResNet-18 GrabCut-segmented peaks at **22.43%** `[20.95, 23.96]` masked (`0.174` Macro-F1) and **21.17%** full 38-class.
- **Error Taxonomy & Preprocessing:** `27.8–36.4%` of full 38-class PlantDoc RGB predictions fall into target-absent classes; `71.3–80.0%` of masked errors are cross-crop confusions. GrabCut segmentation helps ResNet-18 (`+4.34 pp`) and AlexNet (`+4.22 pp`) on PlantSeg but lowers GoogLeNet on PlantDoc (`-6.02 pp`).

## Dataset Sources

Raw and preprocessed image datasets are **not** included in this GitHub repository. Obtain them from their original public sources (details in [data/README.md](data/README.md)):

| Dataset | Role | Images Used | Classes | Source Publication & Link |
| :--- | :--- | ---: | ---: | :--- |
| **PlantVillage** | Controlled train/val/test | 54,305 | 38 | Hughes & Salathé (2015) [arXiv:1511.08060](https://arxiv.org/abs/1511.08060); Mohanty et al. (2016) [DOI: 10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419) |
| **PlantDoc** | External zero-shot field test | 2,571 (of 2,578) | 28 | Singh et al. (2020) [DOI: 10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196) |
| **PlantSeg (subset)** | External zero-shot in-the-wild test | 1,828 | 21 (disease only) | Wei et al. (2026) [DOI: 10.1038/s41597-025-06513-4](https://doi.org/10.1038/s41597-025-06513-4) |

## Methodology & Configurations

- **Architectures (ImageNet-pretrained, end-to-end fine-tuned):** `alexnet`, `googlenet` (`aux_logits=False`, `transform_input=True` enforced at train & eval), `resnet18`.
- **Representations:** `color` (RGB), `grayscale` (3-channel replicated), `segmented` (foreground on black background).
- **Group-Isolated Splits (`Seed 42`):** `80_20` (`72% / 8% / 20%`), `50_50` (`45% / 5% / 50%`), `20_80` (`18% / 2% / 80%`).
- **Optimization:** `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), `ReduceLROnPlateau` (`factor=0.5`, `patience=2`), batch size `64`, FP16 AMP, `10` epochs, best `val_macro_f1` checkpointing.

## Repository Structure

```text
CS663-Plant-Disease-Detection/
├── Research_Paper.pdf                 # Final research manuscript
├── Supplementary_Material.pdf         # Supplementary tables & 27-run training curves
├── README.md                          # Project overview & quick start
├── REPRODUCIBILITY.md                 # Detailed step-by-step reproduction guide
├── requirements.txt                   # Python dependencies (GPU/CPU notes)
├── LICENSE                            # MIT License (code)
├── .gitignore                         # Excludes local datasets, checkpoints, report build files
├── src/
│   ├── config.py                      # Paths, hyperparameters, and 38-class taxonomy
│   ├── datasets.py                    # Group-leakage-checked Dataset & DataLoader
│   ├── transforms.py                  # Resize (256x256), augmentations, ImageNet norm
│   ├── models.py                      # AlexNet, GoogLeNet (transform_input fix), ResNet-18
│   ├── segment.py                     # External caption/border crop + Lab+HSV+GrabCut
│   ├── train.py                       # Controlled training loop
│   ├── evaluate.py                    # Held-out PlantVillage test evaluation
│   ├── inference.py                   # Single-image predictor
│   ├── metrics.py                     # Accuracy, Macro-F1, confusion matrices, plots
│   └── generate_figures.py            # Manuscript figure generation script
├── notebooks/
│   ├── 01_dataset_exploration.ipynb   # PlantVillage dataset & grouping exploration
│   ├── 02_data_visualization.ipynb    # Class & representation visualization
│   ├── 03_model_training_analysis.ipynb # Read-only 27-run training & convergence analysis
│   └── 04_model_evaluation.ipynb      # Read-only controlled & external evaluation analysis
├── dashboard/
│   └── app.py                         # Streamlit inference interface
├── data/
│   ├── README.md                      # Dataset download & local placement guide
│   └── splits/                        # class_mapping.csv, experiment_split_manifest.csv, all_newly_annotated_images.csv
└── result/                            # Saved evaluation JSONs/CSVs & per-epoch histories
```

## Installation and Execution

1. **Environment Setup:** Install Python `3.11.9` and dependencies from `requirements.txt` (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for `CUDA 12.8` vs. CPU instructions).
2. **Datasets:** Download and place datasets locally following [data/README.md](data/README.md).
3. **Run Preprocessing, Training & Evaluation:**
   ```bash
   python src/segment.py --manifest data/external/plantdoc_manifest.csv --ext-dir data/external
   python src/train.py --model resnet18 --representation color --split 80_20 --batch-size 64
   python src/evaluate.py --checkpoint checkpoint/resnet18_color_80_20_seed42/best_model.pth --partition test
   ```
4. **Run Analysis Notebooks:** Open and execute `notebooks/01_dataset_exploration.ipynb` through `notebooks/04_model_evaluation.ipynb` (Notebooks 03 and 04 are strictly read-only on saved outputs).

## Data and Code Availability

Original image datasets are excluded from Git tracking and must be obtained from their respective public repositories. Project-generated manifests (`data/splits/`), source code (`src/`), analysis notebooks (`notebooks/`), and supplementary results (`Supplementary_Material.pdf`) are hosted at [https://github.com/GunjanRoy4224/Plant-Disease-Detection-DeepLearning](https://github.com/GunjanRoy4224/Plant-Disease-Detection-DeepLearning).

## Limitations

- All 27 controlled runs used a single training seed (`Seed 42`); multi-seed retraining is needed to quantify training variance.
- `11,794` PlantVillage images rely on heuristic burst/copy grouping without a blinded human pair audit.
- No paired random image-level split baseline was trained, so specimen-leakage inflation is not directly quantified.
- PlantSeg evaluation uses a 1,828-image diseased-only subset (no healthy classes); all external evaluations are zero-shot without target-domain fine-tuning.
- Results provide a controlled diagnostic baseline and do **not** represent a field-ready or deployment-ready agricultural system.

## Project Origin & Acknowledgements

This work originated as a course project for *CS663: Fundamentals of Digital Image Processing*, offered by the Department of Computer Science and Engineering, Indian Institute of Technology Bombay, during the author's Bachelor of Technology (B.Tech.) programme in the Department of Environmental Science and Engineering. It was subsequently extended through additional experiments, external zero-shot evaluations, bootstrap uncertainty estimation, and diagnostic error analysis.

## Citation

```bibtex
@misc{kumar2026plantleaf,
  author       = {Kumar, Gunjan},
  title        = {Physical-Leaf Group Evaluation and Lab-to-Field Generalization of Convolutional Neural Networks for Plant Disease Detection},
  year         = {2026},
  howpublished = {Department of Environmental Science and Engineering, Indian Institute of Technology Bombay, Mumbai, India},
  url          = {https://github.com/GunjanRoy4224/Plant-Disease-Detection-DeepLearning}
}
```

## Licence

Code in this repository is released under the [MIT License](LICENSE). Dataset images remain subject to their respective original licences (PlantVillage, PlantDoc, PlantSeg).
