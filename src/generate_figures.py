"""Generate publication-quality figures for the main manuscript and supplementary material."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\CS663-Plant-Disease-Detection")
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_controlled_heatmap():
    df = pd.read_csv(ROOT / "result" / "all_27_test_results.csv")
    splits = ["80_20", "50_50", "20_80"]
    split_labels = ["80/20\n(72% train)", "50/50\n(45% train)", "20/80\n(18% train)"]
    models = ["resnet18", "googlenet", "alexnet"]
    model_labels = {"resnet18": "ResNet-18", "googlenet": "GoogLeNet", "alexnet": "AlexNet"}
    reps = ["color", "segmented", "grayscale"]
    rep_labels = {"color": "RGB Color", "segmented": "Segmented", "grayscale": "Grayscale"}

    row_labels = []
    acc_mat = np.zeros((9, 3))
    f1_mat = np.zeros((9, 3))

    r_idx = 0
    for m in models:
        for rep in reps:
            row_labels.append(f"{model_labels[m]} — {rep_labels[rep]}")
            for c_idx, sp in enumerate(splits):
                sub = df[(df["model"] == m) & (df["representation"] == rep) & (df["split"] == sp)].iloc[0]
                acc_mat[r_idx, c_idx] = sub["test_accuracy"] * 100.0
                f1_mat[r_idx, c_idx] = sub["test_macro_f1"]
            r_idx += 1

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.3), sharey=True)
    for ax, mat, title, fmt, vmin, vmax in [
        (axes[0], acc_mat, "Controlled Test Accuracy (%)", "{:.2f}%", 92.0, 100.0),
        (axes[1], f1_mat, "Controlled Test Macro-F1", "{:.4f}", 0.89, 1.00),
    ]:
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(3))
        ax.set_xticklabels(split_labels)
        ax.set_title(title, fontweight="bold", pad=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if (val - vmin) / (vmax - vmin) > 0.6 else "black"
                ax.text(j, i, fmt.format(val), ha="center", va="center", color=txt_color, fontsize=7.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    axes[0].set_yticks(range(9))
    axes[0].set_yticklabels(row_labels)
    for y_sep in [2.5, 5.5]:
        for ax in axes:
            ax.axhline(y_sep, color="white", linewidth=2.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_controlled_results.png")
    plt.close(fig)


def make_external_generalization():
    boot = json.loads((ROOT / "report" / "stratified_bootstrap.json").read_text(encoding="utf-8"))
    models = [
        ("alexnet_color_80_20_seed42", "AlexNet\nRGB"),
        ("googlenet_color_80_20_seed42", "GoogLeNet\nRGB"),
        ("resnet18_color_80_20_seed42", "ResNet-18\nRGB"),
        ("alexnet_segmented_80_20_seed42", "AlexNet\nSeg."),
        ("googlenet_segmented_80_20_seed42", "GoogLeNet\nSeg."),
        ("resnet18_segmented_80_20_seed42", "ResNet-18\nSeg."),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    x = np.arange(len(models))
    w = 0.36

    for ax, bkey, title in [
        (axes[0], "plantdoc", "PlantDoc (n=2,571; 28 classes)"),
        (axes[1], "plantseg", "PlantSeg Subset (n=1,828; 21 classes)"),
    ]:
        full_vals, full_lo, full_hi = [], [], []
        mask_vals, mask_lo, mask_hi = [], [], []
        for run_id, _ in models:
            d = boot[bkey]["models"][run_id]
            fa = d["full38"]["acc"] * 100.0
            fci = [v * 100.0 for v in d["full38"]["acc_ci95"]]
            ma = d["masked"]["acc"] * 100.0
            mci = [v * 100.0 for v in d["masked"]["acc_ci95"]]
            full_vals.append(fa); full_lo.append(fa - fci[0]); full_hi.append(fci[1] - fa)
            mask_vals.append(ma); mask_lo.append(ma - mci[0]); mask_hi.append(mci[1] - ma)

        b1 = ax.bar(x - w / 2, full_vals, width=w, label="Full 38-Class", color="#4C72B0",
                    yerr=[full_lo, full_hi], capsize=3, error_kw={"lw": 1.0})
        b2 = ax.bar(x + w / 2, mask_vals, width=w, label="Class-Masked (Closed-Set)", color="#DD8452",
                    yerr=[mask_lo, mask_hi], capsize=3, error_kw={"lw": 1.0})

        for bar, val in list(zip(b1, full_vals)) + list(zip(b2, mask_vals)):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.7, f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=6.0)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in models])
        ax.set_ylim(0, 30)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left", frameon=True)

    axes[0].set_ylabel("Zero-Shot Top-1 Accuracy (%)")
    fig.suptitle("External Zero-Shot Generalization (80/20 Models; 95% Class-Stratified Bootstrap CIs)",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_external_generalization.png")
    plt.close(fig)


def make_training_curves():
    runs = [
        ("alexnet_color_80_20_seed42", "AlexNet RGB", "#1f77b4", "-"),
        ("googlenet_color_80_20_seed42", "GoogLeNet RGB", "#2ca02c", "-"),
        ("resnet18_color_80_20_seed42", "ResNet-18 RGB", "#d62728", "-"),
        ("alexnet_segmented_80_20_seed42", "AlexNet Seg.", "#1f77b4", "--"),
        ("googlenet_segmented_80_20_seed42", "GoogLeNet Seg.", "#2ca02c", "--"),
        ("resnet18_segmented_80_20_seed42", "ResNet-18 Seg.", "#d62728", "--"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    for run_id, label, color, ls in runs:
        eh = pd.read_csv(ROOT / "result" / run_id / "epoch_history.csv")
        ep = eh["epoch"]
        axes[0].plot(ep, eh["train_loss"], color=color, linestyle=ls, marker="o", markersize=3, label=label)
        axes[1].plot(ep, eh["val_loss"], color=color, linestyle=ls, marker="o", markersize=3, label=label)
        axes[2].plot(ep, eh["val_macro_f1"], color=color, linestyle=ls, marker="o", markersize=3, label=label)

    axes[0].set_title("Training Loss (80/20)", fontweight="bold")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[1].set_title("Validation Loss (80/20)", fontweight="bold")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[2].set_title("Validation Macro-F1 (80/20)", fontweight="bold")
    axes[2].set_ylabel("Macro-F1")
    axes[2].set_ylim(0.85, 1.005)

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=True, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_training_curves.png")
    plt.close(fig)


def make_supp_all_27_curves():
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.2), sharex=True, sharey=True)
    splits = ["80_20", "50_50", "20_80"]
    models = ["alexnet", "googlenet", "resnet18"]
    reps = [("color", "RGB", "#1f77b4"), ("segmented", "Segmented", "#2ca02c"), ("grayscale", "Grayscale", "#7f7f7f")]

    for i, m in enumerate(models):
        for j, sp in enumerate(splits):
            ax = axes[i, j]
            for rep, rlabel, color in reps:
                eh = pd.read_csv(ROOT / "result" / f"{m}_{rep}_{sp}_seed42" / "epoch_history.csv")
                ax.plot(eh["epoch"], eh["val_macro_f1"], color=color, marker="o", markersize=2.5, label=rlabel)
            ax.set_ylim(0.65, 1.005)
            ax.set_xticks(range(1, 11))
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(f"Split {sp.replace('_', '/')}", fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{m.upper()}\nVal Macro-F1", fontweight="bold")
            if i == 2:
                ax.set_xlabel("Epoch")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_supp_all_27_curves.png")
    plt.close(fig)


def make_error_breakdown():
    rev = json.loads((ROOT / "report" / "reviewer_analyses.json").read_text(encoding="utf-8"))
    models = [
        ("alexnet_color_80_20_seed42", "AlexNet RGB"),
        ("googlenet_color_80_20_seed42", "GoogLeNet RGB"),
        ("resnet18_color_80_20_seed42", "ResNet-18 RGB"),
        ("alexnet_segmented_80_20_seed42", "AlexNet Seg."),
        ("googlenet_segmented_80_20_seed42", "GoogLeNet Seg."),
        ("resnet18_segmented_80_20_seed42", "ResNet-18 Seg."),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    y = np.arange(len(models))
    for ax, bkey, title in [
        (axes[0], "plantdoc", "PlantDoc Masked Error Breakdown"),
        (axes[1], "plantseg", "PlantSeg Masked Error Breakdown"),
    ]:
        cross, same, flip = [], [], []
        for run_id, _ in models:
            e = rev[bkey]["models"][run_id]["errors"]
            cross.append(e["cross_crop_confusion_pct"] * 100.0)
            same.append(e["same_crop_wrong_disease_pct"] * 100.0)
            flip.append(e["healthy_vs_diseased_flip_pct"] * 100.0)
        cross, same, flip = np.array(cross), np.array(same), np.array(flip)
        ax.barh(y, cross, color="#C44E52", label="Cross-Crop Confusion")
        ax.barh(y, same, left=cross, color="#4C72B0", label="Same-Crop Wrong Disease")
        ax.barh(y, flip, left=cross + same, color="#55A868", label="Healthy/Diseased Flip")
        for idx in range(len(models)):
            ax.text(cross[idx] / 2, idx, f"{cross[idx]:.1f}%", va="center", ha="center", color="white", fontsize=7.5, fontweight="bold")
            ax.text(cross[idx] + same[idx] / 2, idx, f"{same[idx]:.1f}%", va="center", ha="center", color="white", fontsize=7.5, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in models])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of Masked Misclassifications (%)")
        ax.set_title(title, fontweight="bold")
        ax.invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_error_breakdown.png")
    plt.close(fig)


if __name__ == "__main__":
    make_controlled_heatmap()
    make_external_generalization()
    make_training_curves()
    make_supp_all_27_curves()
    make_error_breakdown()
    print("All figures generated in", FIG_DIR)
