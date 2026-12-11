import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns
from config import CFG

def classification_metrics(y_true, y_pred):
    labels = list(range(CFG.NUM_CLASSES))
    p,r,f,_ = precision_recall_fscore_support(y_true,y_pred,labels=labels,zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true,y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "weighted_precision": float(precision_recall_fscore_support(y_true,y_pred,average="weighted",zero_division=0)[0]),
        "weighted_recall": float(precision_recall_fscore_support(y_true,y_pred,average="weighted",zero_division=0)[1]),
        "weighted_f1": float(precision_recall_fscore_support(y_true,y_pred,average="weighted",zero_division=0)[2]),
        "confusion_matrix": confusion_matrix(y_true,y_pred,labels=labels).tolist(),
        "classification_report": classification_report(y_true,y_pred,labels=labels,
            target_names=CFG.CLASSES,zero_division=0,output_dict=True)
    }

def plot_confusion_matrix(cm, output_path):
    fig, ax = plt.subplots(figsize=(20,17))
    sns.heatmap(np.asarray(cm), cmap="Blues", annot=False, ax=ax)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title("Confusion Matrix")
    fig.tight_layout(); fig.savefig(output_path,dpi=180); plt.close(fig)

def plot_history(history, output_dir, title):
    output_dir.mkdir(parents=True,exist_ok=True)
    epochs=[x["epoch"] for x in history]
    for key, ylabel, filename in [
        ("train_loss","Loss","loss_curve.png"),
        ("val_macro_f1","Validation Macro-F1","macro_f1_curve.png"),
        ("val_accuracy","Validation Accuracy","accuracy_curve.png")]:
        fig,ax=plt.subplots(figsize=(9,5))
        ax.plot(epochs,[x[key] for x in history],marker="o")
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.set_title(f"{title}: {ylabel}")
        ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(output_dir/filename,dpi=160); plt.close(fig)
