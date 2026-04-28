import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, classification_report,
    roc_curve, confusion_matrix, ConfusionMatrixDisplay
)

def evaluate_model(model, X, y, threshold=0.5, label=""):
    """
    Returns a dict of all metrics.
    Works for any sklearn-compatible model.
    """
    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= threshold).astype(int)

    metrics = {
        "auc_roc"  : roc_auc_score(y, proba),
        "f1"       : f1_score(y, preds),
        "precision": precision_score(y, preds),
        "recall"   : recall_score(y, preds),
    }

    print(f"\n{'='*45}")
    print(f"  {label}")
    print(f"{'='*45}")
    print(f"  AUC-ROC   : {metrics['auc_roc']:.4f}")
    print(f"  F1 Score  : {metrics['f1']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"\n{classification_report(y, preds, target_names=['No Default','Default'])}")

    return metrics, proba


def plot_roc_curves(models_proba: dict, y_true, save_path=None):
    """
    Overlay ROC curves for multiple models.
    models_proba = {"ModelName": proba_array, ...}
    """
    plt.figure(figsize=(8, 6))
    colors = ["tomato", "steelblue", "seagreen", "darkorchid"]

    for (name, proba), color in zip(models_proba.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})", color=color, lw=2)

    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison — All Models", fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_confusion(model, X, y, label="", save_path=None):
    preds = model.predict(X)
    cm = confusion_matrix(y, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Default", "Default"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {label}", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()