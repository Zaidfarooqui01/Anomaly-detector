"""
evaluate.py
===========
Evaluates the Isolation Forest predictions against ground-truth labels.
Generates classification report, ROC curve, confusion matrix heatmap,
and a metrics_summary.json.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    roc_curve,
    auc,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

# ── Configuration ──────────────────────────────────────────────────────────────
CONFIG = {
    "results_path": os.path.join("data", "results.csv"),
    "labels_path": os.path.join("data", "anomaly_label.csv"),
    "roc_save_path": os.path.join("data", "roc_curve.png"),
    "cm_save_path": os.path.join("data", "confusion_matrix.png"),
    "metrics_save_path": os.path.join("data", "metrics_summary.json"),
}


def load_and_merge():
    """
    Load results.csv and anomaly_label.csv, merge on block_id.

    Returns:
        Merged DataFrame with columns is_anomaly, anomaly_score, true_label.
    """
    try:
        results = pd.read_csv(CONFIG["results_path"])
    except FileNotFoundError:
        print(f"[✗] Results file not found: {CONFIG['results_path']}")
        print("    Run model_train.py first.")
        return pd.DataFrame()

    try:
        labels = pd.read_csv(CONFIG["labels_path"])
    except FileNotFoundError:
        print(f"[✗] Labels file not found: {CONFIG['labels_path']}")
        return pd.DataFrame()

    id_col = "BlockId" if "BlockId" in labels.columns else "block_id"
    merged = results.merge(labels, left_on="block_id", right_on=id_col, how="inner")

    if merged.empty:
        print("[!] No matching block IDs found between results and labels.")
        return pd.DataFrame()

    # True label: Anomaly → -1, Normal → 1
    merged["true_label"] = merged["Label"].apply(lambda x: -1 if x == "Anomaly" else 1)
    print(f"[✓] Merged {len(merged)} sessions with ground truth.")
    return merged


def print_classification_report(merged):
    """
    Print a full sklearn classification report.

    Args:
        merged: DataFrame with true_label and is_anomaly columns.
    """
    y_true = merged["true_label"].values
    y_pred = merged["is_anomaly"].values

    target_names = ["Anomaly (-1)", "Normal (1)"]
    report = classification_report(y_true, y_pred, target_names=target_names, labels=[-1, 1])

    print("\n" + "=" * 55)
    print("  CLASSIFICATION REPORT")
    print("=" * 55)
    print(report)


def plot_roc_curve(merged):
    """
    Plot and save the ROC curve using anomaly_score as probability proxy.

    Args:
        merged: DataFrame with true_label and anomaly_score columns.

    Returns:
        AUC score (float).
    """
    # For ROC, we need binary labels: anomaly=1, normal=0
    y_true_binary = (merged["true_label"] == -1).astype(int).values
    # Lower anomaly_score → more anomalous, so negate for ROC
    scores = -merged["anomaly_score"].values

    fpr, tpr, _ = roc_curve(y_true_binary, scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#e74c3c", lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#555555", lw=1, linestyle="--", label="Random Baseline")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Anomaly Detection", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.set_facecolor("#0e1117")
    fig.patch.set_facecolor("#0e1117")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    try:
        fig.savefig(CONFIG["roc_save_path"], dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"[✓] ROC curve saved → {CONFIG['roc_save_path']}")
    except IOError as e:
        print(f"[✗] Could not save ROC curve: {e}")
    plt.close(fig)

    return roc_auc


def plot_confusion_matrix(merged):
    """
    Plot and save a confusion matrix heatmap.

    Args:
        merged: DataFrame with true_label and is_anomaly columns.
    """
    y_true = merged["true_label"].values
    y_pred = merged["is_anomaly"].values
    cm = confusion_matrix(y_true, y_pred, labels=[-1, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Reds",
        xticklabels=["Anomaly", "Normal"],
        yticklabels=["Anomaly", "Normal"],
        ax=ax, cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")

    try:
        fig.savefig(CONFIG["cm_save_path"], dpi=150, bbox_inches="tight")
        print(f"[✓] Confusion matrix saved → {CONFIG['cm_save_path']}")
    except IOError as e:
        print(f"[✗] Could not save confusion matrix: {e}")
    plt.close(fig)


def save_metrics_summary(merged, roc_auc):
    """
    Save key metrics to a JSON file.

    Args:
        merged: DataFrame with true_label and is_anomaly columns.
        roc_auc: AUC score from ROC analysis.
    """
    y_true = merged["true_label"].values
    y_pred = merged["is_anomaly"].values

    metrics = {
        "precision": float(precision_score(y_true, y_pred, pos_label=-1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=-1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=-1, zero_division=0)),
        "auc": float(roc_auc),
        "total_sessions": int(len(merged)),
        "true_anomalies": int((y_true == -1).sum()),
        "predicted_anomalies": int((y_pred == -1).sum()),
    }

    try:
        with open(CONFIG["metrics_save_path"], "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"[✓] Metrics saved → {CONFIG['metrics_save_path']}")
    except IOError as e:
        print(f"[✗] Could not save metrics: {e}")

    return metrics


def run_evaluation():
    """Run the full evaluation pipeline: report, ROC, confusion matrix, metrics JSON."""
    merged = load_and_merge()
    if merged.empty:
        print("[!] Evaluation aborted — no data available.")
        return

    print_classification_report(merged)
    roc_auc = plot_roc_curve(merged)
    plot_confusion_matrix(merged)
    metrics = save_metrics_summary(merged, roc_auc)

    print("\n" + "=" * 55)
    print("  EVALUATION COMPLETE")
    print("=" * 55)
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-Score  : {metrics['f1']:.4f}")
    print(f"  AUC       : {metrics['auc']:.4f}")
    print("=" * 55)


if __name__ == "__main__":
    run_evaluation()
