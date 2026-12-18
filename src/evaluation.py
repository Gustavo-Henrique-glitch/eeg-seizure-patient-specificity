"""Evaluation, result-saving and learning-curve helpers for notebooks 2A and 2B."""
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

BINARY_MAP = {
    "interictal": "non_ictal",
    "pre_ictal": "non_ictal",
    "ictal": "ictal",
    "pos_ictal": "non_ictal",
}
BINARY_LABELS = ["non_ictal", "ictal"]


def compute_binary_metrics(y_true, y_pred):
    """Recollapse 4-class predictions into ictal vs non-ictal."""
    y_true_b = [BINARY_MAP[c] for c in y_true]
    y_pred_b = [BINARY_MAP[c] for c in y_pred]
    return {
        "accuracy": accuracy_score(y_true_b, y_pred_b),
        "balanced_accuracy": balanced_accuracy_score(y_true_b, y_pred_b),
        "f1_macro": f1_score(y_true_b, y_pred_b, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true_b, y_pred_b, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true_b, y_pred_b, labels=BINARY_LABELS),
    }


def save_binary_results(binary_metrics, model_name, experiment_name, output_dir):
    """Save binary metrics as TXT and the 2x2 confusion matrix as PNG."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_slug = model_name.lower().replace(" ", "_")
    txt_path = output_dir / f"binary_metrics_{model_slug}_{experiment_name}.txt"
    png_path = output_dir / f"binary_confusion_matrix_{model_slug}_{experiment_name}.png"

    sep = "=" * 70
    lines = [
        sep,
        "BINARY RESULTS (ICTAL vs NON-ICTAL)",
        sep,
        f"Experiment  : {experiment_name}",
        f"Model       : {model_name}",
        "",
        f"Accuracy           : {binary_metrics['accuracy']:.4f}",
        f"Balanced accuracy  : {binary_metrics['balanced_accuracy']:.4f}",
        f"F1 macro           : {binary_metrics['f1_macro']:.4f}",
        f"F1 weighted        : {binary_metrics['f1_weighted']:.4f}",
        "",
        f"Labels: {BINARY_LABELS}",
        str(binary_metrics["confusion_matrix"]),
        "",
    ]
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=binary_metrics["confusion_matrix"],
        display_labels=BINARY_LABELS,
    ).plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Binary confusion matrix — {model_name}", fontsize=13)
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()

    print(f"  Binary TXT saved : {txt_path}")
    print(f"  Binary PNG saved : {png_path}")
    return txt_path, png_path


def explain_metric(metric_name, value, class_name=None, report=None):
    """Return a plain-language explanation for a metric."""
    if metric_name == "accuracy":
        hits = int(round(value * 100))
        return (
            f"Overall accuracy = {value:.4f} -> "
            f"Out of 100 classified windows, the model got about {hits} right. "
            f"Warning: on imbalanced data, high accuracy can be misleading."
        )

    if metric_name == "balanced_accuracy":
        hits = int(round(value * 100))
        return (
            f"Balanced accuracy = {value:.4f} -> "
            f"With equal weight per class, the model got on average {hits}% of the windows right per class. "
            f"This metric is fairer when classes have different sizes."
        )

    if metric_name == "f1_macro":
        return (
            f"F1 macro = {value:.4f} -> "
            f"Mean F1 across all classes, giving equal weight to each one. "
            f"A value near 1.0 means the model does well in all classes, including the smaller ones."
        )

    if metric_name == "f1_weighted":
        return (
            f"F1 weighted = {value:.4f} -> "
            f"F1 mean weighted by the number of samples in each class. "
            f"It reflects the overall performance, prioritizing the classes with more examples."
        )

    if metric_name == "precision" and class_name and report:
        v = report[class_name]["precision"]
        p = int(round(v * 100))
        return (
            f"Precision [{class_name}] = {v:.4f} -> "
            f"When the model classifies a window as '{class_name}', it is right {p}% of the time. "
            f"Low precision means many false positives in this class."
        )

    if metric_name == "recall" and class_name and report:
        v = report[class_name]["recall"]
        p = int(round(v * 100))
        return (
            f"Recall [{class_name}] = {v:.4f} -> "
            f"Out of the windows that really are '{class_name}', the model found {p}%. "
            f"Low recall means the model misses many real cases of this class."
        )

    if metric_name == "f1" and class_name and report:
        v = report[class_name]["f1-score"]
        return (
            f"F1 [{class_name}] = {v:.4f} -> "
            f"Balance between precision and recall for '{class_name}'. "
            f"Near 1.0 = good performance; near 0.0 = the model fails in this class."
        )

    if metric_name == "support" and class_name and report:
        v = int(report[class_name]["support"])
        return (
            f"Support [{class_name}] = {v} windows -> "
            f"Number of windows of this class in the test set."
        )

    return ""


def save_results_txt(
    results_list, experiment_name, experiment_description,
    experiment_folder, class_order, database_name,
):
    """Save the TXT file with explained metrics for all models."""
    experiment_folder = Path(experiment_folder)
    txt_path = experiment_folder / f"results_{experiment_name}.txt"

    lines = []
    sep = "=" * 70

    lines.append(sep)
    lines.append(f"RESULTS — {experiment_description.upper()}")
    lines.append(sep)
    lines.append(f"Experiment : {experiment_name}")
    lines.append(f"Database   : {database_name}")
    lines.append(f"Classes    : {class_order}")
    lines.append("")

    for result in results_list:
        model = result["model_name"]
        report = result["full_report"]

        lines.append(sep)
        lines.append(f"MODEL: {model}")
        lines.append(sep)
        lines.append("")

        lines.append("── OVERALL METRICS ──────────────────────────────────────────")
        lines.append(explain_metric("accuracy", result["accuracy"]))
        lines.append(explain_metric("balanced_accuracy", result["balanced_accuracy"]))
        lines.append(explain_metric("f1_macro", result["f1_macro"]))
        lines.append(explain_metric("f1_weighted", result["f1_weighted"]))
        lines.append("")

        lines.append("── METRICS PER CLASS ────────────────────────────────────────")
        for class_name in class_order:
            if class_name not in report:
                continue
            lines.append("")
            lines.append(f"  Class: {class_name}")
            lines.append("  " + explain_metric("precision", None, class_name, report))
            lines.append("  " + explain_metric("recall", None, class_name, report))
            lines.append("  " + explain_metric("f1", None, class_name, report))
            lines.append("  " + explain_metric("support", None, class_name, report))

        lines.append("")
        lines.append("── FULL REPORT (reference) ──────────────────────────────────")
        lines.append(result["report_text"])
        lines.append("")

    lines.append(sep)
    lines.append("MODEL COMPARISON")
    lines.append(sep)
    lines.append(
        f"{'Model':<22} {'Accuracy':>10} {'Bal. Acc.':>10} {'F1 Macro':>10} {'F1 Weighted':>11}"
    )
    lines.append("-" * 68)
    for r in sorted(results_list, key=lambda x: x["f1_macro"], reverse=True):
        lines.append(
            f"{r['model_name']:<22} "
            f"{r['accuracy']:>10.4f} "
            f"{r['balanced_accuracy']:>10.4f} "
            f"{r['f1_macro']:>10.4f} "
            f"{r['f1_weighted']:>11.4f}"
        )
    lines.append("")

    txt_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"  TXT saved : {txt_path}")
    return txt_path


def save_confusion_matrix(result, class_order, experiment_folder, experiment_name):
    """Save the 4x4 confusion matrix as PNG."""
    experiment_folder = Path(experiment_folder)
    model_file_name = result["model_name"].lower().replace(" ", "_")
    png_path = experiment_folder / f"confusion_matrix_{model_file_name}_{experiment_name}.png"

    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=result["confusion_matrix"],
        display_labels=class_order,
    )
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {result['model_name']}", fontsize=13)
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()

    print(f"  PNG saved : {png_path}")


def save_comparison_chart(results_list, experiment_folder, experiment_name):
    """Save the bar chart comparing the 3 models on 4 metrics."""
    experiment_folder = Path(experiment_folder)
    png_path = experiment_folder / f"model_comparison_{experiment_name}.png"

    names = [r["model_name"] for r in results_list]
    metrics = {
        "Accuracy": [r["accuracy"] for r in results_list],
        "Balanced Accuracy": [r["balanced_accuracy"] for r in results_list],
        "F1 Macro": [r["f1_macro"] for r in results_list],
        "F1 Weighted": [r["f1_weighted"] for r in results_list],
    }

    x = np.arange(len(names))
    width = 0.18
    fig, ax = plt.subplots(figsize=(13, 6))

    for i, (metric_name, values) in enumerate(metrics.items()):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=metric_name)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Metric value")
    ax.set_title(f"Model comparison — {experiment_name}", fontsize=13)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()

    print(f"  PNG saved : {png_path}")


def save_comparison_csv(results_list, experiment_folder, experiment_name):
    """Save the comparison table of metrics as CSV."""
    experiment_folder = Path(experiment_folder)
    csv_path = experiment_folder / f"comparison_table_{experiment_name}.csv"

    df_results = pd.DataFrame([
        {
            "model": r["model_name"],
            "accuracy": round(r["accuracy"], 4),
            "balanced_accuracy": round(r["balanced_accuracy"], 4),
            "f1_macro": round(r["f1_macro"], 4),
            "f1_weighted": round(r["f1_weighted"], 4),
        }
        for r in results_list
    ]).sort_values("f1_macro", ascending=False)

    df_results.to_csv(csv_path, sep=";", index=False)
    print(f"  CSV saved : {csv_path}")


def consolidate_learning_curve(results_dir, folder_pattern, model="Gradient Boosting"):
    """Read folders matching `folder_pattern` and aggregate the per-point CSVs.

    Returns (csv_path, png_path, dataframe). If no folder matches, returns
    (None, None, empty_dataframe).
    """
    results_dir = Path(results_dir)
    rows = []
    for folder in sorted(results_dir.glob(folder_pattern)):
        m = re.search(r"pct(\d+)", folder.name)
        if not m:
            continue
        pct = int(m.group(1))
        csvs = list(folder.glob("comparison_table_*.csv")) or \
            list(folder.glob("tabela_comparativa_*.csv"))
        if not csvs:
            continue
        df = pd.read_csv(csvs[0], sep=";")
        model_col = "model" if "model" in df.columns else "modelo"
        if model_col not in df.columns:
            continue
        row = df[df[model_col] == model]
        if row.empty:
            continue
        r = row.iloc[0]
        rows.append({
            "pct": pct,
            "accuracy": float(r["accuracy"] if "accuracy" in r else r["acuracia"]),
            "balanced_accuracy": float(
                r["balanced_accuracy"] if "balanced_accuracy" in r
                else r["acuracia_balanceada"]
            ),
            "f1_macro": float(r["f1_macro"]),
            "f1_weighted": float(
                r["f1_weighted"] if "f1_weighted" in r else r["f1_ponderado"]
            ),
        })

    df_curve = pd.DataFrame(rows).sort_values("pct").reset_index(drop=True)
    if df_curve.empty:
        print(f"[WARNING] No learning-curve folders found for pattern: {folder_pattern}")
        return None, None, df_curve

    base = folder_pattern.split("*")[0].rstrip("_")
    if base.startswith("curve_"):
        base = base[len("curve_"):]
    if base.endswith("_pct"):
        base = base[:-len("_pct")]
    csv_out = results_dir / f"learning_curve_{base}.csv"
    df_curve.to_csv(csv_out, sep=";", index=False)

    png_out = results_dir / f"learning_curve_{base}.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        df_curve["pct"], df_curve["balanced_accuracy"],
        marker="o", linewidth=2, label="Balanced accuracy",
    )
    ax.set_xlabel("Proportion (%)")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title(f"Learning curve — {model}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(png_out, dpi=300)
    plt.close()

    return csv_out, png_out, df_curve
