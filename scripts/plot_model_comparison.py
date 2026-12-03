"""
Generate separate publication-ready comparison charts for all evaluated
insider threat models from the saved JSON reports:
  1. output/reports/pr_roc_auc_comparison.png
  2. output/reports/precision_at_k_comparison.png
  3. output/reports/chance_multiplier_comparison.png

Usage:
    venv/bin/python scripts/plot_model_comparison.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STATIC_REPORT = Path("output/reports/model_comparison_report.json")
TEMPORAL_REPORT = Path("output/reports/temporal_evaluation_report.json")
OUT_DIR = Path("output/reports")


def load_metrics():
    """Load and merge static and temporal evaluation metrics in display order."""
    with open(STATIC_REPORT, "r") as f:
        static = json.load(f)
    with open(TEMPORAL_REPORT, "r") as f:
        temporal = json.load(f)

    return [
        ("One-Class SVDD", static["OC"], "#94a3b8"),
        ("Unsupervised AE", static["AE"], "#f59e0b"),
        ("Static CLF", static["CLF"], "#3b82f6"),
        ("Multi-Scale GRU (60d)", temporal["MultiScale_GRU"], "#8b5cf6"),
        ("Temporal GRU (14d)", temporal["Temporal_GRU"], "#10b981"),
    ]


def save_figure(fig, filename: str) -> Path:
    """Save a figure cleanly to the reports directory and close it."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart to {out_path}")
    return out_path


def plot_pr_roc_auc(models):
    """Save grouped bar chart comparing PR-AUC and ROC-AUC across models."""
    names = [m[0].replace(" (", "\n(") for m in models]
    colors = [m[2] for m in models]
    pr_aucs = [m[1]["pr_auc"] for m in models]
    roc_aucs = [m[1]["roc_auc"] for m in models]

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=180)
    fig.patch.set_facecolor("white")

    x = np.arange(len(names))
    width = 0.36
    bars_pr = ax.bar(
        x - width / 2,
        pr_aucs,
        width,
        label="PR-AUC",
        color=colors,
        edgecolor="#1e293b",
        linewidth=0.7,
    )
    bars_roc = ax.bar(
        x + width / 2,
        roc_aucs,
        width,
        label="ROC-AUC",
        color=colors,
        alpha=0.35,
        edgecolor=colors,
        linewidth=1.5,
        hatch="//",
    )

    for bar, val in zip(bars_pr, pr_aucs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    for bar, val in zip(bars_roc, roc_aucs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#475569",
        )

    ax.set_title("PR-AUC vs. ROC-AUC (150 Held-Out Test Users)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=10)
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    save_figure(fig, "pr_roc_auc_comparison.png")


def plot_precision_at_k(models):
    """Save Precision@K curve from P@10 through P@200 across models."""
    k_keys = ["P@10", "P@20", "P@50", "P@100", "P@200"]
    kx = np.arange(len(k_keys))

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=180)
    fig.patch.set_facecolor("white")

    for label, res, color in models:
        vals = [res["precision_at_k"].get(k, 0.0) * 100.0 for k in k_keys]
        lw = 2.8 if "14d" in label else 2.0
        ms = 7.0 if "14d" in label else 5.5
        ax.plot(kx, vals, marker="o", linewidth=lw, markersize=ms, label=label, color=color)

    ax.set_title("Analyst Triage Precision@K (Top-K Alert Accuracy)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(kx)
    ax.set_xticklabels(k_keys, fontsize=9.5)
    ax.set_ylim(-5, 108)
    ax.set_ylabel("Precision (%)", fontsize=10)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.62), fontsize=8.5, frameon=True)
    save_figure(fig, "precision_at_k_comparison.png")


def plot_chance_multiplier(models):
    """Save horizontal bar chart of PR-AUC improvement over random chance."""
    names = [m[0] for m in models]
    colors = [m[2] for m in models]
    multipliers = [m[1]["multiplier_over_chance"] for m in models]

    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=180)
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(names))
    hbars = ax.barh(y_pos, multipliers, color=colors, edgecolor="#1e293b", linewidth=0.7, height=0.56)
    for bar, val in zip(hbars, multipliers):
        ax.text(
            val + 6,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}x",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title("PR-AUC Lift Over Random Chance (0.0021 Baseline)", fontsize=12, fontweight="bold", pad=12)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlim(0, 360)
    ax.set_xlabel("Improvement Multiplier (x)", fontsize=10)
    save_figure(fig, "chance_multiplier_comparison.png")


def main():
    plt.style.use("seaborn-v0_8-whitegrid")
    models = load_metrics()
    plot_pr_roc_auc(models)
    plot_precision_at_k(models)
    plot_chance_multiplier(models)


if __name__ == "__main__":
    main()
