"""
ablation/plots.py — figures for the training-strategy ablation
===============================================================

Generates the ablation comparison figures into `ablation/results/figures/`.
This is a new module; `src/visualization.py` is left untouched.

Figures:
  1. `rmse_comparison.png`  — mean ± std RMSE per method, one panel per target.
  2. `delta_rmse_across_seeds.png` — per-seed ΔRMSE for Adam→LBFGS vs Adam→Adam.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt  # noqa: E402


METHOD_ORDER = ["Adam", "LBFGS", "Adam_then_Adam", "Adam_then_LBFGS"]

# Categorical palette (fixed, distinct, colour-blind friendly).
COLORS = {
    "Adam": "#4C78A8",
    "LBFGS": "#F58518",
    "Adam_then_Adam": "#54A24B",
    "Adam_then_LBFGS": "#E45756",
}

_METHOD_LABELS = {
    "Adam": "Adam",
    "LBFGS": "LBFGS",
    "Adam_then_Adam": "Adam→Adam",
    "Adam_then_LBFGS": "Adam→LBFGS",
}


def _method_label(method: str) -> str:
    return _METHOD_LABELS.get(method, method)


def plot_rmse_comparison(summary_df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Bar chart of mean ± std RMSE for the four methods, per target.
    """
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    targets = summary_df["target"].drop_duplicates().tolist()
    fig, axes = plt.subplots(1, len(targets), figsize=(6.25 * len(targets), 5.2), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, target in zip(axes, targets):
        sub = summary_df[summary_df["target"] == target].set_index("method")
        means = [float(sub.loc[m, "RMSE_mean"]) for m in METHOD_ORDER]
        stds = [float(sub.loc[m, "RMSE_std"]) for m in METHOD_ORDER]
        stds = [0.0 if not np.isfinite(s) else s for s in stds]

        x = np.arange(len(METHOD_ORDER))
        ax.bar(
            x,
            means,
            yerr=stds,
            capsize=5,
            width=0.62,
            color=[COLORS[m] for m in METHOD_ORDER],
            alpha=0.9,
            edgecolor="white",
            error_kw={"elinewidth": 1.2, "capthick": 1.2},
        )
        ax.set_xticks(x)
        ax.set_xticklabels([_method_label(m) for m in METHOD_ORDER], rotation=15)
        ax.set_ylabel("RMSE (physical units)")
        ax.set_title(f"{target} RMSE (mean ± std)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Ablation: test RMSE by training strategy", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "rmse_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_delta_rmse(delta_df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Per-seed ΔRMSE for the two second-stage strategies.

    ΔRMSE > 0 means the second stage improved over Adam-only.
    """
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    targets = delta_df["target"].drop_duplicates().tolist()
    fig, axes = plt.subplots(1, len(targets), figsize=(6.25 * len(targets), 5.2), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, target in zip(axes, targets):
        sub = delta_df[delta_df["target"] == target].sort_values("seed")
        seeds = sub["seed"].astype(str).tolist()
        x = np.arange(len(seeds))
        width = 0.38

        ax.bar(
            x - width / 2,
            sub["delta_rmse_lbfgs"].values,
            width=width,
            label="Adam→LBFGS",
            color=COLORS["Adam_then_LBFGS"],
            alpha=0.9,
            edgecolor="white",
        )
        ax.bar(
            x + width / 2,
            sub["delta_rmse_extra_adam"].values,
            width=width,
            label="Adam→Adam",
            color=COLORS["Adam_then_Adam"],
            alpha=0.9,
            edgecolor="white",
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(seeds)
        ax.set_xlabel("seed")
        ax.set_ylabel("ΔRMSE (> 0 = better than Adam-only)")
        ax.set_title(f"{target} ΔRMSE across seeds")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Ablation: ΔRMSE vs Adam-only, per seed", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "delta_rmse_across_seeds.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
