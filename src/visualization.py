"""Per-model train/test diagnostic plots with collision-free filenames."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 11, "figure.dpi": 300, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_scatter(y_true, y_pred, title, rmse, r2, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=.4, s=8, edgecolors="none")
    values = np.concatenate((y_true, y_pred)); lo, hi = values.min(), values.max()
    ax.plot([lo, hi], [lo, hi], "r--", label="y = x")
    ax.set(xlabel="Actual", ylabel="Predicted", title=title)
    ax.text(.05, .95, f"RMSE = {rmse:.4f}\n$R^2$ = {r2:.6f}", transform=ax.transAxes,
            va="top", bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": .5})
    ax.legend(); _save(fig, path)


def plot_relative_error(y_true, y_pred, title, path):
    values = (y_true - y_pred) / np.maximum(np.abs(y_true), 1e-12) * 100
    fig, ax = plt.subplots(figsize=(7, 5)); ax.hist(values, bins=60)
    ax.axvline(0, color="red", linestyle="--"); ax.set(xlabel="Relative error (%)", ylabel="Count", title=title)
    _save(fig, path)


def plot_residual_hist(y_true, y_pred, title, path):
    fig, ax = plt.subplots(figsize=(7, 5)); ax.hist(np.abs(y_true - y_pred), bins=60)
    ax.set(xlabel="Absolute residual", ylabel="Count", title=title); _save(fig, path)


def plot_residual_vs_pred(y_true, y_pred, title, path):
    fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(y_pred, y_true - y_pred, alpha=.4, s=8)
    ax.axhline(0, color="red", linestyle="--"); ax.set(xlabel="Predicted", ylabel="Residual", title=title)
    _save(fig, path)


def plot_loss(history: pd.DataFrame, model_key: str, path: Path) -> None:
    if history.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    adam = history[history.stage == "adam"]
    lbfgs = history[history.stage == "lbfgs"]
    if not adam.empty:
        ax.plot(adam.epoch, adam.train_loss, label="Adam training loss")
    if not lbfgs.empty:
        offset = int(adam.epoch.max()) if not adam.empty else 0
        ax.plot(offset + lbfgs.lbfgs_iter, lbfgs.train_loss, label="LBFGS training loss")
    ax.set_yscale("log"); ax.set(xlabel="Training step", ylabel="MSE", title=f"{model_key} training loss")
    ax.legend(); ax.grid(alpha=.3); _save(fig, path)


def generate_model_figures(model_key: str, target_name: str, y_train: np.ndarray,
                           y_train_pred: np.ndarray, y_test: np.ndarray, y_test_pred: np.ndarray,
                           metrics_train: pd.DataFrame, metrics_test: pd.DataFrame,
                           history: pd.DataFrame, figures_dir: Path) -> None:
    """Generate all retained diagnostics for one scalar-output model."""
    for split, true, pred, metrics in (("train", y_train, y_train_pred, metrics_train),
                                       ("test", y_test, y_test_pred, metrics_test)):
        row = metrics.iloc[0]
        true_1d, pred_1d = true[:, 0], pred[:, 0]
        title = f"{target_name} — {split} (n={len(true_1d)})"
        stem = f"{model_key}_{split}"
        plot_scatter(true_1d, pred_1d, title, row.RMSE, row.R2, figures_dir / f"{stem}_scatter.png")
        plot_relative_error(true_1d, pred_1d, title, figures_dir / f"{stem}_relative_error.png")
        plot_residual_hist(true_1d, pred_1d, title, figures_dir / f"{stem}_residual_hist.png")
        plot_residual_vs_pred(true_1d, pred_1d, title, figures_dir / f"{stem}_residual_vs_pred.png")
    plot_loss(history, model_key, figures_dir / f"{model_key}_loss_curve.png")
