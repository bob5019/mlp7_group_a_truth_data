"""
metrics.py — 评价指标计算
=========================

支持单输出或多输出回归；当前训练流程会为温度和湿度模型分别调用。

所有指标基于反归一化后的真实物理单位计算。
"""
from __future__ import annotations


import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import warnings


def _safe_denominator(y_true: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """防止除零的安全分母。"""
    return np.maximum(np.abs(y_true), eps)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """
    计算所有评价指标。

    Args:
        y_true: 真实值（一维数组，针对单个输出变量）。
        y_pred: 预测值（一维数组，针对单个输出变量）。

    Returns:
        包含 MSE, RMSE, R², MAE, MaxAE, MBE, RE_mean, RE_std 的字典。
    """
    residuals = y_true - y_pred
    n = len(y_true)

    # MSE
    mse = np.mean(residuals ** 2)

    # RMSE
    rmse = np.sqrt(mse)

    # R²
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else float("nan")

    # MAE
    mae = np.mean(np.abs(residuals))

    # 最大绝对误差
    max_ae = np.max(np.abs(residuals))

    # Mean Bias Error
    mbe = np.mean(residuals)

    # 相对误差 RE = (y_true - y_pred) / y_true
    denom = _safe_denominator(y_true)
    re = residuals / denom
    re_mean = np.mean(re)
    re_std = np.std(re)

    return {
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "MAE": mae,
        "MaxAE": max_ae,
        "MBE": mbe,
        "RE_mean": re_mean,
        "RE_std": re_std,
    }


def compute_metrics_dataframe(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
    dataset_name: str,
) -> pd.DataFrame:
    """
    针对多输出计算指标并返回 DataFrame。

    Args:
        y_true: 真实值 (n_samples, n_outputs)。
        y_pred: 预测值 (n_samples, n_outputs)。
        target_names: 目标变量名称列表。
        dataset_name: 数据集名称（如 "train", "validation", "test"）。

    Returns:
        包含指标结果的 DataFrame。
    """
    records = []
    for i, name in enumerate(target_names):
        m = compute_metrics(y_true[:, i], y_pred[:, i])
        m["target"] = name
        m["dataset"] = dataset_name
        records.append(m)

    df = pd.DataFrame(records)
    # 调整列顺序
    cols = ["dataset", "target"] + [c for c in df.columns if c not in ("dataset", "target")]
    return df[cols]


def compute_relative_error_ranges(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
    dataset_name: str,
    thresholds: tuple = (1.0, 3.0, 5.0, 10.0, 15.0),
) -> pd.DataFrame:
    """
    统计相对误差落在各区间内的比例。

    Args:
        y_true: 真实值 (n_samples, n_outputs)。
        y_pred: 预测值 (n_samples, n_outputs)。
        target_names: 目标变量名称列表。
        dataset_name: 数据集名称。
        thresholds: 相对误差阈值列表（百分比）。

    Returns:
        包含误差区间统计的 DataFrame。
    """
    records = []
    for i, name in enumerate(target_names):
        denom = _safe_denominator(y_true[:, i])
        re_percent = np.abs((y_true[:, i] - y_pred[:, i]) / denom) * 100.0

        row = {"dataset": dataset_name, "target": name}
        for t in thresholds:
            ratio = np.mean(re_percent <= t)
            row[f"within_{t:.0f}pct"] = ratio
        records.append(row)

    return pd.DataFrame(records)


def compute_test_predictions_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
    original_indices: np.ndarray,
) -> pd.DataFrame:
    """
    生成测试集每个样本的详细预测结果。

    Args:
        y_true: 真实值 (n_samples, n_outputs)。
        y_pred: 预测值 (n_samples, n_outputs)。
        target_names: 目标变量名称列表。
        original_indices: 原始数据帧中的行索引。

    Returns:
        包含真实值、预测值、残差和相对误差的 DataFrame。
    """
    df = pd.DataFrame()
    df["original_index"] = original_indices

    for i, name in enumerate(target_names):
        residuals = y_true[:, i] - y_pred[:, i]
        denom = _safe_denominator(y_true[:, i])
        re = residuals / denom

        df[f"{name}_true"] = y_true[:, i]
        df[f"{name}_pred"] = y_pred[:, i]
        df[f"{name}_residual"] = residuals
        df[f"{name}_RE"] = re
        df[f"{name}_RE_percent"] = re * 100.0

    return df
