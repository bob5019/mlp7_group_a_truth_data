"""
utils.py — 通用工具函数
=======================

提供日志、设备选择、环境信息收集等通用功能。
"""
from __future__ import annotations


import sys
import platform
import time
import json
from pathlib import Path
from datetime import datetime
from typing import Optional

import torch
import numpy as np
import pandas as pd


def select_device(device_str: str = "auto") -> torch.device:
    """
    根据字符串选择计算设备。

    Args:
        device_str: "auto", "cpu", 或 "cuda"。

    Returns:
        torch.device 对象。

    Raises:
        ValueError: 如果指定了无效的设备字符串或 CUDA 不可用。
    """
    if device_str == "cpu":
        return torch.device("cpu")

    if device_str == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("指定了 CUDA 设备但 CUDA 不可用。")
        return torch.device("cuda")

    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raise ValueError(f"无效的设备参数: '{device_str}'。可选: 'auto', 'cpu', 'cuda'。")


def get_device_name(device: torch.device) -> str:
    """获取设备的可读名称。"""
    if device.type == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(device)})"
    return "CPU"


def get_env_info() -> dict:
    """
    收集运行环境信息。

    Returns:
        包含环境信息的字典。
    """
    import sklearn

    info = {
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "operating_system": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }
    return info


def save_environment_file(
    filepath: Path,
    env_info: dict,
    seed: int,
    elapsed_time: float,
    device: torch.device,
) -> None:
    """
    保存环境信息到文本文件。

    Args:
        filepath: 输出文件路径。
        env_info: get_env_info() 返回的字典。
        seed: 随机种子。
        elapsed_time: 运行耗时（秒）。
        device: 使用的设备。
    """
    lines = [
        "=" * 60,
        "MLP-7 Group A — 运行环境信息",
        "=" * 60,
        f"运行时间: {datetime.now().isoformat()}",
        f"Python 版本: {env_info['python_version'].split()[0]}",
        f"PyTorch 版本: {env_info['torch_version']}",
        f"NumPy 版本: {env_info['numpy_version']}",
        f"Pandas 版本: {env_info['pandas_version']}",
        f"scikit-learn 版本: {env_info['sklearn_version']}",
        f"操作系统: {env_info['operating_system']}",
        f"计算设备: {get_device_name(device)}",
        f"CUDA 可用: {env_info['cuda_available']}",
        f"CUDA 版本: {env_info['cuda_version']}",
        f"GPU: {env_info['gpu_name']}",
        f"随机种子: {seed}",
        f"总运行时间: {elapsed_time:.2f} 秒 ({elapsed_time/60:.2f} 分钟)",
        "=" * 60,
    ]
    filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_json(data: dict, filepath: Path) -> None:
    """将字典保存为 JSON 文件。"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def format_metric(value: float, precision: int = 4) -> str:
    """格式化指标数值。"""
    return f"{value:.{precision}f}"


import os  # noqa: E402 (用于 get_env_info 中的 os.cpu_count)
