"""
reproducibility.py — 可重复性模块
================================

设置所有随机种子，确保实验可重复。

注意：即使固定所有随机种子，不同操作系统、硬件、CUDA 版本
和 PyTorch 版本仍可能产生轻微数值差异。
"""
from __future__ import annotations


import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    固定所有随机种子以确保可重复性。

    Args:
        seed: 随机种子值，默认 42（复现假设）。
    """
    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch CPU
    torch.manual_seed(seed)

    # PyTorch CUDA（如果可用）
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # cuDNN 确定性设置
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 额外保障：设置 CUDA 随机种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
