"""Utilities for test-only evaluation in the independent-model ablation."""
import numpy as np
import torch
from src.metrics import compute_metrics


def evaluate_model(model, X_test: np.ndarray, y_test_raw: np.ndarray, y_scaler,
                   device: torch.device) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.tensor(X_test, dtype=model._torch_dtype, device=device)).cpu().numpy()
    return compute_metrics(y_test_raw[:, 0], y_scaler.inverse_transform(pred_scaled)[:, 0])
