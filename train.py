#!/usr/bin/env python3
"""Train independent temperature (6-30-30-1) and humidity (8-30-30-1) MLPs."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from src.data_loader import check_data_quality, load_data, save_data_quality_report
from src.metrics import compute_metrics_dataframe, compute_relative_error_ranges, compute_test_predictions_df
from src.model import MLPRegressor
from src.preprocessing import (extract_model_data, fit_scalers, save_feature_names,
                               save_scalers, save_split_indices, split_indices, transform_data)
from src.reproducibility import set_seed
from src.trainer import train_full_pipeline
from src.utils import get_device_name, get_env_info, save_environment_file, save_json, select_device
from src.visualization import generate_model_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV/XLSX data containing configured industrial columns")
    parser.add_argument("--config", default="config.py", help="Kept for CLI compatibility; configuration is imported from config.py")
    parser.add_argument("--device", default=cfg.DEVICE, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=cfg.RANDOM_SEED)
    return parser.parse_args()


def _predict(model, X: np.ndarray, scaler, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        scaled = model(torch.tensor(X, dtype=model._torch_dtype, device=device)).cpu().numpy()
    return scaler.inverse_transform(scaled)


def train_one_model(key: str, spec: dict, df: pd.DataFrame, indices: dict,
                    device: torch.device, seed: int) -> dict:
    """Train/save/evaluate one model without ever exposing final-test data to the trainer."""
    set_seed(seed)
    model_dir = cfg.MODELS_DIR / key
    result_dir = cfg.RESULTS_DIR / key
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    arrays = extract_model_data(df, spec["input_features"], spec["target"],
                                indices["idx_train"], indices["idx_test"])
    x_scaler, y_scaler = fit_scalers(arrays["X_train"], arrays["y_train"], cfg.FEATURE_RANGE)
    X_train, y_train = transform_data(arrays["X_train"], arrays["y_train"], x_scaler, y_scaler)
    X_test, _ = transform_data(arrays["X_test"], None, x_scaler, y_scaler)

    model = MLPRegressor(input_dim=spec["input_dim"], hidden_layers=cfg.HIDDEN_LAYERS,
                         output_dim=cfg.OUTPUT_DIM, activation=cfg.HIDDEN_ACTIVATION,
                         weight_init=cfg.WEIGHT_INIT, bias_init=cfg.BIAS_INIT,
                         dtype=cfg.DTYPE).to(device)
    print(f"\n{spec['display_name']}\n{'-' * len(spec['display_name'])}")
    print(f"Architecture: {spec['input_dim']}-{'-'.join(map(str, cfg.HIDDEN_LAYERS))}-{cfg.OUTPUT_DIM}")
    print("Activation: Tanh")
    print(f"X train/test shapes: {X_train.shape} / {X_test.shape}")

    trained = train_full_pipeline(model, X_train, y_train, device, cfg)
    final_model = trained["final_model"]
    torch.save({"model_state_dict": trained["adam_best_state"]}, model_dir / "adam_best_model.pt")
    torch.save({"model_state_dict": trained["lbfgs_best_state"]}, model_dir / "lbfgs_best_model.pt")
    torch.save({"model_state_dict": final_model.state_dict()}, model_dir / "final_model.pt")
    save_scalers(x_scaler, y_scaler, model_dir)
    save_feature_names(spec["input_features"], spec["target"], model_dir)

    total_params = sum(parameter.numel() for parameter in final_model.parameters())
    model_config = {
        "model_type": "MLPRegressor", "model_key": key, "input_dim": spec["input_dim"],
        "hidden_layers": cfg.HIDDEN_LAYERS, "output_dim": cfg.OUTPUT_DIM,
        "activation": cfg.HIDDEN_ACTIVATION, "weight_init": cfg.WEIGHT_INIT,
        "bias_init": cfg.BIAS_INIT, "dtype": cfg.DTYPE, "target": spec["target"],
        "input_features": spec["input_features"], "output_column": spec["output_column"],
        "final_stage": trained["final_stage"], "adam_train_loss": trained["adam_train_loss"],
        "lbfgs_train_loss": trained["lbfgs_train_loss"], "random_seed": seed,
        "train_ratio": cfg.TRAIN_RATIO, "test_ratio": cfg.TEST_RATIO,
        "validation_ratio": 0.0, "selection_metric": "training_mse", "total_params": total_params,
    }
    save_json(model_config, model_dir / "model_config.json")
    trained["history"].save(result_dir / "training_history.csv")

    y_train_pred = _predict(final_model, X_train, y_scaler, device)
    y_test_pred = _predict(final_model, X_test, y_scaler, device)
    target_names = [spec["target"]]
    metrics_train = compute_metrics_dataframe(arrays["y_train"], y_train_pred, target_names, "train")
    metrics_test = compute_metrics_dataframe(arrays["y_test"], y_test_pred, target_names, "test")
    metrics_train.to_csv(result_dir / "metrics_train.csv", index=False)
    metrics_test.to_csv(result_dir / "metrics_test.csv", index=False)
    pd.concat([
        compute_relative_error_ranges(arrays["y_train"], y_train_pred, target_names, "train"),
        compute_relative_error_ranges(arrays["y_test"], y_test_pred, target_names, "test"),
    ], ignore_index=True).to_csv(result_dir / "relative_error_ranges.csv", index=False)
    compute_test_predictions_df(arrays["y_test"], y_test_pred, target_names,
                                indices["idx_test"]).to_csv(result_dir / "test_predictions.csv", index=False)
    generate_model_figures(key, spec["target"], arrays["y_train"], y_train_pred,
                           arrays["y_test"], y_test_pred, metrics_train, metrics_test,
                           trained["history"].to_dataframe(), cfg.FIGURES_DIR)

    train_row, test_row = metrics_train.iloc[0], metrics_test.iloc[0]
    print(f"Train MAE: {train_row.MAE:.6f}\nTrain RMSE: {train_row.RMSE:.6f}\nTrain R2: {train_row.R2:.6f}")
    print(f"Test MAE: {test_row.MAE:.6f}\nTest RMSE: {test_row.RMSE:.6f}\nTest R2: {test_row.R2:.6f}")
    return {"model_key": key, "architecture": f"{spec['input_dim']}-30-30-1",
            "train_samples": len(X_train), "test_samples": len(X_test),
            "final_stage": trained["final_stage"], "metrics_train": metrics_train.to_dict("records"),
            "metrics_test": metrics_test.to_dict("records"), "model_dir": str(model_dir),
            "training_time_seconds": trained["total_time"]}


def main() -> None:
    args = parse_args()
    started = time.time()
    for directory in (cfg.MODELS_DIR, cfg.RESULTS_DIR, cfg.FIGURES_DIR, cfg.LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    print(f"Device: {get_device_name(device)} | dtype: {cfg.DTYPE} | seed: {args.seed}")

    required = []
    for spec in cfg.MODEL_SPECS.values():
        required.extend(spec["input_features"] + [spec["target"]])
    df, report = check_data_quality(load_data(args.data), list(dict.fromkeys(required)),
                                    cfg.DROP_MISSING, cfg.DROP_DUPLICATES, cfg.DROP_OUT_OF_RANGE)
    report.update({"data_file": args.data, "drop_missing": cfg.DROP_MISSING,
                   "drop_duplicates": cfg.DROP_DUPLICATES, "drop_out_of_range": cfg.DROP_OUT_OF_RANGE})
    save_data_quality_report(report, cfg.RESULTS_DIR / "data_quality_report.json")
    if len(df) < 2:
        raise ValueError("At least two usable rows are required")

    indices = split_indices(df, cfg.TRAIN_RATIO, cfg.TEST_RATIO, args.seed)
    save_split_indices(indices["idx_train"], indices["idx_test"], cfg.RESULTS_DIR / "split_indices.npz")
    print(f"Shared split: {len(indices['idx_train'])} training ({cfg.TRAIN_RATIO:.0%}), "
          f"{len(indices['idx_test'])} final test ({cfg.TEST_RATIO:.0%}); no validation split")

    summaries = [train_one_model(key, spec, df, indices, device, args.seed)
                 for key, spec in cfg.MODEL_SPECS.items()]
    elapsed = time.time() - started
    save_json({"models": summaries, "random_seed": args.seed, "data_file": args.data,
               "train_samples": len(indices["idx_train"]), "test_samples": len(indices["idx_test"]),
               "internal_validation_used": False,
               "test_isolation": "test indices are passed only to post-training evaluation",
               "total_time_seconds": elapsed, "device_used": get_device_name(device)},
              cfg.RESULTS_DIR / "run_summary.json")
    save_environment_file(cfg.RESULTS_DIR / "environment.txt", get_env_info(), args.seed, elapsed, device)
    print(f"\nCompleted in {elapsed:.1f}s. Models: {cfg.MODELS_DIR / 'temperature'}, {cfg.MODELS_DIR / 'humidity'}")


if __name__ == "__main__":
    main()
