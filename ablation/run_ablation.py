#!/usr/bin/env python3
"""Compare four optimizer paths independently for temperature and humidity models."""
from __future__ import annotations
import argparse
import copy
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg
from ablation.utils import evaluate_model
from src.data_loader import load_data
from src.model import MLPRegressor
from src.preprocessing import extract_model_data, fit_scalers, transform_data
from src.reproducibility import set_seed
from src.trainer import train_adam, train_lbfgs
from src.utils import select_device

METHODS = ("Adam", "LBFGS", "Adam_then_Adam", "Adam_then_LBFGS")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--split-indices", default=str(cfg.RESULTS_DIR / "split_indices.npz"))
    parser.add_argument("--adam-continue-epochs", type=int, default=500)
    parser.add_argument("--results-dir", default=str(ROOT / "ablation" / "results"))
    parser.add_argument("--skip-checkpoints", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def new_model(spec, device):
    return MLPRegressor(spec["input_dim"], cfg.HIDDEN_LAYERS, cfg.OUTPUT_DIM,
                        cfg.HIDDEN_ACTIVATION, cfg.WEIGHT_INIT, cfg.BIAS_INIT, cfg.DTYPE).to(device)


def from_state(spec, state, device):
    model = new_model(spec, device); model.load_state_dict(copy.deepcopy(state)); return model


def main() -> None:
    args = parse_args(); device = select_device(args.device); output = Path(args.results_dir)
    output.mkdir(parents=True, exist_ok=True); (output / "checkpoints").mkdir(exist_ok=True)
    df = load_data(args.data)
    saved = np.load(args.split_indices)
    if "idx_train" not in saved or "idx_test" not in saved:
        raise ValueError("split file must contain only the shared outer idx_train/idx_test contract")
    idx_train, idx_test = saved["idx_train"], saved["idx_test"]
    records = []

    for key, spec in cfg.MODEL_SPECS.items():
        arrays = extract_model_data(df, spec["input_features"], spec["target"], idx_train, idx_test)
        x_scaler, y_scaler = fit_scalers(arrays["X_train"], arrays["y_train"], cfg.FEATURE_RANGE)
        X_train, y_train = transform_data(arrays["X_train"], arrays["y_train"], x_scaler, y_scaler)
        X_test, _ = transform_data(arrays["X_test"], None, x_scaler, y_scaler)

        for seed in args.seeds:
            set_seed(seed); initial = new_model(spec, device).state_dict()
            method_models = {}

            adam, _, adam_time, _ = train_adam(from_state(spec, initial, device), X_train, y_train, device, cfg)
            method_models["Adam"] = (adam, adam_time)
            lbfgs, _, lbfgs_time, _ = train_lbfgs(from_state(spec, initial, device), X_train, y_train, device, cfg)
            method_models["LBFGS"] = (lbfgs, lbfgs_time)

            adam_base, _, stage1_time, _ = train_adam(from_state(spec, initial, device), X_train, y_train, device, cfg)
            continuation = SimpleNamespace(**{name: getattr(cfg, name) for name in dir(cfg) if name.isupper()})
            continuation.ADAM_EPOCHS = args.adam_continue_epochs
            adam2, _, stage2_time, _ = train_adam(adam_base, X_train, y_train, device, continuation)
            method_models["Adam_then_Adam"] = (adam2, stage1_time + stage2_time)

            adam_base, _, stage1_time, _ = train_adam(from_state(spec, initial, device), X_train, y_train, device, cfg)
            combo, _, stage2_time, _ = train_lbfgs(adam_base, X_train, y_train, device, cfg)
            method_models["Adam_then_LBFGS"] = (combo, stage1_time + stage2_time)

            for method, (model, elapsed) in method_models.items():
                metrics = evaluate_model(model, X_test, arrays["y_test"], y_scaler, device)
                records.append({"model": key, "target": spec["target"], "seed": seed,
                                "method": method, "training_time_seconds": elapsed, **metrics})
                if not args.skip_checkpoints:
                    torch.save({"model_state_dict": model.state_dict()},
                               output / "checkpoints" / f"{key}_seed_{seed}_{method.lower()}.pt")

    raw = pd.DataFrame(records); raw.to_csv(output / "raw_results.csv", index=False)
    summary = raw.groupby(["model", "target", "method"], as_index=False).agg(
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        MAE_mean=("MAE", "mean"), R2_mean=("R2", "mean"),
        training_time_mean=("training_time_seconds", "mean"))
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False))
    if not args.skip_plots:
        from ablation.plots import plot_rmse_comparison
        plot_rmse_comparison(summary, output / "figures")


if __name__ == "__main__":
    main()
