#!/usr/bin/env python3
"""Load either or both independent MLPs and predict their scalar targets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.data_loader import load_data
from src.model import MLPRegressor
from src.preprocessing import load_feature_names, load_scalers
from src.utils import get_device_name, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="models", help="Root containing temperature/ and humidity/")
    parser.add_argument("--model", choices=["temperature", "humidity", "both"], default="both")
    parser.add_argument("--input", required=True, help="CSV/XLSX input")
    parser.add_argument("--output", required=True, help="Output CSV")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def load_model(model_dir: Path, device: torch.device) -> tuple[MLPRegressor, dict]:
    config_path, weights_path = model_dir / "model_config.json", model_dir / "final_model.pt"
    if not config_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Incomplete model artifacts in {model_dir}")
    model_config = json.loads(config_path.read_text(encoding="utf-8"))
    model = MLPRegressor(
        input_dim=model_config["input_dim"], hidden_layers=model_config["hidden_layers"],
        output_dim=model_config["output_dim"], activation=model_config["activation"],
        weight_init=model_config["weight_init"], bias_init=model_config["bias_init"],
        dtype=model_config["dtype"],
    )
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    return model.to(device).eval(), model_config


def predict_one(df: pd.DataFrame, model_dir: Path, device: torch.device) -> pd.Series:
    model, model_config = load_model(model_dir, device)
    feature_names, target_names = load_feature_names(model_dir)
    missing = [name for name in feature_names if name not in df.columns]
    if missing:
        raise ValueError(f"{model_dir.name} model input is missing columns: {missing}")
    X_frame = df.loc[:, feature_names].apply(pd.to_numeric, errors="raise")
    if X_frame.isna().any().any() or not np.isfinite(X_frame.to_numpy()).all():
        raise ValueError(f"{model_dir.name} model input contains NaN/Inf")
    x_scaler, y_scaler = load_scalers(model_dir)
    X_scaled = x_scaler.transform(X_frame.to_numpy(dtype=np.float64))
    with torch.no_grad():
        y_scaled = model(torch.tensor(X_scaled, dtype=model._torch_dtype, device=device)).cpu().numpy()
    predicted = y_scaler.inverse_transform(y_scaled)[:, 0]
    output_name = model_config.get("output_column", f"Predicted {target_names[0]}")
    return pd.Series(predicted, index=df.index, name=output_name)


def main() -> None:
    args = parse_args()
    root, output = Path(args.model_dir), Path(args.output)
    device = select_device(args.device)
    df = load_data(args.input)
    keys = ["temperature", "humidity"] if args.model == "both" else [args.model]
    result = df.copy()
    for key in keys:
        prediction = predict_one(df, root / key, device)
        result[prediction.name] = prediction
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, float_format="%.6f")
    print(f"Device: {get_device_name(device)}")
    print(f"Predicted models: {', '.join(keys)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
