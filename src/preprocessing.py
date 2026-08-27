"""Shared outer split and model-specific normalization helpers."""
import json
from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def split_indices(df: pd.DataFrame, train_ratio: float = 0.80, test_ratio: float = 0.20,
                  random_seed: int = 42) -> dict[str, np.ndarray]:
    if abs(train_ratio + test_ratio - 1.0) > 1e-10:
        raise ValueError("train_ratio and test_ratio must sum to 1.0")
    # Keep exact duplicate rows in one partition. Industrial steady-state data
    # contains repeated operating points; row-wise random splitting would leak
    # identical examples into the final test set.
    groups = pd.util.hash_pandas_object(df, index=False).to_numpy()
    grouped_positions: dict[int, list[int]] = {}
    for position, group in enumerate(groups):
        grouped_positions.setdefault(int(group), []).append(position)
    rng = np.random.default_rng(random_seed)
    group_order = list(grouped_positions)
    rng.shuffle(group_order)
    target_test_rows = int(np.ceil(len(df) * test_ratio))
    selected: list[int] = []
    for group in group_order:
        positions = grouped_positions[group]
        if len(selected) + len(positions) <= target_test_rows:
            selected.extend(positions)
        if len(selected) == target_test_rows:
            break
    # Exact size is normally attainable because industrial data includes many
    # singleton groups. If not, take the smallest whole group that gets closest.
    if len(selected) < target_test_rows:
        remaining_groups = [grouped_positions[g] for g in group_order
                            if not any(pos in selected for pos in grouped_positions[g])]
        closest = min(remaining_groups, key=lambda p: abs(target_test_rows - len(selected) - len(p)))
        selected.extend(closest)
    test_positions = np.asarray(selected, dtype=int)
    train_positions = np.setdiff1d(np.arange(len(df)), test_positions, assume_unique=False)
    indices = df.index.to_numpy()
    return {"idx_train": indices[train_positions], "idx_test": indices[test_positions]}


def extract_model_data(df: pd.DataFrame, input_features: list[str], target: str,
                       idx_train: np.ndarray, idx_test: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "X_train": df.loc[idx_train, input_features].to_numpy(dtype=np.float64),
        "y_train": df.loc[idx_train, [target]].to_numpy(dtype=np.float64),
        "X_test": df.loc[idx_test, input_features].to_numpy(dtype=np.float64),
        "y_test": df.loc[idx_test, [target]].to_numpy(dtype=np.float64),
    }


def fit_scalers(X_train: np.ndarray, y_train: np.ndarray,
                feature_range: tuple[float, float] = (-1.0, 1.0)) -> tuple[MinMaxScaler, MinMaxScaler]:
    return (MinMaxScaler(feature_range=feature_range).fit(X_train),
            MinMaxScaler(feature_range=feature_range).fit(y_train))


def transform_data(X: Optional[np.ndarray], y: Optional[np.ndarray], x_scaler: MinMaxScaler,
                   y_scaler: MinMaxScaler) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    return (x_scaler.transform(X) if X is not None else None,
            y_scaler.transform(y) if y is not None else None)


def save_scalers(x_scaler: MinMaxScaler, y_scaler: MinMaxScaler, model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(x_scaler, model_dir / "x_scaler.pkl")
    joblib.dump(y_scaler, model_dir / "y_scaler.pkl")


def load_scalers(model_dir: Path) -> tuple[MinMaxScaler, MinMaxScaler]:
    return joblib.load(model_dir / "x_scaler.pkl"), joblib.load(model_dir / "y_scaler.pkl")


def save_feature_names(input_features: list[str], target: str, model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "feature_names.json").write_text(json.dumps(input_features, indent=2, ensure_ascii=False), encoding="utf-8")
    (model_dir / "target_names.json").write_text(json.dumps([target], indent=2, ensure_ascii=False), encoding="utf-8")


def load_feature_names(model_dir: Path) -> tuple[list[str], list[str]]:
    return (json.loads((model_dir / "feature_names.json").read_text(encoding="utf-8")),
            json.loads((model_dir / "target_names.json").read_text(encoding="utf-8")))


def save_split_indices(idx_train: np.ndarray, idx_test: np.ndarray, filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(filepath, idx_train=idx_train, idx_test=idx_test)
