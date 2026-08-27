"""Data loading and quality checks for configured model columns."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def load_data(filepath: str | Path) -> pd.DataFrame:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"不支持的格式: {path.suffix}; 仅支持 CSV/XLSX/XLS")


def check_data_quality(
    df: pd.DataFrame,
    required_columns: list[str],
    drop_missing: bool = False,
    drop_duplicates: bool = False,
    drop_out_of_range: bool = False,
    input_ranges: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Validate only configured columns while retaining original row indices."""
    required_columns = list(dict.fromkeys(required_columns))
    report = {"original_rows": len(df), "original_columns": len(df.columns),
              "columns": list(df.columns), "issues": []}
    missing = [name for name in required_columns if name not in df.columns]
    if missing:
        raise ValueError(f"缺少必需列: {missing}\n必需列: {required_columns}")

    clean = df.loc[:, required_columns].copy()
    for column in required_columns:
        converted = pd.to_numeric(clean[column], errors="coerce")
        bad = converted.isna() & clean[column].notna()
        if bad.any():
            raise ValueError(f"列 '{column}' 含非数值数据，示例行: {clean.index[bad].tolist()[:10]}")
        clean[column] = converted

    clean.replace([np.inf, -np.inf], np.nan, inplace=True)
    nan_counts = clean.isna().sum()
    report["nan_counts"] = nan_counts.to_dict()
    report["total_nan"] = int(nan_counts.sum())
    if report["total_nan"]:
        report["issues"].append(f"发现 {report['total_nan']} 个缺失或无穷值。")
        if drop_missing:
            before = len(clean)
            clean.dropna(inplace=True)
            report["dropped_nan_rows"] = before - len(clean)
        else:
            raise ValueError("必需列包含缺失或无穷值；请启用 DROP_MISSING 或先清洗数据")

    duplicates = int(clean.duplicated().sum())
    report["duplicate_rows"] = duplicates
    if duplicates:
        report["issues"].append(f"发现 {duplicates} 个重复行。")
        if drop_duplicates:
            clean.drop_duplicates(inplace=True)

    range_violations = {}
    for column, (low, high) in (input_ranges or {}).items():
        if column not in clean:
            continue
        below, above = int((clean[column] < low).sum()), int((clean[column] > high).sum())
        if below or above:
            range_violations[column] = {"below_min": below, "above_max": above}
            if drop_out_of_range:
                clean = clean[clean[column].between(low, high)]
    report["range_violations"] = range_violations
    report["final_rows"] = len(clean)
    report["final_columns"] = len(clean.columns)
    report["dtypes"] = {k: str(v) for k, v in clean.dtypes.items()}
    report["basic_stats"] = {
        col: {"min": float(clean[col].min()), "max": float(clean[col].max()),
              "mean": float(clean[col].mean()), "std": float(clean[col].std())}
        for col in required_columns
    }
    return clean, report


def save_data_quality_report(report: dict, filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
