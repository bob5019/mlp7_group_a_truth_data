#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""稳态工业数据变量筛选。

脚本只读 industrial_data_steady.csv，在内存副本上完成统计分析，并将
industrial_data_steady_train.csv 生成为原数据的纯“列筛选版本”。
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression


# =====================================
# 1. 用户配置区
# =====================================
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_PATH = SCRIPT_DIR / "industrial_data_steady.csv"
OUTPUT_TRAIN_PATH = SCRIPT_DIR / "industrial_data_steady_train.csv"
OUTPUT_DIR = SCRIPT_DIR

TIME_COL = "时间"
TEMP_TARGET = "SDHU阴极搅拌L1-01-送风温度"
HUM_TARGET = "SDHU阴极搅拌L1-01-送风湿度"

INPUT_ENCODINGS = ("utf-8-sig", "utf-8", "gbk")
OUTPUT_ENCODING = "utf-8-sig"
FEATURE_SELECTION_ON_TRAIN_ONLY = True
TRAIN_RATIO = 0.80
EXCLUDE_OTHER_TARGET = True
EXCLUDE_ALL_SETPOINTS = True

NEAR_CONSTANT_RATIO = 0.995
TIME_PROXY_THRESHOLD = 0.98
HIGH_CORR_THRESHOLD = 0.90
AUTO_REMOVE_REDUNDANT = False

MIN_PEARSON = 0.10
MIN_SPEARMAN = 0.10
MIN_MI_NORMALIZED = 0.10
W_PEARSON = 0.30
W_SPEARMAN = 0.30
W_MI = 0.40
RANDOM_STATE = 42

EXCLUDE_PATTERNS = [
    "flag_",
    "bad_data",
    "data_quality",
    "operating_invalid",
    "steady",
    "segment",
    "time_gap",
    "window_valid",
]

MANUAL_EXCLUDE_FEATURES = [
    "SDHU阴极搅拌L1-01-有功电能电量",
    "SDHU阴极搅拌L1-01-无功电能电量",
    "SDHU阴极搅拌L1-01-视在电能电量",
]
CUMULATIVE_PATTERNS = ("电能电量", "累计运行时间", "累计能耗")

CATEGORY_KEYWORDS = {
    "outside_air": ("新风温度", "新风湿度"),
    "return_air": ("回风温度", "回风湿度"),
    "airflow": ("送风机输出", "送风风量", "送风压力", "新风阀", "回风阀"),
    "cooling": ("表冷", "水阀"),
    "rotor_regeneration": ("再生", "转轮"),
    "reheat": ("再热"),
    "control_setpoint": ("设定",),
}

PLOT_TOP_N = 20
FEATURE_SET_SIZES = (5, 8, 10, 15, 20)


# =====================================
# 2. 数据读取与原文件保护
# =====================================
def calculate_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data(path: Path) -> tuple[pd.DataFrame, str]:
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在：{path}")
    last_error: Exception | None = None
    for encoding in INPUT_ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False), encoding
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeError(f"无法用 {INPUT_ENCODINGS} 解码输入文件") from last_error


# =====================================
# 3. 数据基础检查
# =====================================
def validate_configuration(df: pd.DataFrame) -> None:
    if INPUT_PATH.resolve() == OUTPUT_TRAIN_PATH.resolve():
        raise ValueError("输入与输出路径不能相同，禁止覆盖原文件")
    if not 0.0 < TRAIN_RATIO < 1.0:
        raise ValueError("TRAIN_RATIO 必须在 0 和 1 之间")
    if not np.isclose(W_PEARSON + W_SPEARMAN + W_MI, 1.0):
        raise ValueError("三个统计权重之和必须为 1")
    required = [TIME_COL, TEMP_TARGET, HUM_TARGET]
    missing = [column for column in required if column not in df.columns]
    if missing:
        print("当前全部列名：")
        print("\n".join(map(str, df.columns)))
        raise KeyError(f"缺少必需列：{missing}")


def inspect_dataset(df: pd.DataFrame) -> dict[str, object]:
    time_values = pd.to_datetime(df[TIME_COL], errors="coerce")
    numeric_count = len(df.select_dtypes(include=[np.number]).columns)
    info = {
        "rows": len(df),
        "columns": len(df.columns),
        "time_start": time_values.min(),
        "time_end": time_values.max(),
        "numeric_columns": numeric_count,
        "non_numeric_columns": len(df.columns) - numeric_count,
        "overall_missing_ratio": float(df.isna().mean().mean()),
    }
    print("========== 数据基础检查 ==========")
    for key, value in info.items():
        print(f"{key}: {value}")
    return info


def make_selection_frame(df: pd.DataFrame) -> pd.DataFrame:
    """按时间排序并仅取前段用于变量选择，不改变原表行序。"""
    if not FEATURE_SELECTION_ON_TRAIN_ONLY:
        return df.copy()
    parsed_time = pd.to_datetime(df[TIME_COL], errors="coerce")
    order = np.argsort(parsed_time.fillna(pd.Timestamp.max).to_numpy(), kind="stable")
    cutoff = max(1, int(len(df) * TRAIN_RATIO))
    return df.iloc[order[:cutoff]].copy()


# =====================================
# 4. 无效变量识别
# =====================================
def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def safe_correlation(first: pd.Series, second: pd.Series, method: str) -> float:
    """常量或有效配对不足时返回 NaN，避免相关系数运行时警告。"""
    pair = pd.concat([safe_numeric(first), safe_numeric(second)], axis=1).dropna()
    if len(pair) < 2 or pair.iloc[:, 0].nunique() <= 1 or pair.iloc[:, 1].nunique() <= 1:
        return np.nan
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method=method))


def detect_constant_features(df: pd.DataFrame) -> pd.DataFrame:
    protected = {TIME_COL, TEMP_TARGET, HUM_TARGET}
    rows: list[dict[str, object]] = []
    for feature in df.columns:
        if feature in protected:
            continue
        series = df[feature]
        counts = series.value_counts(dropna=False)
        nunique = int(series.nunique(dropna=True))
        dominant_value = counts.index[0] if len(counts) else np.nan
        dominant_ratio = float(counts.iloc[0] / len(series)) if len(series) else np.nan
        numeric = safe_numeric(series)
        std = float(numeric.std()) if numeric.notna().any() else np.nan
        reason = ""
        if nunique <= 1:
            reason = "constant"
        elif dominant_ratio >= NEAR_CONSTANT_RATIO:
            reason = "near_constant"
        if reason:
            rows.append(
                {
                    "feature": feature,
                    "nunique": nunique,
                    "std": std,
                    "dominant_value": dominant_value,
                    "dominant_value_ratio": dominant_ratio,
                    "reason": reason,
                }
            )
    return pd.DataFrame(
        rows,
        columns=["feature", "nunique", "std", "dominant_value", "dominant_value_ratio", "reason"],
    )


def detect_metadata_features(columns: list[str]) -> pd.DataFrame:
    rows = []
    for feature in columns:
        lowered = feature.lower()
        matched = [pattern for pattern in EXCLUDE_PATTERNS if pattern.lower() in lowered]
        if matched and feature not in {TIME_COL, TEMP_TARGET, HUM_TARGET}:
            rows.append({"feature": feature, "matched_patterns": ";".join(matched), "reason": "metadata"})
    return pd.DataFrame(rows, columns=["feature", "matched_patterns", "reason"])


def detect_manual_exclusions(columns: list[str]) -> pd.DataFrame:
    configured = set(MANUAL_EXCLUDE_FEATURES)
    rows = []
    for feature in columns:
        is_setpoint = EXCLUDE_ALL_SETPOINTS and "设定" in feature
        is_manual_or_cumulative = feature in configured or any(
            pattern in feature for pattern in CUMULATIVE_PATTERNS
        )
        matched = is_setpoint or is_manual_or_cumulative
        if matched and feature not in {TIME_COL, TEMP_TARGET, HUM_TARGET}:
            reason = "setpoint_exclude" if is_setpoint else "manual_or_cumulative_exclude"
            rows.append({"feature": feature, "reason": reason})
    return pd.DataFrame(rows, columns=["feature", "reason"])


def detect_time_proxy_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    sequence = pd.Series(np.arange(len(df), dtype=float), index=df.index)
    rows = []
    for feature in features:
        corr = safe_correlation(df[feature], sequence, "spearman")
        rows.append(
            {
                "feature": feature,
                "corr_with_time": corr,
                "time_proxy_warning": bool(pd.notna(corr) and abs(corr) >= TIME_PROXY_THRESHOLD),
            }
        )
    return pd.DataFrame(rows)


# =====================================
# 5. 物理变量分类
# =====================================
def categorize_feature(feature: str) -> str:
    # 设定值优先归入控制设定，避免同时被过程关键词抢先匹配。
    if "设定" in feature:
        return "control_setpoint"
    for category, keywords in CATEGORY_KEYWORDS.items():
        if category == "control_setpoint":
            continue
        if any(keyword in feature for keyword in keywords):
            return category
    return "other"


# =====================================
# 6-8. Pearson、Spearman、Mutual Information
# =====================================
def calculate_correlations(
    df: pd.DataFrame, features: list[str], target: str, method: str
) -> pd.DataFrame:
    rows = []
    target_values = safe_numeric(df[target])
    for feature in features:
        value = safe_correlation(df[feature], target_values, method)
        rows.append({"feature": feature, method: value, f"abs_{method}": abs(value) if pd.notna(value) else np.nan})
    return pd.DataFrame(rows)


def calculate_mutual_information(
    df: pd.DataFrame, features: list[str], target: str
) -> pd.DataFrame:
    target_values = safe_numeric(df[target])
    valid_target = target_values.notna()
    if valid_target.sum() < 3:
        raise ValueError(f"目标 {target} 的有效训练样本不足")

    usable: list[str] = []
    arrays: list[np.ndarray] = []
    for feature in features:
        values = safe_numeric(df.loc[valid_target, feature])
        if not values.notna().any():
            continue
        # 仅为 MI 计算临时填补中位数；绝不写回 df 或训练 CSV。
        arrays.append(values.fillna(values.median()).to_numpy(dtype=float))
        usable.append(feature)

    scores = np.zeros(len(features), dtype=float)
    if usable:
        matrix = np.column_stack(arrays)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            usable_scores = mutual_info_regression(
                matrix,
                target_values.loc[valid_target].to_numpy(dtype=float),
                random_state=RANDOM_STATE,
            )
        score_map = dict(zip(usable, usable_scores))
        scores = np.array([score_map.get(feature, 0.0) for feature in features], dtype=float)
    maximum = float(np.max(scores)) if len(scores) else 0.0
    normalized = scores / maximum if maximum > 0 else np.zeros_like(scores)
    return pd.DataFrame(
        {"feature": features, "mutual_information": scores, "mi_normalized": normalized}
    )


# =====================================
# 9. 综合评分与完整统计表
# =====================================
def minmax_normalize(series: pd.Series) -> pd.Series:
    values = series.fillna(0.0).astype(float)
    minimum, maximum = values.min(), values.max()
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum <= minimum:
        return pd.Series(np.zeros(len(values)), index=series.index, dtype=float)
    return (values - minimum) / (maximum - minimum)


def build_feature_analysis(
    selection_df: pd.DataFrame,
    target: str,
    other_target: str,
    constant_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    manual_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_features = [column for column in selection_df.columns if column not in {TIME_COL, target}]
    numeric_features = [
        feature
        for feature in all_features
        if pd.api.types.is_numeric_dtype(selection_df[feature])
    ]
    pearson = calculate_correlations(selection_df, numeric_features, target, "pearson")
    spearman = calculate_correlations(selection_df, numeric_features, target, "spearman")
    mi = calculate_mutual_information(selection_df, numeric_features, target)
    time_proxy = detect_time_proxy_features(selection_df, numeric_features)

    constant_map = constant_df.set_index("feature")["reason"].to_dict() if not constant_df.empty else {}
    metadata_set = set(metadata_df["feature"])
    manual_map = manual_df.set_index("feature")["reason"].to_dict() if not manual_df.empty else {}
    manual_set = set(manual_map)
    metric = pearson.merge(spearman, on="feature", how="outer").merge(mi, on="feature", how="outer")
    metric = metric.merge(time_proxy, on="feature", how="outer").set_index("feature")

    rows = []
    for feature in all_features:
        values = safe_numeric(selection_df[feature])
        reason = constant_map.get(feature, "")
        row = {
            "feature": feature,
            "category": categorize_feature(feature),
            "nunique": int(selection_df[feature].nunique(dropna=True)),
            "missing_ratio": float(selection_df[feature].isna().mean()),
            "std": float(values.std()) if values.notna().any() else np.nan,
            "pearson": np.nan,
            "abs_pearson": np.nan,
            "spearman": np.nan,
            "abs_spearman": np.nan,
            "mutual_information": np.nan,
            "mi_normalized": np.nan,
            "corr_with_time": np.nan,
            "time_proxy_warning": False,
            "constant": reason == "constant",
            "near_constant": reason == "near_constant",
            "metadata_flag": feature in metadata_set,
            "manual_exclude": feature in manual_set,
            "setpoint_exclude": manual_map.get(feature) == "setpoint_exclude",
        }
        if feature in metric.index:
            for key in (
                "pearson", "abs_pearson", "spearman", "abs_spearman",
                "mutual_information", "mi_normalized", "corr_with_time", "time_proxy_warning",
            ):
                row[key] = metric.at[feature, key]
        rows.append(row)

    analysis = pd.DataFrame(rows)
    analysis["abs_pearson_normalized"] = minmax_normalize(analysis["abs_pearson"])
    analysis["abs_spearman_normalized"] = minmax_normalize(analysis["abs_spearman"])
    analysis["stat_score"] = (
        W_PEARSON * analysis["abs_pearson_normalized"]
        + W_SPEARMAN * analysis["abs_spearman_normalized"]
        + W_MI * analysis["mi_normalized"].fillna(0.0)
    )

    def recommendation(row: pd.Series) -> str:
        if EXCLUDE_OTHER_TARGET and row["feature"] == other_target:
            return "exclude_other_target"
        if row["constant"]:
            return "exclude_constant"
        if row["near_constant"]:
            return "exclude_near_constant"
        if row["metadata_flag"]:
            return "exclude_metadata"
        if row["setpoint_exclude"]:
            return "exclude_setpoint"
        if row["manual_exclude"]:
            return "exclude_manual_or_cumulative"
        if pd.isna(row["mutual_information"]):
            return "exclude_non_numeric"
        passed = (
            row["abs_pearson"] >= MIN_PEARSON
            or row["abs_spearman"] >= MIN_SPEARMAN
            or row["mi_normalized"] >= MIN_MI_NORMALIZED
        )
        return "candidate" if passed else "low_statistical_signal"

    analysis["recommendation"] = analysis.apply(recommendation, axis=1)
    analysis = analysis.sort_values(["stat_score", "feature"], ascending=[False, True]).reset_index(drop=True)
    return analysis, pearson, spearman, mi


# =====================================
# 10. 共线性
# =====================================
def analyze_multicollinearity(
    df: pd.DataFrame, candidates: pd.DataFrame
) -> pd.DataFrame:
    features = candidates["feature"].tolist()
    columns = [
        "feature_1", "feature_2", "correlation", "abs_correlation",
        "score_1", "score_2", "recommend_keep", "recommend_remove",
    ]
    if len(features) < 2:
        return pd.DataFrame(columns=columns)
    corr = df[features].apply(safe_numeric).corr(method="spearman")
    score_map = candidates.set_index("feature")["stat_score"].to_dict()
    rows = []
    for i, first in enumerate(features):
        for second in features[i + 1 :]:
            value = corr.at[first, second]
            if pd.notna(value) and abs(value) >= HIGH_CORR_THRESHOLD:
                score_1, score_2 = score_map[first], score_map[second]
                keep, remove = (first, second) if score_1 >= score_2 else (second, first)
                rows.append(
                    {
                        "feature_1": first,
                        "feature_2": second,
                        "correlation": value,
                        "abs_correlation": abs(value),
                        "score_1": score_1,
                        "score_2": score_2,
                        "recommend_keep": keep,
                        "recommend_remove": remove,
                    }
                )
    return pd.DataFrame(rows, columns=columns).sort_values("abs_correlation", ascending=False, ignore_index=True)


def apply_optional_redundancy_removal(
    candidates: pd.DataFrame, high_corr: pd.DataFrame, model_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    kept = set(candidates["feature"])
    log_rows = []
    if AUTO_REMOVE_REDUNDANT:
        for row in high_corr.itertuples(index=False):
            if row.feature_1 in kept and row.feature_2 in kept:
                kept.discard(row.recommend_remove)
                log_rows.append(
                    {
                        "model": model_name,
                        "removed_feature": row.recommend_remove,
                        "kept_feature": row.recommend_keep,
                        "abs_correlation": row.abs_correlation,
                        "reason": "high_spearman_correlation_lower_score",
                    }
                )
    result = candidates[candidates["feature"].isin(kept)].copy()
    return result, pd.DataFrame(
        log_rows,
        columns=["model", "removed_feature", "kept_feature", "abs_correlation", "reason"],
    )


# =====================================
# 11. 候选变量筛选
# =====================================
def select_candidate_features(analysis: pd.DataFrame) -> pd.DataFrame:
    return analysis.loc[analysis["recommendation"] == "candidate"].copy().reset_index(drop=True)


def make_feature_sets(candidates: pd.DataFrame) -> dict[str, list[str]]:
    ranked = candidates.sort_values("stat_score", ascending=False)["feature"].tolist()
    return {f"Top{size}": ranked[: min(size, len(ranked))] for size in FEATURE_SET_SIZES}


# =====================================
# 12-13. 训练数据生成与一致性检查
# =====================================
def build_training_dataframe(
    df_original: pd.DataFrame, temp_features: list[str], hum_features: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    selected_feature_union = sorted(set(temp_features) | set(hum_features))
    train_columns = list(dict.fromkeys([TIME_COL, *selected_feature_union, TEMP_TARGET, HUM_TARGET]))
    return df_original.loc[:, train_columns].copy(), train_columns


def validate_training_dataframe(
    df_original: pd.DataFrame, df_train_final: pd.DataFrame, train_columns: list[str]
) -> None:
    assert len(df_train_final) == len(df_original), "变量筛选阶段不允许删除数据行"
    assert TIME_COL in df_train_final.columns
    assert TEMP_TARGET in df_train_final.columns
    assert HUM_TARGET in df_train_final.columns
    pd.testing.assert_frame_equal(
        df_train_final.reset_index(drop=True),
        df_original.loc[:, train_columns].reset_index(drop=True),
        check_dtype=False,
    )


# =====================================
# 14. 可视化
# =====================================
def configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_ranking(analysis: pd.DataFrame, column: str, title: str, output_path: Path) -> None:
    valid = analysis.dropna(subset=[column]).nlargest(PLOT_TOP_N, column).sort_values(column)
    fig_height = max(5.0, 0.35 * len(valid) + 1.5)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    ax.barh(valid["feature"], valid[column], color="#2E86AB")
    ax.set_xlabel(column)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_matrix(df: pd.DataFrame, features: list[str], title: str, output_path: Path) -> None:
    if not features:
        return
    corr = df[features].apply(safe_numeric).corr(method="spearman")
    size = max(8.0, min(18.0, 0.55 * len(features)))
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(features)), labels=features, rotation=90, fontsize=7)
    ax.set_yticks(range(len(features)), labels=features, fontsize=7)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def export_plots(prefix: str, analysis: pd.DataFrame, candidates: pd.DataFrame, df: pd.DataFrame) -> None:
    labels = {
        "abs_pearson": "Pearson 绝对值 Top 20",
        "abs_spearman": "Spearman 绝对值 Top 20",
        "mutual_information": "Mutual Information Top 20",
        "stat_score": "综合统计评分 Top 20",
    }
    suffixes = {
        "abs_pearson": "pearson_top20",
        "abs_spearman": "spearman_top20",
        "mutual_information": "mi_top20",
        "stat_score": "feature_score_top20",
    }
    for column, title in labels.items():
        # 排名图只展示通过排除规则的候选变量；完整统计仍保留在 analysis CSV/Excel。
        plot_ranking(candidates, column, title, OUTPUT_DIR / f"{prefix}_{suffixes[column]}.png")
    plot_correlation_matrix(
        df,
        candidates["feature"].tolist(),
        "候选变量 Spearman 相关矩阵",
        OUTPUT_DIR / f"{prefix}_correlation_matrix.png",
    )


# =====================================
# 15. 其他分析与输出
# =====================================
def analyze_setpoint_actual_pairs(df: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]
    setpoints = [column for column in numeric_columns if "设定" in column]
    actuals = [column for column in numeric_columns if "设定" not in column]
    rows = []
    for setpoint in setpoints:
        key = setpoint.split("设定", 1)[-1].replace("输出", "").replace("开度", "").replace("值", "")
        if not key:
            continue
        matches = [actual for actual in actuals if key in actual]
        for actual in matches:
            rows.append(
                {
                    "setpoint_feature": setpoint,
                    "actual_feature": actual,
                    "pearson": safe_correlation(df[setpoint], df[actual], "pearson"),
                    "spearman": safe_correlation(df[setpoint], df[actual], "spearman"),
                }
            )
    return pd.DataFrame(rows, columns=["setpoint_feature", "actual_feature", "pearson", "spearman"])


def write_feature_list(path: Path, features: list[str]) -> None:
    path.write_text("\n".join(features) + ("\n" if features else ""), encoding="utf-8-sig")


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def export_csv(frame: pd.DataFrame, filename: str) -> None:
    frame.to_csv(OUTPUT_DIR / filename, index=False, encoding=OUTPUT_ENCODING)


def export_excel_report(
    overview: pd.DataFrame,
    temp_analysis: pd.DataFrame,
    temp_candidates: pd.DataFrame,
    temp_corr: pd.DataFrame,
    hum_analysis: pd.DataFrame,
    hum_candidates: pd.DataFrame,
    hum_corr: pd.DataFrame,
    constants: pd.DataFrame,
    metadata: pd.DataFrame,
    manual: pd.DataFrame,
    pairs: pd.DataFrame,
) -> None:
    sheets = {
        "Overview": overview,
        "Temperature_All": temp_analysis,
        "Temperature_Candidates": temp_candidates,
        "Temperature_HighCorr": temp_corr,
        "Humidity_All": hum_analysis,
        "Humidity_Candidates": hum_candidates,
        "Humidity_HighCorr": hum_corr,
        "Removed_Constants": constants,
        "Removed_Metadata": metadata,
        "Manual_Excluded": manual,
        "Setpoint_Actual": pairs,
    }
    with pd.ExcelWriter(OUTPUT_DIR / "feature_selection_report.xlsx", engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            worksheet = writer.sheets[sheet_name]
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions


def print_model_summary(label: str, target: str, candidates: pd.DataFrame) -> None:
    print(f"========== {label}变量筛选 ==========")
    print(f"预测目标：\n{target}\n")
    print(f"候选特征数量：\n{len(candidates)}\n")
    print("Top 10：")
    for index, feature in enumerate(candidates["feature"].head(10), start=1):
        print(f"{index}. {feature}")
    print("=================================\n")


# =====================================
# 16. 主程序
# =====================================
def main() -> None:
    configure_chinese_font()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    input_hash_before = calculate_file_hash(INPUT_PATH)
    df, encoding = load_data(INPUT_PATH)
    df_original = df.copy(deep=True)
    df_train = df.copy(deep=True)
    del df  # 后续只使用只读检查副本和工作副本

    validate_configuration(df_original)
    original_shape = df_original.shape
    original_columns = df_original.columns.tolist()
    dataset_info = inspect_dataset(df_original)
    selection_df = make_selection_frame(df_train)
    print(f"读取编码: {encoding}")
    print(f"变量选择数据: {len(selection_df)} 行（总数据前 {TRAIN_RATIO:.0%} 时间段）\n")

    constants = detect_constant_features(selection_df)
    metadata = detect_metadata_features(selection_df.columns.tolist())
    manual = detect_manual_exclusions(selection_df.columns.tolist())

    temp_analysis, temp_pearson, temp_spearman, temp_mi = build_feature_analysis(
        selection_df, TEMP_TARGET, HUM_TARGET, constants, metadata, manual
    )
    hum_analysis, hum_pearson, hum_spearman, hum_mi = build_feature_analysis(
        selection_df, HUM_TARGET, TEMP_TARGET, constants, metadata, manual
    )
    temp_candidates = select_candidate_features(temp_analysis)
    hum_candidates = select_candidate_features(hum_analysis)

    temp_high_corr = analyze_multicollinearity(selection_df, temp_candidates)
    hum_high_corr = analyze_multicollinearity(selection_df, hum_candidates)
    temp_candidates, temp_log = apply_optional_redundancy_removal(temp_candidates, temp_high_corr, "temperature")
    hum_candidates, hum_log = apply_optional_redundancy_removal(hum_candidates, hum_high_corr, "humidity")
    redundancy_log = pd.concat([temp_log, hum_log], ignore_index=True)

    temp_features = temp_candidates["feature"].tolist()
    hum_features = hum_candidates["feature"].tolist()
    df_train_final, train_columns = build_training_dataframe(df_original, temp_features, hum_features)
    validate_training_dataframe(df_original, df_train_final, train_columns)

    setpoint_pairs = analyze_setpoint_actual_pairs(selection_df)
    non_numeric = pd.DataFrame(
        {
            "feature": [
                column
                for column in selection_df.columns
                if column not in {TIME_COL, TEMP_TARGET, HUM_TARGET}
                and not pd.api.types.is_numeric_dtype(selection_df[column])
            ],
            "reason": "non_numeric",
        }
    )

    # 保存所有中间统计结果。
    export_csv(constants, "removed_constant_features.csv")
    export_csv(metadata, "removed_metadata_features.csv")
    export_csv(manual, "manual_excluded_features.csv")
    export_csv(non_numeric, "removed_non_numeric_features.csv")
    export_csv(temp_pearson.sort_values("abs_pearson", ascending=False), "temperature_pearson.csv")
    export_csv(hum_pearson.sort_values("abs_pearson", ascending=False), "humidity_pearson.csv")
    export_csv(temp_spearman.sort_values("abs_spearman", ascending=False), "temperature_spearman.csv")
    export_csv(hum_spearman.sort_values("abs_spearman", ascending=False), "humidity_spearman.csv")
    export_csv(temp_mi.sort_values("mutual_information", ascending=False), "temperature_mutual_information.csv")
    export_csv(hum_mi.sort_values("mutual_information", ascending=False), "humidity_mutual_information.csv")
    export_csv(temp_analysis, "temperature_feature_analysis.csv")
    export_csv(hum_analysis, "humidity_feature_analysis.csv")
    export_csv(temp_candidates, "temperature_candidate_features.csv")
    export_csv(hum_candidates, "humidity_candidate_features.csv")
    export_csv(temp_high_corr, "high_correlation_pairs_temperature.csv")
    export_csv(hum_high_corr, "high_correlation_pairs_humidity.csv")
    export_csv(redundancy_log, "redundancy_removal_log.csv")
    export_csv(setpoint_pairs, "setpoint_actual_pairs.csv")

    write_feature_list(OUTPUT_DIR / "temperature_selected_features.txt", temp_features)
    write_feature_list(OUTPUT_DIR / "humidity_selected_features.txt", hum_features)
    write_json(OUTPUT_DIR / "temperature_feature_sets.json", make_feature_sets(temp_candidates))
    write_json(OUTPUT_DIR / "humidity_feature_sets.json", make_feature_sets(hum_candidates))

    export_plots("temperature", temp_analysis, temp_candidates, selection_df)
    export_plots("humidity", hum_analysis, hum_candidates, selection_df)

    overview = pd.DataFrame(
        [
            {"item": "input_path", "value": str(INPUT_PATH)},
            {"item": "input_sha256", "value": input_hash_before},
            {"item": "input_rows", "value": original_shape[0]},
            {"item": "input_columns", "value": original_shape[1]},
            {"item": "selection_rows", "value": len(selection_df)},
            {"item": "temperature_candidates", "value": len(temp_features)},
            {"item": "humidity_candidates", "value": len(hum_features)},
            {"item": "training_rows", "value": len(df_train_final)},
            {"item": "training_columns", "value": len(df_train_final.columns)},
            {"item": "auto_remove_redundant", "value": AUTO_REMOVE_REDUNDANT},
        ]
    )
    export_excel_report(
        overview, temp_analysis, temp_candidates, temp_high_corr,
        hum_analysis, hum_candidates, hum_high_corr,
        constants, metadata, manual, setpoint_pairs,
    )

    # 最后才写训练表；它只包含原表选中的列，且行和值已经逐一验证。
    df_train_final.to_csv(OUTPUT_TRAIN_PATH, index=False, encoding=OUTPUT_ENCODING)

    input_hash_after = calculate_file_hash(INPUT_PATH)
    integrity_pass = (
        input_hash_before == input_hash_after
        and df_original.shape == original_shape
        and df_original.columns.tolist() == original_columns
    )
    if not integrity_pass:
        raise RuntimeError("原始文件完整性检查失败：输入文件可能发生变化")

    print("\n========== 文件保护 ==========")
    print(f"输入文件：\n{INPUT_PATH.name}\n")
    print(f"原始文件哈希：\n{input_hash_before}")
    print(f"运行后原始文件哈希：\n{input_hash_after}\n")
    print("原始文件完整性：\nPASS")
    print("原始文件是否修改：\nNO\n")
    print(f"新训练文件：\n{OUTPUT_TRAIN_PATH.name}")
    print("==============================\n")

    print_model_summary("温度", TEMP_TARGET, temp_candidates)
    print_model_summary("湿度", HUM_TARGET, hum_candidates)

    print("========== 新训练数据 ==========")
    print(f"原始数据：\n{original_shape[0]} 行 × {original_shape[1]} 列\n")
    print(f"新训练数据：\n{len(df_train_final)} 行 × {len(df_train_final.columns)} 列\n")
    print("删除数据行：\n0\n")
    print(f"删除变量列：\n{original_shape[1] - len(df_train_final.columns)}\n")
    print(f"保留时间列：\n{'YES' if TIME_COL in df_train_final else 'NO'}\n")
    print(f"保留送风温度：\n{'YES' if TEMP_TARGET in df_train_final else 'NO'}\n")
    print(f"保留送风湿度：\n{'YES' if HUM_TARGET in df_train_final else 'NO'}\n")
    print("数据值一致性检查：\nPASS\n")
    print(f"输出：\n{OUTPUT_TRAIN_PATH}")
    print("==============================")
    print(f"总体缺失率（只报告、不修改）：{dataset_info['overall_missing_ratio']:.6%}")


if __name__ == "__main__":
    main()
