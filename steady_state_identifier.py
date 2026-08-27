# -*- coding: utf-8 -*-
"""工业历史数据稳态识别（独立脚本）。

输入必须是已经完成异常、冻结数据处理的 CSV/Excel。本脚本不会补行、插值、
平滑或覆盖原文件；所有 rolling 均限制在单个连续运行段内。
"""
from __future__ import annotations

import operator
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# =====================================
# 1. 用户配置（TODO 均需结合现场知识确认）
# =====================================
INPUT_FILE = Path("data/processed/industrial_data_clean.csv")
# 本次已配置第一版人工阈值，单独输出以保留无阈值基线结果。
OUTPUT_DIR = Path("results/steady_state_threshold_v1")
PLOT_DIR = OUTPUT_DIR / "diagnostic_plots"
TIME_COL = "时间"

EXPECTED_INTERVAL_MIN = 1.0
MAX_TIME_GAP_MIN = 3.0  # TODO：初值；结合 time_gap_distribution.csv 再确认

# 当前清洗数据的真实列。机组运行信号是最直接的动作状态位。
RUNNING_RULES: dict[str, dict[str, Any]] = {
    "SDHU阴极搅拌L1-01-机组运行信号": {"operator": "==", "threshold": 1},
}
RUNNING_LOGIC = "AND"  # AND / OR
MIN_ON_DURATION_MIN = 3.0
MIN_OFF_DURATION_MIN = 3.0

MIN_RUN_SEGMENT_MIN = 60.0
STARTUP_BUFFER_MIN = 30.0  # TODO：用诊断图核对启动后指标收敛时间
SHUTDOWN_BUFFER_MIN = 10.0  # TODO：用包含真实停机过程的数据核对

# 选用真实过程变量，不使用所有数值列，也不把目标值替换为平滑值。
STEADY_VARS = [
    "SDHU阴极搅拌L1-01-送风机输出显示",
    "SDHU阴极搅拌L1-01-送风风量",
    "SDHU阴极搅拌L1-01-送风温度",
    "SDHU阴极搅拌L1-01-送风湿度",
    "SDHU阴极搅拌L1-01-再生风温度",
    "SDHU阴极搅拌L1-01-再生排风温度",
]
STEADY_WINDOW_MIN = 20.0
MIN_VALID_RATIO = 0.90

# 第一版人工阈值；未配置的变量仍输出诊断指标，但不参与联合硬判定。
STEADY_THRESHOLDS = {
    "SDHU阴极搅拌L1-01-送风机输出显示": {
        "std_max": 0.30, "slope_abs_max": 0.03, "range_max": 1.00,
    },
    "SDHU阴极搅拌L1-01-送风风量": {
        "std_max": None, "slope_abs_max": None, "range_max": None,
    },
    "SDHU阴极搅拌L1-01-送风温度": {
        "std_max": 0.15, "slope_abs_max": 0.02, "range_max": 0.50,
    },
    "SDHU阴极搅拌L1-01-送风湿度": {
        "std_max": 0.30, "slope_abs_max": 0.04, "range_max": 1.00,
    },
    "SDHU阴极搅拌L1-01-再生风温度": {
        "std_max": 0.60, "slope_abs_max": 0.12, "range_max": 2.00,
    },
    "SDHU阴极搅拌L1-01-再生排风温度": {
        "std_max": None, "slope_abs_max": None, "range_max": None,
    },
}
STEADY_COMBINE_MODE = "STRICT"  # STRICT / RATIO
MIN_STEADY_RATIO = 0.80
MIN_STEADY_DURATION_MIN = 30.0

PLOT_TOP_N_SEGMENTS = 5
PLOT_VARS = STEADY_VARS
CSV_ENCODING = "utf-8-sig"


OPS = {
    ">": operator.gt, ">=": operator.ge, "<": operator.lt,
    "<=": operator.le, "==": operator.eq, "!=": operator.ne,
}


def _require_columns(df: pd.DataFrame, columns: list[str], purpose: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{purpose}缺少配置列：{missing}\n可用列：{df.columns.tolist()}")


def _covered_duration_min(times: pd.Series) -> float:
    """离散采样覆盖时长：末点-首点再加一个理论采样周期。"""
    if times.empty:
        return 0.0
    return max(0.0, (times.iloc[-1] - times.iloc[0]).total_seconds() / 60.0) + EXPECTED_INTERVAL_MIN


# =====================================
# 2. 数据读取
# =====================================
def load_data(path: Path) -> tuple[pd.DataFrame, list[str]]:
    if not path.exists():
        raise FileNotFoundError(f"输入文件不存在：{path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError("仅支持 .csv/.xlsx/.xls")
    original_cols = df.columns.tolist()
    _require_columns(df, [TIME_COL], "时间分析")
    parsed = pd.to_datetime(df[TIME_COL], errors="coerce")
    if parsed.isna().any():
        examples = df.loc[parsed.isna(), TIME_COL].head(5).tolist()
        raise ValueError(f"发现 {parsed.isna().sum()} 个非法时间戳，例如：{examples}")
    df[TIME_COL] = parsed
    df = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    return df, original_cols


# =====================================
# 3. 时间连续性分析
# =====================================
def analyze_time_gaps(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    out = df.copy()
    out["time_gap_min"] = out[TIME_COL].diff().dt.total_seconds().div(60)
    out["flag_time_gap"] = out["time_gap_min"].gt(EXPECTED_INTERVAL_MIN + 1e-9).fillna(False)
    out["flag_large_time_gap"] = out["time_gap_min"].gt(MAX_TIME_GAP_MIN).fillna(False)
    positive = out.loc[out["time_gap_min"] > 0, "time_gap_min"]
    bins = pd.Series({
        "约1 min": int(np.isclose(positive, 1).sum()),
        "约2 min": int(np.isclose(positive, 2).sum()),
        "约3 min": int(np.isclose(positive, 3).sum()),
        "4~5 min": int(positive.between(4, 5, inclusive="both").sum()),
        "5~10 min": int(((positive > 5) & (positive <= 10)).sum()),
        "10~30 min": int(((positive > 10) & (positive <= 30)).sum()),
        ">30 min": int((positive > 30).sum()),
    }, name="count")
    distribution = bins.rename_axis("gap_range").reset_index()
    distribution["ratio"] = distribution["count"] / max(len(positive), 1)
    q = positive.quantile([.5, .9, .95, .99]) if not positive.empty else pd.Series(dtype=float)
    stats = {
        "n_rows": len(out), "start": out[TIME_COL].min(), "end": out[TIME_COL].max(),
        "duplicate_timestamps": int(out[TIME_COL].duplicated().sum()),
        "non_positive_gaps": int((out["time_gap_min"] <= 0).sum()),
        "main_interval_min": float(positive.mode().iloc[0]) if not positive.empty else np.nan,
        "P50": q.get(.5, np.nan), "P90": q.get(.9, np.nan),
        "P95": q.get(.95, np.nan), "P99": q.get(.99, np.nan),
        "max": positive.max() if not positive.empty else np.nan,
    }
    return out, distribution, stats


def plot_time_gap_distribution(df: pd.DataFrame, path: Path) -> None:
    gaps = df.loc[df["time_gap_min"] > 0, "time_gap_min"].clip(upper=60)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(gaps, bins=np.arange(.5, 61.5, 1), color="#4472C4", edgecolor="white")
    ax.axvline(MAX_TIME_GAP_MIN, color="crimson", ls="--", label=f"切段阈值 {MAX_TIME_GAP_MIN:g} min")
    ax.set(xlabel="time_gap_min（>60 min 截断显示）", ylabel="频数", title="时间间隔分布")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


# =====================================
# 4. 设备启停识别
# =====================================
def describe_running_candidates(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(RUNNING_RULES)
    _require_columns(df, cols, "启停识别")
    rows = []
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce")
        qs = s.quantile([.1, .25, .5, .75, .9, .95])
        rows.append({"variable": col, "min": s.min(), "max": s.max(), "mean": s.mean(),
                     "median": s.median(), "P10": qs.get(.1), "P25": qs.get(.25),
                     "P50": qs.get(.5), "P75": qs.get(.75), "P90": qs.get(.9), "P95": qs.get(.95),
                     "n_unique": s.nunique(dropna=True)})
    return pd.DataFrame(rows)


def detect_running_state(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(); masks = []
    _require_columns(out, list(RUNNING_RULES), "启停识别")
    for col, rule in RUNNING_RULES.items():
        op, threshold = rule.get("operator"), rule.get("threshold")
        if threshold is None:
            raise ValueError(f"运行阈值未配置：{col}。请先查看 running_variable_distribution.csv。")
        if op not in OPS:
            raise ValueError(f"不支持的运行运算符：{op}")
        values = pd.to_numeric(out[col], errors="coerce")
        masks.append(OPS[op](values, threshold).fillna(False))
    if not masks:
        raise ValueError("RUNNING_RULES 不能为空")
    logic = RUNNING_LOGIC.upper()
    if logic not in {"AND", "OR"}:
        raise ValueError("RUNNING_LOGIC 必须为 AND 或 OR")
    matrix = pd.concat(masks, axis=1)
    out["flag_running_raw"] = matrix.all(axis=1) if logic == "AND" else matrix.any(axis=1)
    return out


# =====================================
# 5. 状态去抖
# =====================================
def debounce_running_state(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(); state = out["flag_running_raw"].astype(bool).to_numpy(copy=True)
    # 大时间缺口将去抖域切开，禁止跨缺口连接 OFF/ON。
    block = out["flag_large_time_gap"].cumsum().to_numpy()
    times = out[TIME_COL]
    for _ in range(5):
        changed = False
        starts = np.r_[0, np.flatnonzero((state[1:] != state[:-1]) | (block[1:] != block[:-1])) + 1]
        ends = np.r_[starts[1:], len(state)]
        for k, (a, b) in enumerate(zip(starts, ends)):
            duration = _covered_duration_min(times.iloc[a:b])
            if state[a] and duration < MIN_ON_DURATION_MIN:
                state[a:b] = False; changed = True
            elif (not state[a]) and duration < MIN_OFF_DURATION_MIN and k > 0 and k + 1 < len(starts):
                left_a, right_a = starts[k - 1], starts[k + 1]
                if block[left_a] == block[a] == block[right_a] and state[left_a] and state[right_a]:
                    state[a:b] = True; changed = True
        if not changed:
            break
    out["flag_running"] = state
    return out


# =====================================
# 6. 连续运行段划分
# =====================================
def assign_run_segments(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(); running = out["flag_running"].astype(bool)
    starts = running & (~running.shift(fill_value=False) | out["flag_large_time_gap"])
    ids = starts.cumsum().astype("Int64")
    out["run_segment_id"] = ids.where(running, pd.NA)
    out["flag_short_segment"] = False
    for _, idx in out.loc[running].groupby("run_segment_id").groups.items():
        if _covered_duration_min(out.loc[idx, TIME_COL]) < MIN_RUN_SEGMENT_MIN:
            out.loc[idx, "flag_short_segment"] = True
    return out


# =====================================
# 7. 启停过渡段
# =====================================
def mark_transition_periods(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["flag_startup_transient"] = False; out["flag_shutdown_transient"] = False
    for _, idx in out.dropna(subset=["run_segment_id"]).groupby("run_segment_id").groups.items():
        t = out.loc[idx, TIME_COL]; start, end = t.iloc[0], t.iloc[-1]
        out.loc[idx, "flag_startup_transient"] = t.lt(start + pd.Timedelta(minutes=STARTUP_BUFFER_MIN)).to_numpy()
        out.loc[idx, "flag_shutdown_transient"] = t.gt(end - pd.Timedelta(minutes=SHUTDOWN_BUFFER_MIN)).to_numpy()
    out["flag_transition"] = out["flag_startup_transient"] | out["flag_shutdown_transient"]
    return out


# =====================================
# 8/9. 稳态窗口指标与有效率
# =====================================
def _rolling_slope(window: pd.Series) -> float:
    valid = window.dropna()
    if len(valid) < 2:
        return np.nan
    x = (valid.index - valid.index[0]).total_seconds().to_numpy() / 60.0
    if np.ptp(x) == 0:
        return np.nan
    return float(linregress(x, valid.to_numpy(dtype=float)).slope)


def _time_rolling_metrics(values: pd.Series, times: pd.DatetimeIndex, window: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用滚动充分统计量计算 std/slope/range，斜率单位为变量单位/min。"""
    y = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    # 每个运行段从 0 min 开始，避免绝对时间平方造成浮点消减误差。
    x = (times - times[0]).total_seconds().to_numpy(dtype=float) / 60.0
    valid = np.isfinite(y)
    base = pd.DataFrame({
        "n": valid.astype(float), "x": np.where(valid, x, 0.0),
        "y": np.where(valid, y, 0.0), "xx": np.where(valid, x * x, 0.0),
        "xy": np.where(valid, x * y, 0.0),
    }, index=times)
    sums = base.rolling(window, closed="right").sum()
    n, sx, sy, sxx, sxy = (sums[c].to_numpy() for c in ("n", "x", "y", "xx", "xy"))
    denominator = n * sxx - sx * sx
    slope = np.divide(n * sxy - sx * sy, denominator,
                      out=np.full(len(y), np.nan), where=(n >= 2) & (np.abs(denominator) > 1e-12))
    series = pd.Series(y, index=times)
    roll = series.rolling(window, closed="right", min_periods=2)
    std = roll.std(ddof=1).to_numpy()
    value_range = (roll.max() - roll.min()).to_numpy()
    return std, slope, value_range


def calculate_window_valid_ratio(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(); expected = max(1, int(round(STEADY_WINDOW_MIN / EXPECTED_INTERVAL_MIN)))
    out["window_expected_count"] = expected
    out["window_actual_count"] = 0
    window = f"{STEADY_WINDOW_MIN:g}min"
    for _, idx in out.dropna(subset=["run_segment_id"]).groupby("run_segment_id").groups.items():
        tmp = pd.Series(1, index=pd.DatetimeIndex(out.loc[idx, TIME_COL]), dtype=float)
        counts = tmp.rolling(window, closed="right").count().to_numpy(dtype=int)
        out.loc[idx, "window_actual_count"] = counts
    out["window_valid_ratio"] = (out["window_actual_count"] / expected).clip(upper=1.0)
    out["flag_window_valid"] = out["window_valid_ratio"].ge(MIN_VALID_RATIO) & out["flag_running"]
    return out


def calculate_steady_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(); _require_columns(out, STEADY_VARS, "稳态指标")
    window = f"{STEADY_WINDOW_MIN:g}min"
    for var in STEADY_VARS:
        out[f"{var}__rolling_std"] = np.nan
        out[f"{var}__rolling_slope"] = np.nan
        out[f"{var}__rolling_range"] = np.nan
    for _, idx in out.dropna(subset=["run_segment_id"]).groupby("run_segment_id").groups.items():
        times = pd.DatetimeIndex(out.loc[idx, TIME_COL])
        for var in STEADY_VARS:
            std, slope, value_range = _time_rolling_metrics(out.loc[idx, var], times, window)
            out.loc[idx, f"{var}__rolling_std"] = std
            out.loc[idx, f"{var}__rolling_slope"] = slope
            out.loc[idx, f"{var}__rolling_range"] = value_range
    return out


# =====================================
# 10. 稳态判定
# =====================================
def detect_steady_state(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    out = df.copy(); configured_vars = []
    for var in STEADY_VARS:
        thresholds = STEADY_THRESHOLDS.get(var)
        if thresholds is None:
            raise KeyError(f"STEADY_THRESHOLDS 缺少变量：{var}")
        tests = [out["flag_window_valid"]]
        used = False
        for key, metric in (("std_max", "rolling_std"), ("slope_abs_max", "rolling_slope"), ("range_max", "rolling_range")):
            limit = thresholds.get(key)
            if limit is not None:
                values = out[f"{var}__{metric}"].abs() if key == "slope_abs_max" else out[f"{var}__{metric}"]
                tests.append(values.le(float(limit))); used = True
        # 无任何阈值时不把变量误标为稳定。
        out[f"{var}__steady"] = pd.concat(tests, axis=1).all(axis=1) if used else False
        if used:
            configured_vars.append(var)
    ready = bool(configured_vars)
    if not ready:
        out["flag_steady_candidate"] = False
        return out, False
    matrix = out[[f"{v}__steady" for v in configured_vars]]
    mode = STEADY_COMBINE_MODE.upper()
    if mode == "STRICT":
        combined = matrix.all(axis=1)
    elif mode == "RATIO":
        combined = matrix.mean(axis=1).ge(MIN_STEADY_RATIO)
    else:
        raise ValueError("STEADY_COMBINE_MODE 必须为 STRICT 或 RATIO")
    out["flag_steady_candidate"] = combined & out["flag_window_valid"]
    return out, True


# =====================================
# 11. 连续稳态确认（按真实时间）
# =====================================
def confirm_continuous_steady(df: pd.DataFrame, thresholds_ready: bool) -> pd.DataFrame:
    out = df.copy(); out["flag_steady"] = False
    if not thresholds_ready:
        return out
    eligible = (out["flag_steady_candidate"] & out["flag_running"] & ~out["flag_short_segment"]
                & ~out["flag_transition"] & out["flag_window_valid"])
    boundaries = (~eligible) | out["flag_large_time_gap"] | out["run_segment_id"].ne(out["run_segment_id"].shift())
    bout = boundaries.cumsum()
    for _, idx in out.loc[eligible].groupby(bout[eligible]).groups.items():
        if _covered_duration_min(out.loc[idx, TIME_COL]) >= MIN_STEADY_DURATION_MIN:
            out.loc[idx, "flag_steady"] = True
    return out


# =====================================
# 12. 统计
# =====================================
def summarize_segments(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seg, g in df.dropna(subset=["run_segment_id"]).groupby("run_segment_id"):
        steady_times = g.loc[g["flag_steady"], TIME_COL]
        rows.append({"segment_id": int(seg), "start_time": g[TIME_COL].iloc[0], "end_time": g[TIME_COL].iloc[-1],
                     "duration_min": _covered_duration_min(g[TIME_COL]), "n_samples": len(g),
                     "startup_samples": int(g["flag_startup_transient"].sum()),
                     "transition_samples": int(g["flag_transition"].sum()),
                     "steady_samples": int(g["flag_steady"].sum()),
                     "steady_ratio": float(g["flag_steady"].mean()),
                     "steady_start_time": steady_times.min() if not steady_times.empty else pd.NaT,
                     "steady_end_time": steady_times.max() if not steady_times.empty else pd.NaT,
                     "flag_short_segment": bool(g["flag_short_segment"].all())})
    return pd.DataFrame(rows)


def analyze_metric_distribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []; quantiles = [.10, .25, .50, .75, .90, .95, .99]
    base = df["flag_running"] & ~df["flag_transition"] & df["flag_window_valid"] & ~df["flag_short_segment"]
    for var in STEADY_VARS:
        for metric in ("rolling_std", "rolling_slope", "rolling_range"):
            s = df.loc[base, f"{var}__{metric}"].dropna()
            metric_name = metric
            if metric == "rolling_slope":
                s = s.abs()
                metric_name = "abs_rolling_slope"
            q = s.quantile(quantiles)
            row = {"variable": var, "metric": metric_name, "n": len(s)}
            row.update({f"P{int(p*100)}": q.get(p, np.nan) for p in quantiles}); rows.append(row)
    return pd.DataFrame(rows)


def _longest_true_duration(df: pd.DataFrame, col: str) -> float:
    mask = df[col].astype(bool)
    if not mask.any(): return 0.0
    groups = ((~mask) | df["flag_large_time_gap"] | df["run_segment_id"].ne(df["run_segment_id"].shift())).cumsum()
    return max((_covered_duration_min(df.loc[idx, TIME_COL]) for _, idx in df.loc[mask].groupby(groups[mask]).groups.items()), default=0.0)


# =====================================
# 13. 可视化
# =====================================
def plot_running_candidates(df: pd.DataFrame, path: Path) -> None:
    cols = list(RUNNING_RULES); fig, axes = plt.subplots(len(cols), 2, figsize=(13, 3.5 * len(cols)), squeeze=False)
    for i, col in enumerate(cols):
        s = pd.to_numeric(df[col], errors="coerce")
        axes[i, 0].plot(df[TIME_COL], s, lw=.6); axes[i, 0].set_title(f"{col} 时间序列")
        axes[i, 1].hist(s.dropna(), bins=min(50, max(1, s.nunique())), color="#70AD47"); axes[i, 1].set_title("分布")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def _shade_boolean(ax: plt.Axes, times: pd.Series, mask: pd.Series, color: str, label: str) -> None:
    arr = mask.astype(bool).to_numpy(); starts = np.flatnonzero(arr & ~np.r_[False, arr[:-1]])
    ends = np.flatnonzero(arr & ~np.r_[arr[1:], False])
    for j, (a, b) in enumerate(zip(starts, ends)):
        ax.axvspan(times.iloc[a], times.iloc[b], color=color, alpha=.18, label=label if j == 0 else None)


def plot_segment_diagnostics(df: pd.DataFrame, summary: pd.DataFrame, plot_dir: Path) -> None:
    if summary.empty: return
    selected = summary.nlargest(PLOT_TOP_N_SEGMENTS, "duration_min")
    for seg in selected["segment_id"]:
        g = df.loc[df["run_segment_id"].eq(seg)].reset_index(drop=True)
        vars_present = [v for v in PLOT_VARS if v in g.columns]
        fig, axes = plt.subplots(len(vars_present), 1, figsize=(15, 2.5 * len(vars_present)), sharex=True, squeeze=False)
        for ax, var in zip(axes[:, 0], vars_present):
            ax.plot(g[TIME_COL], pd.to_numeric(g[var], errors="coerce"), lw=.7, color="#1f4e79", label=var)
            _shade_boolean(ax, g[TIME_COL], g["flag_startup_transient"], "orange", "启动过渡")
            _shade_boolean(ax, g[TIME_COL], g["flag_shutdown_transient"], "purple", "停机前过渡")
            _shade_boolean(ax, g[TIME_COL], g["flag_steady"], "green", "最终稳态")
            ax.axvline(g[TIME_COL].iloc[0], color="black", ls="--", lw=.8, label="运行段开始")
            ax.axvline(g[TIME_COL].iloc[-1], color="black", ls=":", lw=.8, label="运行段结束")
            ax.legend(loc="upper right", fontsize=7)
        axes[0, 0].set_title(f"运行段 {seg}：{g[TIME_COL].iloc[0]} ~ {g[TIME_COL].iloc[-1]}")
        fig.tight_layout(); fig.savefig(plot_dir / f"segment_{seg}_process.png", dpi=160); plt.close(fig)

        fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
        for var in vars_present:
            axes[0].plot(g[TIME_COL], g[f"{var}__rolling_std"], lw=.65, label=var)
            axes[1].plot(g[TIME_COL], g[f"{var}__rolling_slope"].abs(), lw=.65, label=var)
            axes[2].plot(g[TIME_COL], g[f"{var}__rolling_range"], lw=.65, label=var)
        for ax, title in zip(axes, ["rolling_std", "abs(rolling_slope)", "rolling_range"]):
            ax.set_title(title); ax.legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(plot_dir / f"segment_{seg}_metrics.png", dpi=160); plt.close(fig)

        # 长运行段的全景图会压缩过渡区，另存启停局部图用于核对缓冲时长。
        start_view = g[g[TIME_COL] <= g[TIME_COL].iloc[0] + pd.Timedelta(minutes=max(120, 2 * STARTUP_BUFFER_MIN))]
        end_view = g[g[TIME_COL] >= g[TIME_COL].iloc[-1] - pd.Timedelta(minutes=max(60, 2 * SHUTDOWN_BUFFER_MIN))]
        fig, axes = plt.subplots(len(vars_present), 2, figsize=(16, 2.4 * len(vars_present)), squeeze=False)
        for row, var in enumerate(vars_present):
            for col, (view, title) in enumerate(((start_view, "启动局部"), (end_view, "停机前局部"))):
                ax = axes[row, col]
                ax.plot(view[TIME_COL], pd.to_numeric(view[var], errors="coerce"), lw=.9, color="#1f4e79")
                _shade_boolean(ax, view[TIME_COL].reset_index(drop=True), view["flag_startup_transient"].reset_index(drop=True), "orange", "启动过渡")
                _shade_boolean(ax, view[TIME_COL].reset_index(drop=True), view["flag_shutdown_transient"].reset_index(drop=True), "purple", "停机前过渡")
                ax.set_title(f"{title}｜{var}", fontsize=9)
        fig.tight_layout(); fig.savefig(plot_dir / f"segment_{seg}_transition_zoom.png", dpi=160); plt.close(fig)


def print_console_summary(df: pd.DataFrame, segments: pd.DataFrame, time_stats: dict[str, Any], ready: bool) -> None:
    n = len(df); running = int(df["flag_running"].sum()); steady = int(df["flag_steady"].sum())
    short = int(segments.get("flag_short_segment", pd.Series(dtype=bool)).sum())
    print("\n========== 数据与稳态识别统计 ==========")
    print(f"数据总量：{n}\n时间范围：{time_stats['start']} ~ {time_stats['end']}")
    print(f"主要采样周期：{time_stats['main_interval_min']:.3g} min")
    print(f"小时间缺口数量：{int((df['flag_time_gap'] & ~df['flag_large_time_gap']).sum())}")
    print(f"大时间缺口数量：{int(df['flag_large_time_gap'].sum())}")
    print(f"运行状态数据：{running}（{running/max(n,1):.2%}）")
    print(f"停机数据：{n-running}（{(n-running)/max(n,1):.2%}）")
    print(f"连续运行区间：{len(segments)} 个\n短运行区间：{short} 个")
    print(f"启动/停机过渡数据：{int(df['flag_transition'].sum())}")
    print(f"窗口完整率不合格：{int((df['flag_running'] & ~df['flag_window_valid']).sum())}")
    print(f"候选稳态：{int(df['flag_steady_candidate'].sum())}")
    print(f"最终稳态：{steady}（{steady/max(n,1):.2%}）")
    print(f"最长连续稳态：{_longest_true_duration(df, 'flag_steady'):.1f} min")
    if not ready: print("注意：稳态阈值尚未配置，flag_steady 保持 False；请先人工审阅指标分布和诊断图。")
    print("======================================")


# =====================================
# 14. 主程序
# =====================================
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True); PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        df, original_cols = load_data(INPUT_FILE)
        df, gap_dist, time_stats = analyze_time_gaps(df)
        running_dist = describe_running_candidates(df)
        df = detect_running_state(df)
        df = debounce_running_state(df)
        df = assign_run_segments(df)
        df = mark_transition_periods(df)
        df = calculate_window_valid_ratio(df)
        df = calculate_steady_metrics(df)
        df, ready = detect_steady_state(df)
        df = confirm_continuous_steady(df, ready)
        segments = summarize_segments(df)
        metric_dist = analyze_metric_distribution(df)

        gap_dist.to_csv(OUTPUT_DIR / "time_gap_distribution.csv", index=False, encoding=CSV_ENCODING)
        running_dist.to_csv(OUTPUT_DIR / "running_variable_distribution.csv", index=False, encoding=CSV_ENCODING)
        metric_dist.to_csv(OUTPUT_DIR / "steady_metric_distribution.csv", index=False, encoding=CSV_ENCODING)
        segments.to_csv(OUTPUT_DIR / "run_segment_summary.csv", index=False, encoding=CSV_ENCODING)
        df.to_csv(OUTPUT_DIR / "industrial_data_with_steady_flags.csv", index=False, encoding=CSV_ENCODING)
        # 最终文件只保留真实原始测量列；不写 rolling 值，也不插值。
        df.loc[df["flag_steady"], original_cols].to_csv(
            OUTPUT_DIR / "industrial_data_steady.csv", index=False, encoding=CSV_ENCODING)
        plot_time_gap_distribution(df, PLOT_DIR / "time_gap_distribution.png")
        plot_running_candidates(df, PLOT_DIR / "running_candidates.png")
        plot_segment_diagnostics(df, segments, PLOT_DIR)
        print_console_summary(df, segments, time_stats, ready)


if __name__ == "__main__":
    main()
