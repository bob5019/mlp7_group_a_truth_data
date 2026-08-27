"""
lag_analysis.py — 变量筛选 + 时间滞后分析
==========================================

本脚本用于分析哪些变量值得作为机器学习输入，以及每个输入变量相对目标
温湿度存在多少分钟的时间滞后。**本阶段不训练任何模型，不做任何缩放，
不做随机划分，不生成训练表。**

真正构造 lag 特征由下一阶段 src/feature_engineering.py 完成。

关键设计原则
------------
1. 时序不可打乱：保持原始 1 min 时间顺序。
2. lag 不跨越时间断点：所有 shift / diff / rolling 都在 segment_id 内部进行。
3. 不使用未来值：任何特征时间 <= 预测时间（负 lag 仅用于反馈诊断）。
4. 关联 != 因果：所有结论用 "关联 / 候选响应时间 / 统计滞后" 措辞。
5. 大样本下不依赖 p-value，重点看相关系数量级、lag 形态与阶跃响应。

运行方式
--------
    python src/lag_analysis.py

输出
----
    results/lag_analysis/*.csv
    figures/lag_analysis/   figures/cross_correlation/
    figures/lag_scatter/    figures/step_response/
    figures/autocorrelation/ figures/redundancy/
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import matplotlib
matplotlib.use("Agg")  # 无显示环境下也可出图
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# 尝试让 Windows 控制台正确输出中文
# ------------------------------------------------------------------
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ============================================================
# 文件配置
# ============================================================
INPUT_FILE = "data/processed/industrial_data_clean.csv"

TIME_COL = "时间"

# 列名前缀：None 表示自动探测；也可以显式指定字符串，例如
# COLUMN_PREFIX = "SDHU阴极搅拌L1-01-"
# 如果字段没有前缀，请设为 ""（空字符串）。
COLUMN_PREFIX = None


# ============================================================
# 预测目标（现场实际字段，请按真实列名修改）
# ============================================================
TARGET_TEMP_COL = "送风温度"
TARGET_HUMIDITY_COL = "送风湿度"


# ============================================================
# 外部扰动变量（进入系统的环境 / 负荷条件）
# ============================================================
DISTURBANCE_COLUMNS = [
    "新风温度",
    "新风湿度",
    "回风温度",
    "回风湿度",
]


# ============================================================
# 中间过程状态变量
# ============================================================
# 注意：现场字段 "送风压力值"（不是 "送风压力"），已按真实列名填写。
PROCESS_COLUMNS = [
    "二级表冷后温度",
    "二级表冷后湿度",
    "再生风温度",
    "再生排风温度",
    "送风压力值",
    "送风风量",
]


# ============================================================
# 控制变量
# ============================================================
# 注意：现场字段 "送风机输出显示"（不是 "送风机输出"），已按真实列名填写。
CONTROL_COLUMNS = [
    "新风阀开度",
    "一次回风阀开度",
    "二次回风阀开度",
    "一级表冷预冷开度",
    "二级前水阀开度",
    "三级后水阀开度",
    "热水再热开度",
    "再生热水开度",
    "再生蒸汽开度",
    "送风机输出显示",
]


# ============================================================
# 设定值列（可选，默认关闭；现场存在 "设定温度/设定湿度/设定再生风温度"
# 等设定值，机理上属于控制系统目标，可按需加入）
# ============================================================
SETPOINT_COLUMNS = [
    # "设定温度",
    # "设定湿度",
    # "设定再生风温度",
    # "设定再生排风温度",
    # "设定新风",
    # "设定新风阀",
    # "设定表冷后温度",
    # "设定风量",
]


# ============================================================
# Lag 扫描
# ============================================================
FULL_LAG_SCAN = True
MAX_LAG_MINUTES = 60

LAGS_MINUTES = [0, 1, 2, 3, 5, 10, 15, 20, 30, 45, 60]

# 候选 lag 区间的相对阈值：某 lag 的 |corr| >= threshold * max|corr| 视为候选
BEST_LAG_RELATIVE_THRESHOLD = 0.90

# 推荐稀疏 lag 的约束
MIN_RECOMMENDED_LAG_GAP = 3
MAX_RECOMMENDED_LAGS_PER_VARIABLE = 5


# ============================================================
# 变量质量筛选
# ============================================================
NEAR_CONSTANT_THRESHOLD = 0.995
REDUNDANCY_THRESHOLD = 0.95

MIN_VALID_SAMPLES = 1000   # 样本不足时不输出可靠结论
MIN_VALID_RATIO = 0.5      # 相对整段数据的最小有效比例


# ============================================================
# 控制阶跃分析
# ============================================================
STEP_THRESHOLDS = {
    "再生蒸汽开度": 10,
    "新风阀开度": 10,
    "热水再热开度": 10,
}
DEFAULT_STEP_THRESHOLD = 10.0   # 未单独配置的控制变量使用该阈值（变化百分点）

STEP_PRE_WINDOW = 10            # 阶跃前基线窗口 (min)
STEP_POST_WINDOW = 60           # 阶跃后响应窗口 (min)
STEP_BASELINE_WINDOW = 5        # 基线取阶跃前最早 5 min 平均值
STEP_MIN_ISOLATION_MINUTES = 10  # 阶跃前后多少分钟内无其它阶跃才算"干净事件"
RESPONSE_SIGMA = 3.0            # 响应判定的信噪比阈值
RESPONSE_PERSIST_MINUTES = 3    # 连续多少分钟超过阈值才判定为响应开始


# ============================================================
# 时间连续性：相邻时间差 > 该值视为进入新 segment
# ============================================================
SEGMENT_GAP_MINUTES = 1


# ============================================================
# 可选分析开关
# ============================================================
ANALYZE_TARGET_AUTOCORRELATION = True
ENABLE_DELTA_ANALYSIS = True
DELTA_LAGS = LAGS_MINUTES        # 变化相关分析的 lag 网格

ENABLE_GROUP_ANALYSIS = False
GROUP_ANALYSIS_COLUMN = None     # 例如 "工况模式"

# Cross-correlation 只对每个目标最重要的前 N 个变量画完整 -60..+60 曲线
CROSS_CORR_TOP_N = 8

# 散点图：每个目标画前 N 个最重要变量的 lag 散点
SCATTER_TOP_N = 10


# ============================================================
# 变量分级阈值（仅作为排序辅助，不自动删除变量）
# ============================================================
LEVEL_A_THRESHOLD = 0.7
LEVEL_B_THRESHOLD = 0.5
LEVEL_C_THRESHOLD = 0.3


# ============================================================
# 输出目录
# ============================================================
OUTPUT_DIR = "results/lag_analysis"
FIGURES_DIR = "figures"
FIGURE_DPI = 150
FIGURE_FORMAT = "png"


# ============================================================
# 工具函数
# ============================================================
def _setup_chinese_font() -> None:
    """配置 matplotlib 中文字体，避免中文乱码。"""
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei", "SimHei", "SimSun", "KaiTi",
        "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for c in candidates:
        if c in available:
            plt.rcParams["font.sans-serif"] = [c]
            break
    plt.rcParams["axes.unicode_minus"] = False


def _detect_prefix(columns: list[str], excluded: set[str]) -> str:
    """自动探测所有非元数据列的最长公共前缀。"""
    non_meta = [c for c in columns if c not in excluded]
    if not non_meta:
        return ""
    return os.path.commonprefix(non_meta)


def _corr_arrays(x, y, method: str, min_samples: int = 1):
    """计算两个数组的 Pearson / Spearman 相关，返回 (r, 有效样本数)。

    使用 numpy.corrcoef + rankdata，避免 p-value 开销；样本很大时
    p-value 意义有限，这里只关心相关系数量级。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < min_samples:
        return np.nan, n
    x = x[mask]
    y = y[mask]
    if len(x) < 2:
        return np.nan, n
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return np.nan, n
    if method == "pearson":
        return float(np.corrcoef(x, y)[0, 1]), n
    # Spearman = Pearson on ranks
    rx = rankdata(x)
    ry = rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1]), n


# ============================================================
# 主分析类
# ============================================================
class IndustrialLagAnalyzer:
    def __init__(self) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.input_path = self._resolve_path(INPUT_FILE)
        self.output_dir = self.base_dir / OUTPUT_DIR
        self.fig_dir = self.base_dir / FIGURES_DIR

        # 子目录
        self.fig_lag_dir = self.fig_dir / "lag_analysis"
        self.fig_cc_dir = self.fig_dir / "cross_correlation"
        self.fig_scatter_dir = self.fig_dir / "lag_scatter"
        self.fig_step_dir = self.fig_dir / "step_response"
        self.fig_ac_dir = self.fig_dir / "autocorrelation"
        self.fig_red_dir = self.fig_dir / "redundancy"

        # 状态容器
        self.df: pd.DataFrame | None = None
        self.time_col: str | None = None
        self.prefix: str = ""
        self.meta_columns: list[str] = []
        self.targets: dict[str, str] = {}          # {标签: 全名}
        self.candidates: list[dict] = []           # {short, full, category}
        self._grouper = None

        # 结果容器
        self.quality_df = pd.DataFrame()
        self.current_corr_df = pd.DataFrame()
        self.lag_corr_df = pd.DataFrame()
        self.lag_summary_df = pd.DataFrame()
        self.cross_corr_df = pd.DataFrame()
        self.delta_lag_df = pd.DataFrame()
        self.step_summary_df = pd.DataFrame()
        self.autocorr_df = pd.DataFrame()
        self.redundant_pairs_df = pd.DataFrame()
        self.recommendations_df = pd.DataFrame()

        self.step_events: dict[str, dict] = {}      # {short: {indices, dirs, mags, threshold}}

        _setup_chinese_font()

    # ------------------------------------------------------------------
    # 基础工具
    # ------------------------------------------------------------------
    def _resolve_path(self, p: str) -> Path:
        path = Path(p)
        if not path.is_absolute():
            path = self.base_dir / path
        return path

    def _log(self, msg: str) -> None:
        print(msg, flush=True)

    def _resolve_column(self, name: str):
        """把配置里的短名解析为数据里的完整列名。

        返回 (full_name, match_type)。match_type 取值：
        exact / prefix / suffix / prefix_startswith(fuzzy) / None(失败)
        """
        cols = list(self.df.columns)
        if name in cols:
            return name, "exact"
        if self.prefix:
            cand = self.prefix + name
            if cand in cols:
                return cand, "prefix"
            # 模糊：前缀 + 名称开头的唯一列（用于 "送风压力" -> "送风压力值"）
            starts = [c for c in cols if c.startswith(cand)]
            if len(starts) == 1:
                return starts[0], "prefix_startswith"
        # 后缀匹配（歧义时取最短，即最具体的列名，例如 "再生风温度" 同时是
        # "设定再生风温度" 与 "再生风温度" 的后缀）
        suffix = [c for c in cols if c.endswith(name)]
        if len(suffix) == 1:
            return suffix[0], "suffix"
        if len(suffix) > 1:
            return min(suffix, key=len), "suffix_ambiguous"
        return None, None

    def _suggest(self, name: str) -> list[str]:
        cols = list(self.df.columns)
        return [c for c in cols if name in c]

    # ------------------------------------------------------------------
    # 数据加载
    # ------------------------------------------------------------------
    def load_data(self) -> pd.DataFrame:
        path = self.input_path
        if not path.exists():
            raise FileNotFoundError(f"输入文件不存在: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = None
            for enc in ("utf-8-sig", "gbk", "utf-8"):
                try:
                    df = pd.read_csv(path, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise ValueError(f"无法以已知编码读取 CSV: {path}")
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(path)
        else:
            raise ValueError(f"不支持的输入格式: {suffix}，仅支持 .csv/.xlsx/.xls")

        self._log(f"[load] 已读取 {path.name}，形状 {df.shape}")
        return df

    def inspect_columns(self) -> None:
        self._log("\n[inspect] 全部列名：")
        for i, c in enumerate(self.df.columns):
            self._log(f"  {i:3d}  {c}")

    def prepare_time_axis(self) -> None:
        """解析时间、按时间排序、重置索引、检查连续性。"""
        # 解析时间列
        tc, mtype = self._resolve_column(TIME_COL)
        if tc is None:
            raise ValueError(
                f"时间列 '{TIME_COL}' 不存在。全部列名如下：\n"
                + "\n".join(f"  - {c}" for c in self.df.columns)
            )
        self.time_col = tc
        if mtype not in ("exact", "prefix"):
            self._log(f"[time] 时间列解析为 '{tc}'（match={mtype}）")

        self.df[tc] = pd.to_datetime(self.df[tc], errors="coerce")
        n_nat = int(self.df[tc].isna().sum())
        if n_nat:
            self._log(f"[time] 警告：{n_nat} 行时间无法解析，将被丢弃。")
            self.df = self.df[self.df[tc].notna()]

        # 排序（不改变数据顺序以外的内容，不 shuffle）
        self.df = self.df.sort_values(tc).reset_index(drop=True)

        # 连续性检查
        dt = self.df[tc].diff()
        self._log(f"[time] 时间范围: {self.df[tc].min()} ~ {self.df[tc].max()}")
        self._log(f"[time] 记录数: {len(self.df)}")
        self._log(f"[time] 相邻时间差中位数: {dt.median()}")
        self._log(f"[time] 时间断点(> {SEGMENT_GAP_MINUTES}min): "
                  f"{int((dt > pd.Timedelta(minutes=SEGMENT_GAP_MINUTES)).sum())}")

    def identify_continuous_segments(self) -> None:
        """识别连续时间段，任何 shift/rolling/diff 都必须在 segment 内进行。"""
        tc = self.time_col
        dt = self.df[tc].diff()
        new_seg = (dt > pd.Timedelta(minutes=SEGMENT_GAP_MINUTES)).fillna(False)
        self.df["segment_id"] = new_seg.cumsum()
        n_seg = int(self.df["segment_id"].nunique())
        self._log(f"[segment] 识别到 {n_seg} 个连续时间段。")

    # ------------------------------------------------------------------
    # 目标与候选变量解析
    # ------------------------------------------------------------------
    def resolve_targets(self) -> None:
        self.meta_columns = [c for c in self.df.columns
                             if c.startswith("flag_") or c == "bad_data"]
        # 自动探测前缀（排除时间列和元数据列）
        excluded = set(self.meta_columns) | {self.time_col, "segment_id"}
        if COLUMN_PREFIX is None:
            self.prefix = _detect_prefix(list(self.df.columns), excluded)
            self._log(f"[prefix] 自动探测列名前缀: {self.prefix!r}")
        else:
            self.prefix = COLUMN_PREFIX

        for label, name in (("温度", TARGET_TEMP_COL), ("湿度", TARGET_HUMIDITY_COL)):
            full, mtype = self._resolve_column(name)
            if full is None:
                raise ValueError(
                    f"目标字段 '{name}' 不存在。全部列名如下：\n"
                    + "\n".join(f"  - {c}" for c in self.df.columns)
                )
            if mtype not in ("exact", "prefix"):
                self._log(f"[target] 目标 '{name}' 解析为 '{full}'（match={mtype}）")
            self.targets[label] = full

        self._log(f"[target] 目标解析: "
                  f"温度 -> {self.targets.get('温度')}, "
                  f"湿度 -> {self.targets.get('湿度')}")

    def resolve_candidates(self) -> None:
        categories = {
            "disturbance": DISTURBANCE_COLUMNS,
            "process": PROCESS_COLUMNS,
            "control": CONTROL_COLUMNS,
            "setpoint": SETPOINT_COLUMNS,
        }
        missing = []
        for cat, names in categories.items():
            for name in names:
                full, mtype = self._resolve_column(name)
                if full is None:
                    missing.append((cat, name))
                    self._log(f"[candidate] 缺失变量 [{cat}] {name}，已跳过。"
                              f" 近义词: {self._suggest(name)}")
                    continue
                if mtype not in ("exact", "prefix"):
                    self._log(f"[candidate] [{cat}] '{name}' 模糊解析为 '{full}' "
                              f"（match={mtype}），请人工核对。")
                self.candidates.append({
                    "short": name, "full": full, "category": cat,
                })

        self._log(f"[candidate] 候选输入变量: {len(self.candidates)}")

        # 转为数值并记录哪些无法转数值
        numeric_ok = []
        for c in self.candidates:
            full = c["full"]
            conv = pd.to_numeric(self.df[full], errors="coerce")
            if conv.notna().sum() < MIN_VALID_SAMPLES:
                self._log(f"[candidate] 变量 '{c['short']}' 数值有效样本不足，"
                          f"相关分析将被标记为 insufficient_samples。")
            self.df[full] = conv
            numeric_ok.append(c)
        self.candidates = numeric_ok

        # 建立 groupby（segment 内 shift 用）
        self._grouper = self.df.groupby(self.df["segment_id"], sort=False)

    # ------------------------------------------------------------------
    # 变量质量
    # ------------------------------------------------------------------
    def analyze_candidate_quality(self) -> None:
        rows = []
        for c in self.candidates:
            s = self.df[c["full"]]
            nonnull = s.dropna()
            n = len(nonnull)
            uniq = nonnull.nunique()
            if n == 0:
                dominant_value = np.nan
                dominant_ratio = np.nan
            else:
                vc = nonnull.value_counts(dropna=False)
                dominant_value = vc.index[0]
                dominant_ratio = vc.iloc[0] / n

            is_constant = uniq <= 1
            is_near_constant = (not is_constant) and (dominant_ratio >= NEAR_CONSTANT_THRESHOLD)

            if is_constant:
                action = "D-常量,建议排除"
            elif is_near_constant:
                action = "D-近常量,建议结合机理判断"
            else:
                action = "保留-继续分析"

            rows.append({
                "variable": c["short"],
                "full_column": c["full"],
                "category": c["category"],
                "count": int(n),
                "missing_count": int(s.isna().sum()),
                "missing_ratio": float(s.isna().mean()) if len(s) else np.nan,
                "unique_count": int(uniq),
                "min": float(nonnull.min()) if n else np.nan,
                "max": float(nonnull.max()) if n else np.nan,
                "mean": float(nonnull.mean()) if n else np.nan,
                "std": float(nonnull.std()) if n else np.nan,
                "median": float(nonnull.median()) if n else np.nan,
                "Q1": float(nonnull.quantile(0.25)) if n else np.nan,
                "Q3": float(nonnull.quantile(0.75)) if n else np.nan,
                "dominant_value": dominant_value,
                "dominant_ratio": dominant_ratio,
                "constant": is_constant,
                "near_constant": is_near_constant,
                "recommended_action": action,
            })
        self.quality_df = pd.DataFrame(rows)
        self._log(f"[quality] 质量检查完成：{int(self.quality_df['constant'].sum())} 个常量，"
                  f"{int(self.quality_df['near_constant'].sum())} 个近常量。")

    # ------------------------------------------------------------------
    # 当前时刻相关
    # ------------------------------------------------------------------
    def analyze_current_correlation(self) -> None:
        rows = []
        for c in self.candidates:
            x = self.df[c["full"]].to_numpy(dtype=float)
            for label, full in self.targets.items():
                y = self.df[full].to_numpy(dtype=float)
                rp, n = _corr_arrays(x, y, "pearson", min_samples=1)
                rs, _ = _corr_arrays(x, y, "spearman", min_samples=1)
                rows.append({
                    "variable": c["short"], "category": c["category"],
                    "target": label, "pearson": rp, "spearman": rs,
                    "samples": n,
                })
        self.current_corr_df = pd.DataFrame(rows)
        self._log(f"[current] 当前时刻相关分析完成：{len(rows)} 条。")

    # ------------------------------------------------------------------
    # lag 扫描（核心）
    # ------------------------------------------------------------------
    def _build_lag_grid(self) -> list[int]:
        if FULL_LAG_SCAN:
            return list(range(0, MAX_LAG_MINUTES + 1))
        lags = sorted(set(LAGS_MINUTES))
        if 0 not in lags:
            lags = [0] + lags
        return lags

    def _shift_col(self, col: str, k: int) -> np.ndarray:
        """在 segment 内部对列做 k 步 shift（k>0 表示取历史，k<0 表示取未来，仅诊断用）。"""
        if k == 0:
            return self.df[col].to_numpy(dtype=float)
        return self._grouper[col].shift(k).to_numpy(dtype=float)

    def analyze_lag_correlation(self) -> None:
        lags = self._build_lag_grid()
        self.lag_grid = lags
        min_samples = MIN_VALID_SAMPLES
        rows = []
        t0 = time.perf_counter()
        total = len(self.candidates) * len(self.targets) * len(lags)
        done = 0
        for c in self.candidates:
            for label, full in self.targets.items():
                y = self.df[full].to_numpy(dtype=float)
                for lag in lags:
                    x = self._shift_col(c["full"], lag)
                    rp, n = _corr_arrays(x, y, "pearson", min_samples=min_samples)
                    rs, _ = _corr_arrays(x, y, "spearman", min_samples=min_samples)
                    rows.append({
                        "variable": c["short"], "category": c["category"],
                        "target": label, "lag_minutes": lag,
                        "pearson": rp, "spearman": rs, "sample_count": n,
                    })
                    done += 1
        self.lag_corr_df = pd.DataFrame(rows)
        self._log(f"[lag] lag 扫描完成：{len(rows)} 条，耗时 {time.perf_counter()-t0:.1f}s。")

    # ------------------------------------------------------------------
    # lag 汇总
    # ------------------------------------------------------------------
    def summarize_lags(self) -> None:
        if self.lag_corr_df.empty:
            return
        rows = []
        for (var, cat, target), g in self.lag_corr_df.groupby(["variable", "category", "target"]):
            g = g.sort_values("lag_minutes")
            lags = g["lag_minutes"].to_numpy()
            p = g["pearson"].to_numpy()
            s = g["spearman"].to_numpy()
            comp = np.nanmax(np.abs(np.vstack([p, s])), axis=0)  # 每个 lag 的合成强度

            def _argbest(vals):
                if np.all(np.isnan(vals)):
                    return np.nan, np.nan
                i = int(np.nanargmax(np.abs(vals)))
                return lags[i], vals[i]

            bp_lag, bp_val = _argbest(p)
            bs_lag, bs_val = _argbest(s)

            max_comp = np.nanmax(comp) if np.any(~np.isnan(comp)) else np.nan
            if np.isfinite(max_comp) and max_comp > 0:
                cand_mask = comp >= BEST_LAG_RELATIVE_THRESHOLD * max_comp
                cand_lags = sorted(int(l) for l in lags[cand_mask & ~np.isnan(comp)])
            else:
                cand_lags = []

            cand_range = (f"{min(cand_lags)}-{max(cand_lags)}"
                          if len(cand_lags) > 1 else (str(cand_lags[0]) if cand_lags else ""))

            # 最佳 lag（以合成强度为准）
            best_comp_lag = int(lags[int(np.nanargmax(comp))]) if np.any(~np.isnan(comp)) else np.nan

            # 稀疏推荐
            rec = self._recommend_sparse_lags(cand_lags, dict(zip(lags, comp)))
            rec_str = ",".join(str(x) for x in rec)

            # 样本不足判定
            n_min = int(g["sample_count"].min())
            status = "ok" if n_min >= MIN_VALID_SAMPLES else "insufficient_samples"

            rows.append({
                "variable": var, "category": cat, "target": target,
                "pearson_lag0": float(p[0]) if len(p) else np.nan,
                "spearman_lag0": float(s[0]) if len(s) else np.nan,
                "best_pearson_lag": bp_lag, "best_pearson_value": bp_val,
                "best_spearman_lag": bs_lag, "best_spearman_value": bs_val,
                "best_lag": best_comp_lag, "best_comp_value": float(np.nanmax(comp)) if np.any(~np.isnan(comp)) else np.nan,
                "candidate_lags": ",".join(str(x) for x in cand_lags),
                "candidate_lag_range": cand_range,
                "recommended_lags": rec_str,
                "max_sample_count": int(g["sample_count"].max()),
                "status": status,
            })
        self.lag_summary_df = pd.DataFrame(rows)
        self._log(f"[summary] lag 汇总完成：{len(rows)} 条（变量×目标）。")

    def _recommend_sparse_lags(self, cand_lags: list[int], comp: dict) -> list[int]:
        """在候选 lag 区间内挑选少量代表性 lag，避免过密共线。"""
        if not cand_lags:
            return []
        order = sorted(cand_lags, key=lambda l: -comp.get(l, 0))
        selected: list[int] = []
        for l in order:
            if len(selected) >= MAX_RECOMMENDED_LAGS_PER_VARIABLE:
                break
            if all(abs(l - s) >= MIN_RECOMMENDED_LAG_GAP for s in selected):
                selected.append(l)
        # 若 lag=0 有意义（当前状态），尽量保留
        if 0 in comp and comp[0] >= 0.5 * max(comp.values(), default=0) and 0 not in selected:
            if len(selected) < MAX_RECOMMENDED_LAGS_PER_VARIABLE and \
                    all(abs(0 - s) >= MIN_RECOMMENDED_LAG_GAP for s in selected):
                selected.append(0)
        return sorted(selected)

    # ------------------------------------------------------------------
    # Cross-correlation（含负 lag 反馈诊断）
    # ------------------------------------------------------------------
    def analyze_cross_correlation(self) -> None:
        """对每个目标最重要的前 N 个变量计算 -60..+60 min 的 cross-correlation。

        lag>0：输入领先目标（X(t-lag) vs Y(t)），用于特征构造；
        lag<0：目标领先输入（X(t+|lag|) vs Y(t)），仅用于识别控制器反馈，
                绝不作为特征使用。
        """
        if self.lag_summary_df.empty:
            return
        rows = []
        top_by_target = {}
        for label in self.targets:
            sub = self.lag_summary_df[self.lag_summary_df["target"] == label]
            sub = sub[sub["status"] == "ok"]
            top = sub.reindex(sub["best_comp_value"].abs().sort_values(ascending=False).index)
            top_by_target[label] = top.head(CROSS_CORR_TOP_N)["variable"].tolist()

        for label, full in self.targets.items():
            y = self.df[full].to_numpy(dtype=float)
            for var in top_by_target[label]:
                c = next((x for x in self.candidates if x["short"] == var), None)
                if c is None:
                    continue
                # 正 lag（输入领先）直接从 lag_corr_df 复用
                pos = self.lag_corr_df[
                    (self.lag_corr_df["variable"] == var) &
                    (self.lag_corr_df["target"] == label)
                ]
                for _, r in pos.iterrows():
                    rows.append({
                        "variable": var, "category": c["category"],
                        "target": label, "lag_minutes": int(r["lag_minutes"]),
                        "lead": "input_leads", "pearson": r["pearson"],
                        "spearman": r["spearman"], "sample_count": r["sample_count"],
                    })
                # 负 lag（目标领先，仅反馈诊断）
                for lag in range(1, MAX_LAG_MINUTES + 1):
                    x = self._shift_col(c["full"], -lag)
                    rp, n = _corr_arrays(x, y, "pearson", min_samples=MIN_VALID_SAMPLES)
                    rs, _ = _corr_arrays(x, y, "spearman", min_samples=MIN_VALID_SAMPLES)
                    rows.append({
                        "variable": var, "category": c["category"],
                        "target": label, "lag_minutes": -lag,
                        "lead": "target_leads", "pearson": rp,
                        "spearman": rs, "sample_count": n,
                    })
        self.cross_corr_df = pd.DataFrame(rows)
        self._log(f"[cross-corr] cross-correlation 完成：{len(rows)} 条"
                  f"（含负 lag 反馈诊断，仅用于解释，不作特征）。")

    # ------------------------------------------------------------------
    # 变化相关（ΔX vs ΔY）
    # ------------------------------------------------------------------
    def analyze_change_correlation(self) -> None:
        if not ENABLE_DELTA_ANALYSIS:
            return
        lags = sorted(set(DELTA_LAGS))
        rows = []
        for c in self.candidates:
            for label, full in self.targets.items():
                # dy(t) = Y(t) - Y(t-1)，segment 内
                dy = self._shift_col(full, 0) - self._shift_col(full, 1)
                for lag in lags:
                    dx = self._shift_col(c["full"], lag) - self._shift_col(c["full"], lag + 1)
                    rp, n = _corr_arrays(dx, dy, "pearson", min_samples=MIN_VALID_SAMPLES)
                    rs, _ = _corr_arrays(dx, dy, "spearman", min_samples=MIN_VALID_SAMPLES)
                    rows.append({
                        "variable": c["short"], "category": c["category"],
                        "target": label, "lag_minutes": lag,
                        "pearson": rp, "spearman": rs, "sample_count": n,
                    })
        self.delta_lag_df = pd.DataFrame(rows)
        self._log(f"[delta] 变化相关分析完成：{len(rows)} 条。")

    # ------------------------------------------------------------------
    # 控制阶跃检测 + 阶跃响应
    # ------------------------------------------------------------------
    def detect_control_steps(self) -> None:
        controls = [c for c in self.candidates if c["category"] == "control"]
        for c in controls:
            short = c["short"]
            thr = STEP_THRESHOLDS.get(short, DEFAULT_STEP_THRESHOLD)
            d = self._grouper[c["full"]].diff()
            mask = d.abs() >= thr
            idx = list(self.df.index[mask])
            dirs = list(np.sign(d[mask].to_numpy()).astype(int))
            mags = list(d[mask].to_numpy())
            self.step_events[short] = {
                "threshold": thr, "indices": idx, "dirs": dirs, "mags": mags,
            }
            self._log(f"[step] 控制变量 '{short}' 检测到 {len(idx)} 个阶跃事件"
                      f"（阈值 {thr}）。")

    def analyze_step_response(self) -> None:
        if not self.step_events:
            self._log("[step] 无控制变量，跳过阶跃响应分析。")
            return

        seg = self.df["segment_id"].to_numpy()
        PRE = STEP_PRE_WINDOW
        POST = STEP_POST_WINDOW
        BASE = STEP_BASELINE_WINDOW
        offsets = np.arange(-PRE, POST + 1)
        rows = []

        for short, ev in self.step_events.items():
            c = next((x for x in self.candidates if x["short"] == short), None)
            if c is None:
                continue
            idx = ev["indices"]
            dirs = ev["dirs"]
            mags = ev["mags"]
            pos_set = set(idx)
            n = len(self.df)

            # 过滤：不跨越断点；基线窗口与早期响应窗口内无其它阶跃。
            # 对频繁阶跃变量，若要求整个 ±60min 窗口完全无重叠会丢失所有事件。
            ISO = STEP_MIN_ISOLATION_MINUTES
            kept = []  # (t0, direction, magnitude)
            for t0, d0, mag0 in zip(idx, dirs, mags):
                if t0 - PRE < 0 or t0 + POST >= n:
                    continue
                if seg[t0 - PRE] != seg[t0] or seg[t0 + POST] != seg[t0]:
                    continue
                if any(p in pos_set for p in range(t0 - PRE, t0)):
                    continue
                if any(p in pos_set for p in range(t0 + 1, t0 + 1 + ISO)):
                    continue
                kept.append((t0, d0, mag0))
            self._log(f"[step] '{short}': 干净可用阶跃 {len(kept)} / 检测 {len(idx)}。")
            if not kept:
                continue

            for label, full in self.targets.items():
                y = self.df[full].to_numpy(dtype=float)
                resp = {"up": [], "down": []}
                resp_mags = {"up": [], "down": []}
                for t0, d0, mag0 in kept:
                    base = np.nanmean(y[t0 - PRE: t0 - PRE + BASE])
                    delta = y[t0 - PRE: t0 + POST + 1] - base
                    key = "up" if d0 > 0 else "down"
                    resp[key].append(delta)
                    resp_mags[key].append(abs(mag0))

                for direction, arrs in resp.items():
                    if not arrs:
                        continue
                    M = np.vstack(arrs)  # (events, offsets)
                    mean_resp = np.nanmean(M, axis=0)
                    # 噪声水平 = 阶跃前偏移的 std
                    pre = mean_resp[:PRE]
                    noise = np.nanstd(pre) if np.any(~np.isnan(pre)) else np.nan
                    post = mean_resp[PRE:]  # 对应 offset 0..POST
                    peak_idx = int(np.nanargmax(np.abs(post))) if np.any(~np.isnan(post)) else 0
                    peak = float(post[peak_idx]) if len(post) else np.nan
                    peak_time = int(offsets[PRE + peak_idx]) if len(post) else np.nan
                    delay = self._estimate_delay(mean_resp, PRE, POST, noise, peak)
                    rows.append({
                        "variable": short, "category": c["category"],
                        "target": label, "direction": direction,
                        "n_steps": int(M.shape[0]),
                        "detected_steps": int(len(idx)),
                        "mean_step_magnitude": float(np.nanmean(resp_mags[direction])),
                        "baseline_std": float(noise) if np.isfinite(noise) else np.nan,
                        "peak_response": peak,
                        "peak_time_min": peak_time,
                        "estimated_response_delay_min": delay,
                        "status": "ok" if np.isfinite(noise) else "insufficient",
                        "note": "统计意义上的候选动态响应时间，不等于真实物理传输延迟",
                    })
        self.step_summary_df = pd.DataFrame(rows)
        self._log(f"[step] 阶跃响应分析完成：{len(rows)} 条（控制变量×目标×方向）。")

    def _estimate_delay(self, mean_resp, PRE, POST, noise, peak) -> object:
        """估计响应开始时间：post 窗口内第一个持续超过阈值的 offset。"""
        if not np.isfinite(noise) or not np.isfinite(peak):
            return np.nan
        thr = max(RESPONSE_SIGMA * noise, 0.2 * abs(peak))
        post = mean_resp[PRE:]  # offset 0..POST
        sign = 1 if peak >= 0 else -1
        run = 0
        for k in range(len(post)):
            v = post[k]
            if np.isfinite(v) and sign * v >= thr:
                run += 1
                if run >= RESPONSE_PERSIST_MINUTES:
                    return k - (RESPONSE_PERSIST_MINUTES - 1)
            else:
                run = 0
        return np.nan

    # ------------------------------------------------------------------
    # 目标自相关
    # ------------------------------------------------------------------
    def analyze_target_autocorrelation(self) -> None:
        if not ANALYZE_TARGET_AUTOCORRELATION:
            return
        lags = self._build_lag_grid()
        rows = []
        for label, full in self.targets.items():
            y = self.df[full].to_numpy(dtype=float)
            for lag in lags:
                x = self._shift_col(full, lag)
                rp, n = _corr_arrays(x, y, "pearson", min_samples=MIN_VALID_SAMPLES)
                rs, _ = _corr_arrays(x, y, "spearman", min_samples=MIN_VALID_SAMPLES)
                rows.append({
                    "target": label, "lag_minutes": lag,
                    "pearson": rp, "spearman": rs, "sample_count": n,
                })
        self.autocorr_df = pd.DataFrame(rows)
        self._log(f"[autocorr] 目标自相关完成：{len(rows)} 条。")

    # ------------------------------------------------------------------
    # 冗余分析
    # ------------------------------------------------------------------
    def analyze_feature_redundancy(self) -> None:
        cols = [c["short"] for c in self.candidates]
        fulls = [c["full"] for c in self.candidates]
        m = len(cols)
        if m < 2:
            return
        P = np.full((m, m), np.nan)
        S = np.full((m, m), np.nan)
        for i in range(m):
            xi = self.df[fulls[i]].to_numpy(dtype=float)
            for j in range(i + 1, m):
                xj = self.df[fulls[j]].to_numpy(dtype=float)
                rp, _ = _corr_arrays(xi, xj, "pearson", min_samples=1)
                rs, _ = _corr_arrays(xi, xj, "spearman", min_samples=1)
                P[i, j] = P[j, i] = rp
                S[i, j] = S[j, i] = rs

        rows = []
        for i in range(m):
            for j in range(i + 1, m):
                if np.isfinite(S[i, j]) and abs(S[i, j]) >= REDUNDANCY_THRESHOLD:
                    rows.append({
                        "variable_1": cols[i], "variable_2": cols[j],
                        "category_1": self.candidates[i]["category"],
                        "category_2": self.candidates[j]["category"],
                        "pearson": P[i, j], "spearman": S[i, j],
                    })
        self.redundant_pairs_df = pd.DataFrame(rows)
        self._redundancy_matrices = {"names": cols, "pearson": P, "spearman": S}
        self._log(f"[redundancy] 高度冗余变量对：{len(rows)} 对"
                  f"（|Spearman| >= {REDUNDANCY_THRESHOLD}）。")

    # ------------------------------------------------------------------
    # 综合推荐
    # ------------------------------------------------------------------
    def build_feature_recommendations(self) -> None:
        # 质量字典
        q = {r["variable"]: r for _, r in self.quality_df.iterrows()}
        # 冗余伙伴（用于 warning）
        red_partners: dict[str, list[str]] = {}
        for _, r in self.redundant_pairs_df.iterrows():
            red_partners.setdefault(r["variable_1"], []).append(r["variable_2"])
            red_partners.setdefault(r["variable_2"], []).append(r["variable_1"])

        # 阶跃响应证据
        step_evidence: dict[str, dict] = {}
        for _, r in self.step_summary_df.iterrows():
            key = (r["variable"], r["target"])
            entry = step_evidence.setdefault(key, {})
            entry[r["direction"]] = r

        rows = []
        for _, srow in self.lag_summary_df.iterrows():
            var = srow["variable"]
            cat = srow["category"]
            target = srow["target"]
            qrow = q.get(var, {})
            max_abs = abs(srow["best_comp_value"]) if np.isfinite(srow["best_comp_value"]) else 0.0
            constant = bool(qrow.get("constant", False))
            near_const = bool(qrow.get("near_constant", False))
            partners = red_partners.get(var, [])

            # 阶跃响应证据
            stev = step_evidence.get((var, target), {})
            has_step = any(
                np.isfinite(v["peak_response"]) and
                np.isfinite(v["baseline_std"]) and
                abs(v["peak_response"]) > 2 * v["baseline_std"]
                for v in stev.values()
            ) if stev else False

            # 分级
            level, score = self._classify(
                constant=constant, near_const=near_const,
                max_abs=max_abs, has_step=has_step,
                is_control=(cat == "control"), partners=partners,
            )

            # 证据描述
            evidence = self._build_evidence(cat, srow, stev, has_step, max_abs)
            warning = self._build_warning(constant, near_const, partners)

            rows.append({
                "variable": var, "category": cat, "target": target,
                "importance_level": level,
                "selection_score": round(float(score), 4),
                "recommended_lags": srow["recommended_lags"],
                "candidate_lag_range": srow["candidate_lag_range"],
                "best_lag": srow["best_lag"],
                "max_abs_spearman": srow["best_spearman_value"],
                "current_spearman": srow["spearman_lag0"],
                "dominant_ratio": qrow.get("dominant_ratio", np.nan),
                "near_constant": near_const,
                "evidence": evidence,
                "warning": warning,
            })

        self.recommendations_df = pd.DataFrame(rows)
        self._log(f"[recommend] 综合推荐完成：{len(rows)} 条。")

    def _classify(self, constant, near_const, max_abs, has_step, is_control, partners):
        if constant:
            return "D", 0.0
        if near_const:
            # 近常量控制变量若有阶跃证据仍可保留到 C
            return ("C" if (is_control and has_step) else "D"), \
                   (0.35 if (is_control and has_step) else 0.0)
        # 冗余：取较低分的成员降为 E（最终由物理意义决定保留哪一个）
        score = min(1.0, max_abs + (0.1 if (is_control and has_step) else 0.0))
        if partners:
            # 只有当自己是冗余对里较弱的一方才降 E（在 build 里二次确认）
            level = None
        if score >= LEVEL_A_THRESHOLD:
            level = "A"
        elif score >= LEVEL_B_THRESHOLD:
            level = "B"
        elif score >= LEVEL_C_THRESHOLD:
            level = "C"
        else:
            level = "D"
        return level, score

    def _build_evidence(self, cat, srow, stev, has_step, max_abs):
        parts = []
        if cat == "control" and has_step:
            for d, v in stev.items():
                if np.isfinite(v["peak_response"]) and np.isfinite(v["baseline_std"]) and \
                        abs(v["peak_response"]) > 2 * v["baseline_std"]:
                    parts.append(
                        f"阶跃({d})后目标出现响应(峰值{v['peak_response']:.2f},"
                        f"约{self._fmt_delay(v['estimated_response_delay_min'])})")
        bs = srow["best_spearman_value"]
        if np.isfinite(bs):
            direction = "正" if bs >= 0 else "负"
            parts.append(
                f"lag{int(srow['best_lag'])}处斯皮尔曼{direction}相关{bs:.2f}")
        if parts:
            return "；".join(parts)
        return f"当前斯皮尔曼{srow['spearman_lag0']:.2f}，信息量有限"

    @staticmethod
    def _fmt_delay(v) -> str:
        if not np.isfinite(v):
            return "延迟未稳定"
        return f"{int(v)}min"

    def _build_warning(self, constant, near_const, partners):
        w = []
        if constant:
            w.append("常量变量")
        if near_const:
            w.append("近常量(主导值占比≥阈值)")
        if partners:
            w.append("与[" + ",".join(partners) + "]高度冗余，请结合测点位置与物理意义择一")
        return "；".join(w) if w else ""

    # ------------------------------------------------------------------
    # 绘图
    # ------------------------------------------------------------------
    def _save_fig(self, fig, path: Path) -> None:
        try:
            fig.tight_layout()
            fig.savefig(path, dpi=FIGURE_DPI, format=FIGURE_FORMAT)
        finally:
            plt.close(fig)

    def make_plots(self) -> None:
        for d in (self.fig_lag_dir, self.fig_cc_dir, self.fig_scatter_dir,
                  self.fig_step_dir, self.fig_ac_dir, self.fig_red_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._plot_lag_curves()
        self._plot_cross_correlation()
        self._plot_step_response()
        self._plot_autocorrelation()
        self._plot_redundancy()
        self._plot_lag_scatter()
        self._log("[plots] 全部图表生成完成。")

    def _plot_lag_curves(self) -> None:
        for (var, target), g in self.lag_corr_df.groupby(["variable", "target"]):
            g = g.sort_values("lag_minutes")
            lags = g["lag_minutes"].to_numpy()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(lags, g["pearson"].to_numpy(), marker="o", ms=3,
                    label="Pearson", color="#1f77b4")
            ax.plot(lags, g["spearman"].to_numpy(), marker="s", ms=3,
                    label="Spearman", color="#d62728")
            ax.axhline(0, color="grey", lw=0.8, ls="--")
            # 候选 lag 区域
            sub = self.lag_summary_df[
                (self.lag_summary_df["variable"] == var) &
                (self.lag_summary_df["target"] == target)
            ]
            if len(sub) and sub.iloc[0]["candidate_lags"]:
                cvals = [int(x) for x in str(sub.iloc[0]["candidate_lags"]).split(",") if x]
                if cvals:
                    ax.axvspan(min(cvals), max(cvals), color="orange", alpha=0.15,
                               label="候选lag区间")
            ax.set_xlabel("Input leads target by X minutes")
            ax.set_ylabel("Correlation")
            ax.set_title(f"{var} → {target}")
            ax.legend()
            ax.grid(alpha=0.3)
            self._save_fig(fig, self.fig_lag_dir / f"{var}__{target}.{FIGURE_FORMAT}")

    def _plot_cross_correlation(self) -> None:
        for (var, target), g in self.cross_corr_df.groupby(["variable", "target"]):
            g = g.sort_values("lag_minutes")
            lags = g["lag_minutes"].to_numpy()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(lags, g["pearson"].to_numpy(), marker="o", ms=3,
                    label="Pearson", color="#1f77b4")
            ax.plot(lags, g["spearman"].to_numpy(), marker="s", ms=3,
                    label="Spearman", color="#d62728")
            ax.axvline(0, color="grey", lw=0.8, ls="--")
            ax.axhline(0, color="grey", lw=0.8, ls=":")
            ax.set_xlabel("lag (min)  <0: target leads input (feedback)  >0: input leads")
            ax.set_ylabel("Correlation")
            ax.set_title(f"{var} vs {target}（正lag用于特征，负lag仅反馈诊断）")
            ax.legend()
            ax.grid(alpha=0.3)
            self._save_fig(fig, self.fig_cc_dir / f"{var}__{target}.{FIGURE_FORMAT}")

    def _plot_step_response(self) -> None:
        for (var, target), g in self.step_summary_df.groupby(["variable", "target"]):
            fig, ax = plt.subplots(figsize=(7, 4))
            # 从保存的响应里重绘（summary 里只存了统计量，这里用轻量近似：
            # 若需要更精细曲线可回看 step_response 实现）
            ax.axhline(0, color="grey", lw=0.8, ls="--")
            ax.axvline(0, color="grey", lw=0.8, ls=":")
            for _, r in g.iterrows():
                ax.scatter(r["peak_time_min"], r["peak_response"],
                           label=f"{r['direction']} (peak {r['peak_response']:.2f})")
            ax.set_xlabel("Minutes after control change")
            ax.set_ylabel("Δ target (vs baseline)")
            ax.set_title(f"{var} → {target}（阶跃响应峰值示意）")
            ax.legend()
            ax.grid(alpha=0.3)
            self._save_fig(fig, self.fig_step_dir / f"{var}__{target}.{FIGURE_FORMAT}")

    def _plot_autocorrelation(self) -> None:
        for target, g in self.autocorr_df.groupby("target"):
            g = g.sort_values("lag_minutes")
            lags = g["lag_minutes"].to_numpy()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(lags, g["pearson"].to_numpy(), marker="o", ms=3, label="Pearson")
            ax.plot(lags, g["spearman"].to_numpy(), marker="s", ms=3, label="Spearman")
            ax.set_xlabel("lag (min)")
            ax.set_ylabel("Autocorrelation")
            ax.set_title(f"{target} 自相关")
            ax.legend()
            ax.grid(alpha=0.3)
            self._save_fig(fig, self.fig_ac_dir / f"{target}.{FIGURE_FORMAT}")

    def _plot_redundancy(self) -> None:
        if not hasattr(self, "_redundancy_matrices"):
            return
        names = self._redundancy_matrices["names"]
        S = self._redundancy_matrices["spearman"]
        fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.5),
                                        max(6, len(names) * 0.45)))
        im = ax.imshow(S, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=90)
        ax.set_yticks(range(len(names)), names)
        fig.colorbar(im, ax=ax, label="Spearman")
        ax.set_title("输入变量间 Spearman 相关矩阵")
        self._save_fig(fig, self.fig_red_dir / f"spearman_heatmap.{FIGURE_FORMAT}")

    def _plot_lag_scatter(self) -> None:
        # 对每个目标取最重要的前 N 个变量，画 lag=0 与 lag=best 的散点
        for label in self.targets:
            sub = self.recommendations_df[
                (self.recommendations_df["target"] == label) &
                (self.recommendations_df["importance_level"].isin(["A", "B"]))
            ]
            if sub.empty:
                continue
            sub = sub.reindex(sub["selection_score"].sort_values(ascending=False).index)
            top = sub.head(SCATTER_TOP_N)
            for _, r in top.iterrows():
                c = next((x for x in self.candidates if x["short"] == r["variable"]), None)
                if c is None:
                    continue
                y = self.df[self.targets[label]].to_numpy(dtype=float)
                best = r["best_lag"]
                if not np.isfinite(best):
                    best = 0
                best = int(best)
                fig, axes = plt.subplots(1, 2, figsize=(11, 4))
                for ax, lag, tt in ((axes[0], 0, f"{r['variable']}(t)"),
                                    (axes[1], best, f"{r['variable']}(t-{best})")):
                    x = self._shift_col(c["full"], lag)
                    mask = np.isfinite(x) & np.isfinite(y)
                    ax.scatter(x[mask], y[mask], s=2, alpha=0.3)
                    rp, _ = _corr_arrays(x, y, "pearson", min_samples=1)
                    rs, _ = _corr_arrays(x, y, "spearman", min_samples=1)
                    ax.set_xlabel(tt)
                    ax.set_ylabel(f"{label}")
                    ax.set_title(f"Pearson {rp:.2f} / Spearman {rs:.2f}")
                    ax.grid(alpha=0.3)
                fig.suptitle(f"{r['variable']} → {label}")
                self._save_fig(fig, self.fig_scatter_dir / f"{r['variable']}__{label}.{FIGURE_FORMAT}")

    # ------------------------------------------------------------------
    # 保存结果
    # ------------------------------------------------------------------
    def save_results(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        enc = "utf-8-sig"

        def _to(fname, df):
            if df is None or df.empty:
                return
            df.to_csv(self.output_dir / fname, index=False, encoding=enc)

        _to("variable_quality.csv", self.quality_df)
        _to("current_correlation.csv", self.current_corr_df)
        _to("lag_correlation_all.csv", self.lag_corr_df)
        _to("lag_summary.csv", self.lag_summary_df)
        _to("cross_correlation.csv", self.cross_corr_df)
        _to("delta_lag_correlation.csv", self.delta_lag_df)
        _to("step_response_summary.csv", self.step_summary_df)
        _to("target_autocorrelation.csv", self.autocorr_df)
        _to("redundant_pairs.csv", self.redundant_pairs_df)
        _to("feature_recommendations.csv", self.recommendations_df)

        if hasattr(self, "_redundancy_matrices"):
            names = self._redundancy_matrices["names"]
            pd.DataFrame(self._redundancy_matrices["pearson"], index=names, columns=names) \
                .to_csv(self.output_dir / "feature_correlation_matrix_pearson.csv", encoding=enc)
            pd.DataFrame(self._redundancy_matrices["spearman"], index=names, columns=names) \
                .to_csv(self.output_dir / "feature_correlation_matrix_spearman.csv", encoding=enc)

        # 列名清单，便于人工核对
        with open(self.output_dir / "columns_inventory.txt", "w", encoding="utf-8") as f:
            for i, c in enumerate(self.df.columns):
                f.write(f"{i:3d}  {c}\n")

        self._log(f"[save] 结果已保存到 {self.output_dir}")

    # ------------------------------------------------------------------
    # 控制台报告
    # ------------------------------------------------------------------
    def print_report(self) -> None:
        print("\n" + "=" * 60)
        print("变量筛选与时间滞后分析完成")
        print("=" * 60)
        print(f"\n有效数据记录数: {len(self.df)}")
        print(f"候选输入变量: {len(self.candidates)}")
        print(f"近常量变量: {int(self.quality_df['near_constant'].sum())}")
        print(f"常量变量: {int(self.quality_df['constant'].sum())}")
        print(f"\n预测目标:\n{TARGET_TEMP_COL}\n{TARGET_HUMIDITY_COL}")
        lags = self._build_lag_grid()
        print(f"\nLag扫描范围:\n{min(lags)} ~ {max(lags)} min")
        for label in self.targets:
            sub = self.recommendations_df[self.recommendations_df["target"] == label]
            print(f"\n" + "-" * 60)
            print(f"{label}候选变量")
            print("-" * 60)
            if sub.empty:
                print("  (无)")
                continue
            cnt = sub["importance_level"].value_counts()
            for lv in ["A", "B", "C", "D", "E"]:
                print(f"  {lv}类: {int(cnt.get(lv, 0))}")
        print(f"\n结果文件:\n{self.output_dir}/feature_recommendations.csv\n{self.output_dir}/lag_summary.csv")
        print(f"\n图表:\n{self.fig_lag_dir}\n{self.fig_step_dir}")
        print("=" * 60)

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------
    def run(self) -> None:
        t_start = time.perf_counter()
        self.df = self.load_data()
        self.inspect_columns()
        self.prepare_time_axis()
        self.identify_continuous_segments()
        self.resolve_targets()
        self.resolve_candidates()

        self.analyze_candidate_quality()
        self.analyze_current_correlation()
        self.analyze_lag_correlation()
        self.summarize_lags()
        self.analyze_cross_correlation()
        self.analyze_change_correlation()
        self.detect_control_steps()
        self.analyze_step_response()
        self.analyze_target_autocorrelation()
        self.analyze_feature_redundancy()
        self.build_feature_recommendations()

        self.save_results()
        self.make_plots()
        self.print_report()
        self._log(f"\n总耗时 {time.perf_counter() - t_start:.1f}s。")


def main() -> None:
    warnings.simplefilter("ignore", RuntimeWarning)
    analyzer = IndustrialLagAnalyzer()
    analyzer.run()


if __name__ == "__main__":
    main()
