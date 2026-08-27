# -*- coding: utf-8 -*-
"""
industrial_cleaner.py
=====================

工业历史运行数据 异常检测与清洗脚本（仅数据清洗阶段，不做任何模型训练/特征工程/归一化/切分）。

处理对象
--------
工业除湿空调 / 除湿转轮机组 的 1 分钟采样历史运行数据。

本脚本完成
----------
    原始工业数据
        -> 数据质量检查（时间轴 / 重复 / 缺失 / 常量）
        -> 异常检测（停机 / 启动过渡 / 报警 / 通信 / 冻结 / 物理越界 / 尖峰 / 缺失）
        -> 异常标记（先标记，再决定是否删除）
        -> 数据清洗（仅连续传感器短缺失插值）
        -> 有效运行状态筛选
        -> 输出基础清洁运行数据 + 详细质量报告

核心原则
--------
    1. 先标记异常（flag_xxx），再决定是否删除（bad_data）。
    2. 所有 flag 相互独立保存，不覆盖已有标记。
    3. 不使用论文实验范围过滤工业数据；物理范围只设置绝对边界。
    4. 不把阀门开度 / 控制信号 / 设定值 当作"变化快=异常"。
    5. 同一输入与参数下结果可复现（本脚本无随机性）。

依赖
----
    Python 3.10+ / pandas / numpy / openpyxl / pathlib / json / logging / typing

运行
----
    python src/industrial_cleaner.py

输出
----
    data/interim/industrial_data_flagged.csv     原始字段 + 全部 flag（供人工审计）
    data/processed/industrial_data_clean.csv     基础清洁运行数据（不代表已经达到稳态）
    results/data_quality_report.json             全流程清洗统计报告
"""

from __future__ import annotations

import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# 控制台输出编码：Windows 终端可能是 GBK，这里尝试统一为 UTF-8，失败则忽略。
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# ============================================================
# 工业数据清洗配置
# ============================================================
# 所有需要你按现场情况修改的参数都集中在这里。
# 修改后无需改动下方核心程序。

# ---------------- 输入 / 输出 ----------------
# 原始数据文件路径（支持 .xlsx / .xls / .csv）。
# 当前数据文件位于 data/raw/；如现场路径不同，请修改 INPUT_FILE。
INPUT_FILE = "data/raw/SDHU阴极搅拌L1-01_20260315-20260531_1分钟_已校验.xlsx"

OUTPUT_FLAGGED = "data/interim/industrial_data_flagged.csv"
OUTPUT_CLEAN = "data/processed/industrial_data_clean.csv"
OUTPUT_REPORT = "results/data_quality_report.json"
LOG_FILE = "logs/industrial_cleaner.log"

# ---------------- 时间列 ----------------
TIME_COL = "时间"
# 可选：若时间列为字符串且无法自动解析，指定格式，例如 "%Y-%m-%d %H:%M:%S"；None 表示自动推断。
TIME_FORMAT: Optional[str] = None

# ---------------- 列名前缀 ----------------
# 除时间列外，几乎所有列都带相同前缀。配置中下面所有列名用"短名"，运行时会自动加前缀解析。
# 若某列无前缀，请把它改成与 Excel 完全一致的完整列名（解析器会先尝试"前缀+短名"，再尝试原名）。
COL_PREFIX = "SDHU阴极搅拌L1-01-"

# ---------------- 运行状态 ----------------
RUN_STATUS_COL = "机组运行信号"          # 关键字段，不存在会直接报错
RUN_ON_VALUE = 1                        # 运行信号 = 该值 表示"运行中"

# ---------------- 启动过渡 ----------------
# 启动后的前 N 分钟只是经验性的“启动保护/过渡排除窗口”，用于排除明显启动动态。
# 它不等于正式稳态判定；真正的稳态识别将在后续独立模块中完成。
STARTUP_EXCLUDE_MINUTES = 30

# ---------------- 通信 / 采集异常 ----------------
# 通信/采集状态列（这些列出现非正常取值时 -> flag_comm）。
# 注意：本数据 通信状态 / 采集状态 实际取值 = 1(正常) / 0(异常) / '--'(采集缺失)，
#       其中 0 与 '--' 都表示非正常，因此 0 也列入非法取值。
COMM_STATUS_COLUMNS = [
    "通信状态",
    "采集状态",
]
# 判定"非法/离线"的取值集合。比较时会先做归一化（去空格、数字 1.0->1、忽略大小写）。
INVALID_STATUS_VALUES = [
    "--", "—", "‐",
    "离线", "异常", "通信失败", "采集失败",
    "0", 0,
    "offline", "fault", "error",
]

# ---------------- 报警状态 ----------------
# 报警类字段。本数据中这些字段当前全部为常量 0（本段时间无报警），但脚本仍按通用规则处理。
ALARM_COLUMNS = [
    "机组总报警", "消防报警",
    "初效报警", "中效报警", "高效报警",
    "转轮停转报警", "转轮电机过载报警",
    "送风机缺风报警", "防火阀报警",
    "1#送风机报警", "2#送风机报警", "3#送风机报警",
    "电表通讯报警", "相序报警",
    "再热防冻报警", "再生初效报警",
    "再生排风温度过高报警", "再生蒸汽高温机械开关报警",
    "再生风机缺风报警", "再生风机过载报警", "再生风温度过高报警",
]
# 判定"处于报警状态"的取值集合（支持 0/1、True/False、正常/报警 等不同编码）。
ALARM_ACTIVE_VALUES = [
    1, "1", "1.0",
    "true", "True", "TRUE",
    "报警", "alarm", "Alarm", "ALARM",
]

# ---------------- 冻结 / 卡死检测 ----------------
# 仅对这些"连续过程传感器"检测冻结。阀门开度 / 设定值 / 启停信号不参与冻结检测。
FREEZE_SENSOR_COLUMNS = [
    "新风温度", "新风湿度",
    "回风温度", "回风湿度",
    "二级表冷后温度", "二级表冷后湿度",
    "送风温度", "送风湿度",
    "再生风温度", "再生排风温度",
]
# 每分钟：至少 FREEZE_MIN_SENSOR_RATIO 比例的传感器与上一分钟"不变"，且持续 >= FREEZE_MIN_DURATION 分钟。
FREEZE_MIN_SENSOR_RATIO = 0.6
FREEZE_MIN_DURATION = 5
# 判定"不变"的容差。key 为列名的子串（如 "温度"/"湿度"），按子串匹配；未匹配到的列用默认容差。
# PLC 量化后相邻采样可能自然相同，因此用容差而非严格相等。
FREEZE_TOLERANCE = {
    "温度": 0.001,
    "湿度": 0.001,
}
FREEZE_DEFAULT_TOLERANCE = 0.0

# ---------------- 物理越界 ----------------
# 只设置非常明确的绝对物理边界（RH 0~100、阀门开度 0~100、风量 >=0 等）。
# 温度变量不要在这里写死狭窄范围；如需温度边界，请按工艺在此补充，未列出的变量不做越界检查。
PHYSICAL_RANGES = {
    "新风湿度": (0.0, 100.0),
    "回风湿度": (0.0, 100.0),
    "送风湿度": (0.0, 100.0),
    "二级表冷后湿度": (0.0, 100.0),

    "新风阀开度": (0.0, 100.0),
    "一次回风阀开度": (0.0, 100.0),
    "二次回风阀开度": (0.0, 100.0),
    "一级表冷预冷开度": (0.0, 100.0),
    "三级后水阀开度": (0.0, 100.0),
    "二级前水阀开度": (0.0, 100.0),
    "热水再热开度": (0.0, 100.0),
    "再生热水开度": (0.0, 100.0),
    "再生蒸汽开度": (0.0, 100.0),

    "送风风量": (0.0, None),
    # 温度范围示例（请根据工艺补充，例如）：
    # "送风温度": (0.0, 60.0),
    # "再生风温度": (0.0, 160.0),
}

# ---------------- 尖峰检测 ----------------
# 仅对连续传感器（温度/湿度/压力/风量）做尖峰检测。
# 阀门开度 / 启停信号 / 模式 / 设定值 / 风机输出 等控制器阶跃是正常现象，不参与尖峰检测。
SPIKE_SENSOR_COLUMNS = [
    "新风温度", "新风湿度",
    "回风温度", "回风湿度",
    "二级表冷后温度", "二级表冷后湿度",
    "送风温度", "送风湿度",
    "再生风温度", "再生排风温度",
    "初效压差值", "中效压差值", "送风压力值",
    "送风风量",
]
# Hampel：对一阶差分 dx 用 rolling median + MAD 判断。
# |dx - median(dx)| > HAMPEL_N_SIGMA * 1.4826 * MAD
HAMPEL_WINDOW = 15
HAMPEL_N_SIGMA = 6

# ---------------- 缺失值处理 ----------------
# 连续传感器：连续缺失 <= MAX_INTERPOLATION_GAP 分钟 -> 线性插值（仅 limit_area='inside'）。
#            连续缺失 >  MAX_INTERPOLATION_GAP 分钟 -> 不插值，标记 flag_missing。
MAX_INTERPOLATION_GAP = 2
# 只有明确列出的连续传感器允许插值，不能仅凭 float dtype 推断。
INTERPOLATABLE_SENSOR_COLUMNS = [
    "新风温度", "新风湿度",
    "回风温度", "回风湿度",
    "二级表冷后温度", "二级表冷后湿度",
    "送风温度", "送风湿度",
    "再生风温度", "再生排风温度",
    "初效压差值", "中效压差值", "送风压力值", "送风风量",
]
# 离散变量（运行信号/报警/模式等）禁止线性插值，出现缺失直接标记 flag_missing。
DISCRETE_COLUMNS = [
    "机组运行信号", "开关机", "工况模式", "本地/远程选择", "报警复位",
    "排风机启停", "转轮电机启停", "除湿模式选择", "送风输出手动",
    "1#送风机启停", "2#送风机启停", "3#送风机启停",
]

# ---------------- 常量 / 近常量字段 ----------------
NEAR_CONSTANT_THRESHOLD = 0.995      # 主导值占比 >= 该阈值视为"近常量"
DROP_CONSTANT_COLUMNS = True         # 是否从 clean 数据中删除完全常量列
DROP_NEAR_CONSTANT_COLUMNS = False   # 是否删除近常量列（默认仅报告，不删除）

# ---------------- 其它 ----------------
# 无效表示（统一转为 NaN）。注意：通信状态的 '--' 在转 NaN 之前已先被 flag_comm 捕获。
INVALID_MARKERS = [
    "--", "—", "‐", "-", " ", "", "null", "None", "none", "nan", "NaN",
    "N/A", "NA", "na", "NULL", "Null",
]


# ============================================================
# 工具函数
# ============================================================

def _setup_logger(log_file: Optional[str] = None) -> logging.Logger:
    """配置日志：控制台 + 文件（UTF-8）。"""
    logger = logging.getLogger("industrial_cleaner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file:
        try:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except Exception as exc:  # 日志文件写不了不致命
            logger.warning("无法创建日志文件 %s：%s", log_file, exc)

    return logger


def _jsonable(obj: Any) -> Any:
    """递归把 numpy / pandas 类型转成可 JSON 序列化的 Python 原生类型。"""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, pd.Period):
        return str(obj)
    if isinstance(obj, (float, np.float64)):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    # pd.NaT / pd.NA 等缺失标量 -> null
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def _canonicalize(value: Any) -> str:
    """把取值归一化成可比较的字符串 token（去空格、1.0->1、忽略大小写）。"""
    if pd.isna(value):
        return "nan"
    s = str(value).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
        return s
    except (ValueError, TypeError):
        return s.lower()


def _safe_ratio(count: int, total: int) -> float:
    """安全计算比例；空数据返回 0，避免除零。"""
    return round(float(count) / total, 6) if total else 0.0


# ============================================================
# 主类
# ============================================================

class IndustrialDataCleaner:
    """工业时序数据异常检测与清洗器。

    用法：
        cleaner = IndustrialDataCleaner()
        report = cleaner.run()
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or _setup_logger(LOG_FILE)
        self.df: Optional[pd.DataFrame] = None
        self.time_stats: Dict[str, Any] = {}
        self.flag_cols: List[str] = [
            "flag_stop", "flag_startup", "flag_alarm", "flag_comm",
            "flag_freeze", "flag_physical", "flag_spike", "flag_missing",
        ]
        self.freeze_events: List[Dict[str, Any]] = []
        self.spike_events: List[Dict[str, Any]] = []
        self.physical_events: List[Dict[str, Any]] = []
        self.comm_stats: Dict[str, Any] = {}
        self.alarm_stats: Dict[str, int] = {}
        self.constant_info: Dict[str, Any] = {}
        self.field_mapping: Dict[str, List[str]] = {}
        self.unmapped_columns: List[str] = []
        self.report: Dict[str, Any] = {}

        # 列名解析器所需
        self._columns: List[str] = []

    # ------------------------------------------------------------------
    # 列名解析
    # ------------------------------------------------------------------
    def _resolve_col(self, short_name: str) -> Optional[str]:
        """把配置短名解析为实际列名。

        顺序：1) 前缀 + 短名；2) 短名本身；3) 返回 None（说明该列不存在）。
        """
        candidates = []
        if COL_PREFIX and not short_name.startswith(COL_PREFIX):
            candidates.append(COL_PREFIX + short_name)
        candidates.append(short_name)
        for cand in candidates:
            if cand in self._columns:
                return cand
        return None

    def _resolve_cols(self, short_names: Sequence[str]) -> List[str]:
        """解析一批列名，返回实际存在且去重后的列名列表；缺失的列记录告警。"""
        resolved: List[str] = []
        seen = set()
        for name in short_names:
            col = self._resolve_col(name)
            if col is None:
                self.logger.warning("配置列 [%s] 在数据中不存在，已跳过", name)
                continue
            if col not in seen:
                seen.add(col)
                resolved.append(col)
        return resolved

    # ------------------------------------------------------------------
    # 1. 读取
    # ------------------------------------------------------------------
    def load_data(self) -> pd.DataFrame:
        """读取原始数据：识别时间列、转 datetime、按时间升序、去重时间戳。"""
        path = Path(INPUT_FILE)
        if not path.exists():
            raise FileNotFoundError(f"找不到输入文件：{path.resolve()}")

        suffix = path.suffix.lower()
        self.logger.info("正在读取数据文件 %s ...（请稍候）", path)
        if suffix in (".xlsx", ".xls"):
            if suffix == ".xls":
                try:
                    import xlrd  # noqa: F401
                except ImportError as exc:
                    raise ImportError("读取 .xls 需要 xlrd，请先 pip install xlrd") from exc
            df = pd.read_excel(path, sheet_name=0)
        elif suffix == ".csv":
            df = self._read_csv(path)
        else:
            raise ValueError(f"不支持的文件类型：{suffix}（仅支持 .xlsx / .xls / .csv）")

        self.logger.info("读取完成：%d 行 × %d 列", df.shape[0], df.shape[1])
        self._columns = list(df.columns)

        # 关键字段：时间列
        time_col = self._resolve_col(TIME_COL)
        if time_col is None:
            raise KeyError(
                f"关键字段 时间列 [{TIME_COL}] 在数据中不存在。"
                f"请检查 TIME_COL 配置。实际列名见上方打印。"
            )
        self.time_col = time_col

        # 时间解析：不允许默默吞掉解析异常
        try:
            df[time_col] = pd.to_datetime(df[time_col], format=TIME_FORMAT, errors="raise")
        except Exception as exc:
            raise ValueError(
                f"时间列 [{time_col}] 无法解析为 datetime（TIME_FORMAT={TIME_FORMAT}）。"
                f"原始异常：{exc}"
            ) from exc

        # 去重时间戳（保留首次出现的行），并记录数量
        dup_mask = df.duplicated(subset=[time_col], keep="first")
        n_dup = int(dup_mask.sum())
        if n_dup > 0:
            self.logger.warning("发现 %d 个重复时间戳，已按保留首次出现的规则删除。", n_dup)
            df = df.loc[~dup_mask].reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)
        self.n_duplicate_timestamps = n_dup

        # 检查重复整行数据（仅统计，不删除；时间戳唯一时通常为 0）
        self.n_duplicate_rows = int(df.duplicated().sum())
        if self.n_duplicate_rows > 0:
            self.logger.warning("发现 %d 个完全重复的整行数据（仅统计，未删除）。", self.n_duplicate_rows)

        # 按时间升序排列
        df = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)

        self.n_original_columns = df.shape[1]  # 原始变量数量（不含后续添加的 flag 列）
        self.df = df
        return df

    @staticmethod
    def _read_csv(path: Path) -> pd.DataFrame:
        """读取 CSV，自动尝试 utf-8 / gbk 编码。"""
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                return pd.read_csv(path, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise UnicodeDecodeError("utf-8", b"", 0, 1, f"无法用 utf-8/gbk 读取 {path}")

    # ------------------------------------------------------------------
    # 2. 时间轴检查
    # ------------------------------------------------------------------
    def check_time_axis(self) -> Dict[str, Any]:
        """检查时间轴质量：重复/缺失分钟、非 1min 间隔、最大间隔。"""
        assert self.df is not None
        t = self.df[self.time_col]
        if self.df.empty:
            stats = {
                "开始时间": None, "结束时间": None, "总记录数": 0,
                "唯一时间戳数量": 0,
                "重复时间戳数量": getattr(self, "n_duplicate_timestamps", 0),
                "重复整行数量": getattr(self, "n_duplicate_rows", 0),
                "缺失时间戳数量": 0, "最大时间间隔_分钟": 0.0,
                "非1分钟时间间隔数量": 0,
            }
            self.time_stats = stats
            self.logger.warning("输入数据为空：保留输出结构，不执行相邻点异常判断。")
            return stats
        start = t.iloc[0]
        end = t.iloc[-1]
        n = len(self.df)

        # 相邻时间差（分钟）
        dt_min = t.diff().dt.total_seconds() / 60.0
        dt_valid = dt_min.dropna()

        non_1min = int(((dt_valid.abs() - 1.0).abs() > 1e-6).sum()) if len(dt_valid) else 0
        max_gap = float(dt_valid.max()) if len(dt_valid) else 0.0

        # 期望的 1 分钟网格点数（首尾都算一个点）
        expected = int(round((end - start).total_seconds() / 60.0)) + 1
        missing_minutes = max(0, expected - int(t.nunique()))

        stats = {
            "开始时间": start,
            "结束时间": end,
            "总记录数": n,
            "唯一时间戳数量": int(t.nunique()),
            "重复时间戳数量": getattr(self, "n_duplicate_timestamps", 0),  # 去重前的数量
            "重复整行数量": getattr(self, "n_duplicate_rows", 0),
            "缺失时间戳数量": missing_minutes,
            "最大时间间隔_分钟": max_gap,
            "非1分钟时间间隔数量": non_1min,
        }
        self.time_stats = stats
        self.logger.info(
            "时间轴：%s ~ %s，共 %d 条，缺失分钟 %d，非1分钟间隔 %d，最大间隔 %.1f 分钟",
            start, end, n, missing_minutes, non_1min, max_gap,
        )
        return stats

    # ------------------------------------------------------------------
    # 字段分析（先看列，再清洗）
    # ------------------------------------------------------------------
    def analyze_fields(self) -> None:
        """打印实际列名，并输出字段映射与未映射字段（不擅自猜测字段含义）。"""
        assert self.df is not None
        self.logger.info("数据共有 %d 列，完整列名如下：", len(self.df.columns))
        for i, c in enumerate(self.df.columns):
            self.logger.info("  [%2d] %s", i, c)

        mapping_specs: Dict[str, Sequence[str]] = {
            "时间列": [TIME_COL],
            "运行状态列": [RUN_STATUS_COL],
            "通信状态列": COMM_STATUS_COLUMNS,
            "报警列": ALARM_COLUMNS,
            "冻结检测列": FREEZE_SENSOR_COLUMNS,
            "尖峰检测列": SPIKE_SENSOR_COLUMNS,
            "物理范围列": list(PHYSICAL_RANGES.keys()),
            "离散列": DISCRETE_COLUMNS,
            "允许插值的连续传感器列": INTERPOLATABLE_SENSOR_COLUMNS,
        }
        mapped_cols = set()
        for category, names in mapping_specs.items():
            resolved = self._resolve_cols(names)
            self.field_mapping[category] = resolved
            mapped_cols.update(resolved)
            self.logger.info("字段映射[%s] -> %d 列：%s", category, len(resolved), resolved)

        # 未映射列 = 存在但不属于任何配置类别（留给用户确认）
        self.unmapped_columns = [c for c in self.df.columns if c not in mapped_cols]
        if self.unmapped_columns:
            self.logger.info("以下 %d 列未被任何配置覆盖（待人工确认用途）：", len(self.unmapped_columns))
            for c in self.unmapped_columns:
                self.logger.info("  - %s", c)

        # 关键字段校验
        run_col = self._resolve_col(RUN_STATUS_COL)
        if run_col is None:
            raise KeyError(
                f"关键字段 运行信号列 [{RUN_STATUS_COL}] 不存在。"
                f"请检查 RUN_STATUS_COL 配置。"
            )
        self.run_status_col = run_col

    # ------------------------------------------------------------------
    # 3. 通信 / 采集异常（必须在无效值转 NaN 之前基于原始值判断）
    # ------------------------------------------------------------------
    def detect_communication_faults(self) -> None:
        """通信/采集状态异常 -> flag_comm。"""
        assert self.df is not None
        self.df["flag_comm"] = False
        invalid_set = {_canonicalize(v) for v in INVALID_STATUS_VALUES}
        invalid_set |= {"", "nan", "none", "null", "na"}

        comm_cols = self._resolve_cols(COMM_STATUS_COLUMNS)
        per_col_stats: Dict[str, Dict[str, int]] = {}
        for col in comm_cols:
            # 向量化归一化 + 取值分布统计
            canon_series = self.df[col].map(_canonicalize)
            value_counts = canon_series.value_counts(dropna=False).to_dict()
            fault_mask = canon_series.isin(invalid_set)
            n_fault = int(fault_mask.sum())
            self.df.loc[fault_mask, "flag_comm"] = True
            per_col_stats[col] = {
                "取值分布": value_counts,
                "异常数量": n_fault,
                "异常比例": round(n_fault / len(self.df), 6) if len(self.df) else 0.0,
            }
            self.logger.info("通信状态列 [%s]：异常 %d 条，取值分布 %s", col, n_fault, value_counts)

        self.comm_stats = {
            "通信列": per_col_stats,
            # 同一行多个通信字段异常只计为一条不可靠记录。
            "总通信异常数量": int(self.df["flag_comm"].sum()),
        }

    # ------------------------------------------------------------------
    # 4. 无效表示统一转 NaN + 数值化
    # ------------------------------------------------------------------
    def normalize_invalid_values(self) -> None:
        """把 '--'/''/'null' 等无效表示统一为 NaN，并把 object 数值列转为数值类型。

        说明：已知无效标记（INVALID_MARKERS）-> NaN 是合法清洗；
              未知的非数值字符串不会默默转 NaN，而是保留原样并告警。
        """
        assert self.df is not None
        cols = [c for c in self.df.columns if c != self.time_col]

        n_converted = 0
        for col in cols:
            if pd.api.types.is_numeric_dtype(self.df[col]):
                continue
            # 非数值列：先把已知无效标记替换为 NaN（该步始终生效），再尝试转数值
            cleaned = self.df[col].where(~self.df[col].isin(INVALID_MARKERS))
            self.df[col] = cleaned  # 先写回：已知无效标记已变为 NaN
            try:
                self.df[col] = pd.to_numeric(cleaned, errors="raise")
                n_converted += 1
            except (ValueError, TypeError):
                # 含未知非数值字符串：保留为对象类型，但已知标记已转 NaN，并明确告警
                self.logger.warning("列 [%s] 含未知非数值字符串，保留为对象类型（已知无效标记已转 NaN）。", col)
        self.logger.info("无效表示统一：已将 %d 个非数值列转换为数值类型。", n_converted)

    # ------------------------------------------------------------------
    # 5. 停机
    # ------------------------------------------------------------------
    def detect_stop_periods(self) -> None:
        """机组运行信号 != 运行值 -> flag_stop。"""
        assert self.df is not None
        self.df["flag_stop"] = False
        run_col = getattr(self, "run_status_col", None) or self._resolve_col(RUN_STATUS_COL)
        if run_col is None:
            raise KeyError(f"运行信号列 [{RUN_STATUS_COL}] 不存在。")

        # 运行信号可能被解析成 float（1.0），用容差比较更稳
        run_series = pd.to_numeric(self.df[run_col], errors="coerce")
        not_running = pd.Series(
            ~np.isclose(run_series, float(RUN_ON_VALUE), rtol=0, atol=1e-9),
            index=self.df.index,
        )
        # NaN（缺失）也视为非正常运行
        not_running = not_running | run_series.isna()
        self.df.loc[not_running, "flag_stop"] = True
        self.logger.info("停机标记：%d 条 (%.2f%%)。",
                         int(self.df["flag_stop"].sum()),
                         100.0 * float(self.df["flag_stop"].mean()))

    # ------------------------------------------------------------------
    # 6. 启动过渡
    # ------------------------------------------------------------------
    def detect_startup_transient(self) -> None:
        """真实且时间连续的 0 -> 1 后，标记经验性启动保护/过渡窗口。"""
        assert self.df is not None
        self.df["flag_startup"] = False
        run_col = getattr(self, "run_status_col", None) or self._resolve_col(RUN_STATUS_COL)
        if run_col is None:
            return

        run_series = pd.to_numeric(self.df[run_col], errors="coerce")
        is_running = pd.Series(
            np.isclose(run_series, float(RUN_ON_VALUE), rtol=0, atol=1e-9),
            index=self.df.index,
        )

        # 第一行此前状态未知；仅真实、连续 1 分钟的 0 -> 1 才是启动沿。
        prev_run_series = run_series.shift(1)
        prev_explicitly_stopped = pd.Series(
            np.isclose(prev_run_series, 0.0, rtol=0, atol=1e-9),
            index=self.df.index,
        ) & prev_run_series.notna()
        valid_1min_transition = self.df[self.time_col].diff().eq(pd.Timedelta(minutes=1))
        startup_edge = (
            is_running
            & prev_explicitly_stopped
            & valid_1min_transition
        )

        flag = pd.Series(False, index=self.df.index)
        time_arr = self.df[self.time_col].to_numpy()  # datetime64[ns]
        window = np.timedelta64(STARTUP_EXCLUDE_MINUTES, "m")
        for pos in np.flatnonzero(startup_edge.to_numpy()):
            # 启动后 STARTUP_EXCLUDE_MINUTES 分钟窗口；用二分定位避免每次全表扫描
            start_ts = time_arr[pos]
            lo = np.searchsorted(time_arr, start_ts, side="left")
            hi = np.searchsorted(time_arr, start_ts + window, side="left")
            flag.iloc[lo:hi] = True
        self.df["flag_startup"] = flag
        self.logger.info("启动过渡：%d 次启动，标记 %d 条 (%.2f%%)。",
                         int(startup_edge.sum()),
                         int(flag.sum()),
                         100.0 * float(flag.mean()))

    # ------------------------------------------------------------------
    # 7. 报警
    # ------------------------------------------------------------------
    def detect_alarm_periods(self) -> None:
        """报警字段处于报警状态 -> flag_alarm。"""
        assert self.df is not None
        self.df["flag_alarm"] = False
        active_set = {_canonicalize(v) for v in ALARM_ACTIVE_VALUES}

        alarm_cols = self._resolve_cols(ALARM_COLUMNS)
        self.alarm_stats = {}
        for col in alarm_cols:
            canon = self.df[col].map(_canonicalize)
            active = canon.isin(active_set)
            # 数值型报警列：非零也可视为报警（兼容 0/1 之外的编码）
            if pd.api.types.is_numeric_dtype(self.df[col]):
                active = active | (pd.to_numeric(self.df[col], errors="coerce").fillna(0) != 0)
            n_active = int(active.sum())
            self.alarm_stats[col] = n_active
            if n_active > 0:
                self.df.loc[active, "flag_alarm"] = True
        total_alarm = int(self.df["flag_alarm"].sum())
        self.alarm_stats["总报警时间_分钟"] = total_alarm
        self.logger.info("报警标记：共 %d 条 (%.2f%%)，各列报警数量 %s",
                         total_alarm,
                         100.0 * float(self.df["flag_alarm"].mean()),
                         {c: v for c, v in self.alarm_stats.items() if c != "总报警时间_分钟" and v > 0})

    # ------------------------------------------------------------------
    # 8. 传感器冻结 / 卡死
    # ------------------------------------------------------------------
    def _freeze_tolerance(self, col: str) -> float:
        """解析某列的冻结容差：优先完整列名/短名精确匹配，其次子串匹配，最后用默认值。"""
        # 1) 精确匹配：完整列名 或 前缀+短名
        for key, tol in FREEZE_TOLERANCE.items():
            if col == key or (COL_PREFIX and col == COL_PREFIX + key):
                return float(tol)
        # 2) 子串匹配（回退）
        for key, tol in FREEZE_TOLERANCE.items():
            if key in col:
                return float(tol)
        return float(FREEZE_DEFAULT_TOLERANCE)

    def detect_sensor_freeze(self) -> None:
        """标记疑似传感器冻结/卡死并记录区间，保留标记供审计。"""
        assert self.df is not None
        self.df["flag_freeze"] = False
        sensor_cols = self._resolve_cols(FREEZE_SENSOR_COLUMNS)
        if not sensor_cols:
            self.logger.warning("冻结检测：没有可用的传感器列，跳过。")
            return

        n = len(self.df)
        if n == 0:
            self.freeze_events = []
            self.logger.info("冻结检测：输入为空，跳过。")
            return
        valid_1min_transition = self.df[self.time_col].diff().eq(pd.Timedelta(minutes=1))
        unchanged = np.zeros((n, len(sensor_cols)), dtype=bool)
        for j, col in enumerate(sensor_cols):
            s = pd.to_numeric(self.df[col], errors="coerce")
            tol = self._freeze_tolerance(col)
            # 时间断点处不比较，防止冻结事件跨越缺失时间段。
            d = s.diff().abs().where(valid_1min_transition)
            unchanged[:, j] = (d <= tol).to_numpy(dtype=bool)
            unchanged[0, j] = False  # 首行无上一分钟可比

        ratio = unchanged.sum(axis=1) / len(sensor_cols)
        frozen_cond = pd.Series(ratio >= FREEZE_MIN_SENSOR_RATIO, index=self.df.index)

        # 找连续 True 区间
        self.freeze_events = []
        if frozen_cond.any():
            group = (frozen_cond != frozen_cond.shift()).cumsum()
            for _, sub in self.df[frozen_cond].groupby(group):
                if len(sub) < FREEZE_MIN_DURATION:
                    continue
                start_time = sub[self.time_col].iloc[0]
                end_time = sub[self.time_col].iloc[-1]
                duration = len(sub)
                # 受影响传感器 = 该区间内数值全程不变（波动 <= 容差）的传感器
                sub_pos = self.df.index.get_indexer(sub.index)
                affected_names: List[str] = []
                for col in sensor_cols:
                    vals = pd.to_numeric(self.df[col].iloc[sub_pos], errors="coerce")
                    if vals.notna().any() and (float(vals.max()) - float(vals.min())) <= self._freeze_tolerance(col):
                        affected_names.append(col)
                self.freeze_events.append({
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration_minutes": duration,
                    "affected_sensor_count": len(affected_names),
                    "affected_sensors": affected_names,
                })
                self.df.loc[sub.index, "flag_freeze"] = True

        self.logger.info("冻结标记：%d 个疑似冻结区间，共 %d 条 (%.2f%%)；"
                         "冻结数据将作为数据质量异常从 clean 数据中删除。",
                         len(self.freeze_events),
                         int(self.df["flag_freeze"].sum()),
                         100.0 * float(self.df["flag_freeze"].mean()))

    # ------------------------------------------------------------------
    # 9. 物理越界
    # ------------------------------------------------------------------
    def detect_physical_outliers(self) -> None:
        """绝对物理边界越界 -> flag_physical。"""
        assert self.df is not None
        self.df["flag_physical"] = False
        self.physical_events = []

        for short_name, (lo, hi) in PHYSICAL_RANGES.items():
            col = self._resolve_col(short_name)
            if col is None:
                self.logger.warning("物理范围列 [%s] 不存在，跳过。", short_name)
                continue
            s = pd.to_numeric(self.df[col], errors="coerce")
            below = s < lo if lo is not None else pd.Series(False, index=s.index)
            above = s > hi if hi is not None else pd.Series(False, index=s.index)
            # NaN 不判为越界
            below = below & s.notna()
            above = above & s.notna()
            n_below = int(below.sum())
            n_above = int(above.sum())
            anomaly = below | above
            if anomaly.any():
                self.df.loc[anomaly, "flag_physical"] = True
                first_t = self.df.loc[anomaly, self.time_col].iloc[0]
                last_t = self.df.loc[anomaly, self.time_col].iloc[-1]
            else:
                first_t = last_t = None
            self.physical_events.append({
                "column": col,
                "range": [lo, hi],
                "below_min": n_below,
                "above_max": n_above,
                "total": n_below + n_above,
                "first_anomaly_time": first_t,
                "last_anomaly_time": last_t,
            })
            if n_below or n_above:
                self.logger.info("物理越界 [%s]：低于下限 %d，高于上限 %d。", col, n_below, n_above)

        self.logger.info("物理越界标记：共 %d 条 (%.2f%%)。",
                         int(self.df["flag_physical"].sum()),
                         100.0 * float(self.df["flag_physical"].mean()))

    # ------------------------------------------------------------------
    # 10. 尖峰
    # ------------------------------------------------------------------
    def detect_sensor_spikes(self) -> None:
        """一阶差分 + Hampel/MAD 鲁棒尖峰检测（含双边恢复判断）。"""
        assert self.df is not None
        self.df["flag_spike"] = False
        self.spike_events = []

        sensor_cols = self._resolve_cols(SPIKE_SENSOR_COLUMNS)
        if not sensor_cols:
            self.logger.warning("尖峰检测：没有可用的传感器列，跳过。")
            return

        valid_1min_transition = self.df[self.time_col].diff().eq(pd.Timedelta(minutes=1))

        for col in sensor_cols:
            s = pd.to_numeric(self.df[col], errors="coerce")
            # 非连续一分钟的相邻行不能作为普通一阶差分。
            dx = s.diff().where(valid_1min_transition)

            med = dx.rolling(HAMPEL_WINDOW, center=True, min_periods=HAMPEL_WINDOW).median()
            residual = (dx - med).abs()
            mad = residual.rolling(HAMPEL_WINDOW, center=True, min_periods=HAMPEL_WINDOW).median()
            thr = HAMPEL_N_SIGMA * 1.4826 * mad

            # MAD=0 -> 阈值=0，会造成误报；要求 MAD>0 才判尖峰。
            big = (mad > 0) & (residual > thr) & dx.notna()

            # 双边恢复：两个差分均有效，确保 t[i-1], t[i], t[i+1] 连续一分钟。
            sign = np.sign(dx).fillna(0)
            opposite = sign != sign.shift(-1)
            spike = big & big.shift(-1, fill_value=False) & opposite

            if spike.any():
                spike_idx = self.df.index[spike]
                for i in spike_idx:
                    pos = self.df.index.get_loc(i)
                    value = s.iloc[pos]
                    prev_v = s.iloc[pos - 1] if pos - 1 >= 0 else np.nan
                    next_v = s.iloc[pos + 1] if pos + 1 < len(s) else np.nan
                    self.spike_events.append({
                        "variable": col,
                        "time": self.df.at[i, self.time_col],
                        "value": value,
                        "prev_value": prev_v,
                        "next_value": next_v,
                        "delta": float(dx.iloc[pos]) if not pd.isna(dx.iloc[pos]) else None,
                        "threshold": float(thr.iloc[pos]) if not pd.isna(thr.iloc[pos]) else None,
                    })
                self.df.loc[spike_idx, "flag_spike"] = True

        self.logger.info("尖峰标记：%d 个尖峰事件，共 %d 条 (%.2f%%)。",
                         len(self.spike_events),
                         int(self.df["flag_spike"].sum()),
                         100.0 * float(self.df["flag_spike"].mean()))

    # ------------------------------------------------------------------
    # 11. 缺失值处理
    # ------------------------------------------------------------------
    def handle_missing_values(self) -> None:
        """仅对显式配置的连续传感器插值，其余数值缺失均标记。"""
        assert self.df is not None
        self.df["flag_missing"] = False

        comm_cols = set(self._resolve_cols(COMM_STATUS_COLUMNS))
        flag_meta = set(self.flag_cols) | {"data_quality_bad", "operating_invalid", "bad_data"}

        # 全部为 NaN 的列（例如本机不存在的 4#/5# 送风机）不应让每行都标记 missing。
        all_na_cols = {c for c in self.df.columns if self.df[c].isna().all()}

        # 仅白名单中的连续传感器允许插值；阀门、设定值、控制输出等即使是 float 也不插值。
        interpolatable_cols = set(self._resolve_cols(INTERPOLATABLE_SENSOR_COLUMNS))
        no_interp_cols: List[str] = []
        for c in self.df.columns:
            if c == self.time_col or c in comm_cols or c in all_na_cols or c in flag_meta:
                continue
            if c not in interpolatable_cols and pd.api.types.is_numeric_dtype(self.df[c]):
                no_interp_cols.append(c)

        n_interp = 0
        for col in interpolatable_cols:
            s = self.df[col]
            mask = s.isna()
            if not mask.any():
                continue
            # 按真实连续 1 分钟区段分别插值，不允许跨时间缺口借用两侧数值。
            segment = (~self.df[self.time_col].diff().eq(pd.Timedelta(minutes=1))).cumsum()
            filled = s.copy()
            for _, positions in s.groupby(segment).groups.items():
                part = s.loc[positions]
                part_missing = part.isna()
                grp = (part_missing != part_missing.shift()).cumsum()
                run_len = part_missing.groupby(grp).transform("sum")
                long_gap = part_missing & (run_len > MAX_INTERPOLATION_GAP)
                part_filled = part.interpolate(
                    method="linear", limit=MAX_INTERPOLATION_GAP, limit_area="inside"
                )
                part_filled.loc[long_gap] = np.nan
                filled.loc[positions] = part_filled
            actually_filled = mask & filled.notna()
            remaining_missing = mask & filled.isna()
            self.df[col] = filled
            self.df.loc[remaining_missing, "flag_missing"] = True
            n_interp += int(actually_filled.sum())

        # 离散/整型/报警列：任何缺失都标记，禁止插值
        for col in no_interp_cols:
            missing = self.df[col].isna()
            if missing.any():
                self.df.loc[missing, "flag_missing"] = True

        self.logger.info("缺失处理（插值阶段）：实际填补 %d 个短缺失值；阶段性标记 %d 条 (%.2f%%)。",
                         n_interp,
                         int(self.df["flag_missing"].sum()),
                         100.0 * float(self.df["flag_missing"].mean()))

    def finalize_missing_flags(self) -> None:
        """最终 NaN 安全检查：重要数值列残余缺失不得无标记进入 clean。"""
        assert self.df is not None
        meta = set(self.flag_cols) | {"data_quality_bad", "operating_invalid", "bad_data"}
        for col in self.df.columns:
            if col == self.time_col or col in meta or not pd.api.types.is_numeric_dtype(self.df[col]):
                continue
            # 整列缺失通常表示本机不存在该设备，交由常量字段规则删除，不标坏全部行。
            if self.df[col].isna().all():
                continue
            remaining = self.df[col].isna()
            if remaining.any():
                self.df.loc[remaining, "flag_missing"] = True
        final_count = int(self.df["flag_missing"].sum())
        final_pct = 100.0 * final_count / len(self.df) if len(self.df) else 0.0
        self.logger.info("最终 NaN 安全检查：flag_missing 共 %d 条 (%.2f%%)。",
                         final_count, final_pct)

    # ------------------------------------------------------------------
    # 12. 常量 / 近常量
    # ------------------------------------------------------------------
    def analyze_constant_columns(self) -> None:
        """识别完全常量列与近常量列（仅报告，删除由配置决定）。"""
        assert self.df is not None
        constant_cols: List[str] = []
        near_constant_cols: List[Dict[str, Any]] = []

        # flag 列是标记元数据，不是数据特征，不参与常量分析
        exclude = set(self.flag_cols) | {"data_quality_bad", "operating_invalid", "bad_data"}

        for c in self.df.columns:
            if c == self.time_col or c in exclude:
                continue
            nunique = int(self.df[c].nunique(dropna=True))
            n_non_na = int(self.df[c].notna().sum())
            if nunique <= 1:
                dominant_value = None
                if n_non_na > 0:
                    vc = self.df[c].value_counts(dropna=True)
                    dominant_value = vc.index[0] if len(vc) else None
                constant_cols.append({
                    "column": c,
                    "unique_count": nunique,
                    "dominant_value": dominant_value,
                    "dominant_ratio": 1.0 if n_non_na > 0 else None,
                    "non_null_count": n_non_na,
                    "note": "完全常量" if n_non_na > 0 else "整列缺失（如本机不存在的设备）",
                    "recommended_action": (
                        "建议删除（完全常量，无信息量）" if n_non_na > 0
                        else "建议删除（整列缺失，本机可能无此设备）"
                    ),
                })
                continue
            # 近常量
            vc = self.df[c].value_counts(dropna=True, normalize=True)
            if len(vc) and vc.iloc[0] >= NEAR_CONSTANT_THRESHOLD:
                near_constant_cols.append({
                    "column": c,
                    "unique_count": nunique,
                    "dominant_value": vc.index[0],
                    "dominant_ratio": round(float(vc.iloc[0]), 6),
                    "recommended_action": "建议人工确认（近常量，可能为设定值/模式/开关量）",
                })

        self.constant_info = {
            "constant_columns": [x["column"] for x in constant_cols],
            "constant_columns_detail": constant_cols,
            "near_constant_columns": [x["column"] for x in near_constant_cols],
            "near_constant_columns_detail": near_constant_cols,
        }
        self.logger.info("常量分析：完全常量列 %d 个，近常量列 %d 个。",
                         len(constant_cols), len(near_constant_cols))

    # ------------------------------------------------------------------
    # 13. 汇总 bad_data
    # ------------------------------------------------------------------
    def build_bad_data_flag(self) -> None:
        """分别汇总数据质量问题与无效运行状态。"""
        assert self.df is not None
        self.df["data_quality_bad"] = self.df[
            ["flag_comm", "flag_freeze", "flag_physical", "flag_spike", "flag_missing"]
        ].fillna(False).astype(bool).any(axis=1)
        self.df["operating_invalid"] = self.df[
            ["flag_stop", "flag_alarm", "flag_startup"]
        ].fillna(False).astype(bool).any(axis=1)
        # 冻结数据属于明确的数据质量异常；保留异常标记用于审计，
        # flag_freeze=True 的记录不得进入最终模型训练使用的基础清洁数据。
        self.df["bad_data"] = self.df["data_quality_bad"] | self.df["operating_invalid"]
        self.logger.info("data_quality_bad：%d 条；operating_invalid：%d 条。",
                         int(self.df["data_quality_bad"].sum()),
                         int(self.df["operating_invalid"].sum()))
        self.logger.info("bad_data 汇总：%d 条 (%.2f%%)。",
                         int(self.df["bad_data"].sum()),
                         100.0 * float(self.df["bad_data"].mean()))

    # ------------------------------------------------------------------
    # 14. 报告
    # ------------------------------------------------------------------
    def build_report(self) -> Dict[str, Any]:
        """生成详细数据质量报告。"""
        assert self.df is not None
        n = len(self.df)

        flag_counts: Dict[str, int] = {}
        for f in self.flag_cols:
            flag_counts[f] = int(self.df[f].fillna(False).astype(bool).sum())

        bad_count = int(self.df["bad_data"].sum())
        quality_bad_count = int(self.df["data_quality_bad"].sum())
        operating_invalid_count = int(self.df["operating_invalid"].sum())
        clean_count = int((~self.df["bad_data"]).sum())

        # 两两组合（仅报告非零组合）
        combos: Dict[str, int] = {}
        flag_names = self.flag_cols
        for i in range(len(flag_names)):
            for j in range(i + 1, len(flag_names)):
                a, b = flag_names[i], flag_names[j]
                cnt = int((self.df[a] & self.df[b]).sum())
                if cnt > 0:
                    combos[f"{a}+{b}"] = cnt

        # 每个数值变量描述统计（排除 flag 元数据列）
        flag_meta = set(self.flag_cols) | {"data_quality_bad", "operating_invalid", "bad_data"}
        numeric_stats: Dict[str, Any] = {}
        for c in self.df.columns:
            if c == self.time_col or c in flag_meta:
                continue
            if not pd.api.types.is_numeric_dtype(self.df[c]):
                continue
            s = self.df[c]
            desc = s.describe()
            numeric_stats[c] = {
                "count": int(s.notna().sum()),
                "missing_count": int(s.isna().sum()),
                "missing_ratio": round(float(s.isna().mean()), 6),
                "min": float(desc["min"]) if "min" in desc else None,
                "max": float(desc["max"]) if "max" in desc else None,
                "mean": float(desc["mean"]) if "mean" in desc else None,
                "std": float(desc["std"]) if "std" in desc else None,
                "median": float(desc["50%"]) if "50%" in desc else None,
                "Q1": float(desc["25%"]) if "25%" in desc else None,
                "Q3": float(desc["75%"]) if "75%" in desc else None,
                "unique_count": int(s.nunique(dropna=True)),
            }

        # 数据类型统计（section 3：检查数据类型）
        dtype_counts: Dict[str, int] = {}
        for c in self.df.columns:
            dt = str(self.df[c].dtype)
            dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

        report = {
            "报告生成时间": datetime.now().isoformat(timespec="seconds"),
            "输入文件": INPUT_FILE,
            "基本信息": {
                "原始记录数量": n,
                "原始变量数量": getattr(self, "n_original_columns", len(self.df.columns)),
                "开始时间": self.time_stats.get("开始时间"),
                "结束时间": self.time_stats.get("结束时间"),
            },
            "时间轴质量": self.time_stats,
            "数据类型统计": dtype_counts,
            "异常标记统计": {
                "停机": {"flag": "flag_stop", "数量": flag_counts["flag_stop"], "比例": _safe_ratio(flag_counts["flag_stop"], n)},
                "启动过渡": {"flag": "flag_startup", "数量": flag_counts["flag_startup"], "比例": _safe_ratio(flag_counts["flag_startup"], n)},
                "报警": {"flag": "flag_alarm", "数量": flag_counts["flag_alarm"], "比例": _safe_ratio(flag_counts["flag_alarm"], n)},
                "通信异常": {"flag": "flag_comm", "数量": flag_counts["flag_comm"], "比例": _safe_ratio(flag_counts["flag_comm"], n)},
                "冻结": {"flag": "flag_freeze", "数量": flag_counts["flag_freeze"], "比例": _safe_ratio(flag_counts["flag_freeze"], n), "说明": "疑似冻结事件，作为数据质量异常从 clean 数据中删除"},
                "物理越界": {"flag": "flag_physical", "数量": flag_counts["flag_physical"], "比例": _safe_ratio(flag_counts["flag_physical"], n)},
                "尖峰": {"flag": "flag_spike", "数量": flag_counts["flag_spike"], "比例": _safe_ratio(flag_counts["flag_spike"], n)},
                "缺失": {"flag": "flag_missing", "数量": flag_counts["flag_missing"], "比例": _safe_ratio(flag_counts["flag_missing"], n)},
            },
            "data_quality_bad": {"数量": quality_bad_count, "比例": _safe_ratio(quality_bad_count, n)},
            "operating_invalid": {"数量": operating_invalid_count, "比例": _safe_ratio(operating_invalid_count, n)},
            "bad_data": {"数量": bad_count, "比例": _safe_ratio(bad_count, n)},
            "总bad_data数量": bad_count,
            "总bad_data比例": _safe_ratio(bad_count, n),
            "最终有效数据数量": clean_count,
            "数据保留率": _safe_ratio(clean_count, n),
            "两两组合统计": combos,
            "报警统计": self.alarm_stats,
            "通信异常统计": self.comm_stats,
            "冻结事件": self.freeze_events,
            "尖峰事件": self.spike_events,
            "物理越界事件": self.physical_events,
            "常量字段": {
                "constant_columns": self.constant_info.get("constant_columns", []),
                "near_constant_columns": self.constant_info.get("near_constant_columns", []),
                "constant_columns_detail": self.constant_info.get("constant_columns_detail", []),
                "near_constant_columns_detail": self.constant_info.get("near_constant_columns_detail", []),
            },
            "字段映射": self.field_mapping,
            "未映射字段": self.unmapped_columns,
            "数值变量统计": numeric_stats,
        }
        self.report = report
        return report

    # ------------------------------------------------------------------
    # 15. 保存
    # ------------------------------------------------------------------
    def save_results(self) -> None:
        """保存 flagged / clean / report 三个文件。"""
        assert self.df is not None

        flagged_path = Path(OUTPUT_FLAGGED)
        clean_path = Path(OUTPUT_CLEAN)
        report_path = Path(OUTPUT_REPORT)
        flagged_path.parent.mkdir(parents=True, exist_ok=True)
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)

        # flagged：原始有效字段 + 全部 flag + 三类汇总标记（不删除列，供审计）
        flagged_df = self.df.copy()
        flagged_df.to_csv(flagged_path, index=False, encoding="utf-8-sig")
        self.logger.info("已保存 flagged 数据（%d 行）：%s", len(flagged_df), flagged_path)

        # 冻结数据属于明确的数据质量异常，flag_freeze=True 的记录不得进入最终 clean 数据。
        clean_mask = ~self.df["data_quality_bad"] & ~self.df["operating_invalid"]
        clean_df = self.df.loc[clean_mask].copy()
        drop_cols: List[str] = []
        if DROP_CONSTANT_COLUMNS:
            drop_cols += self.constant_info.get("constant_columns", [])
        if DROP_NEAR_CONSTANT_COLUMNS:
            drop_cols += self.constant_info.get("near_constant_columns", [])
        drop_cols = [c for c in drop_cols if c in clean_df.columns]
        if drop_cols:
            self.logger.info("从 clean 数据中删除常量/近常量列 %d 个：%s", len(drop_cols), drop_cols)
            clean_df = clean_df.drop(columns=drop_cols)
        # 干净数据仍保留 flag 列便于下游追溯；也可按需移除（这里保留）。
        clean_df.to_csv(clean_path, index=False, encoding="utf-8-sig")
        self.logger.info("已保存基础清洁运行数据（%d 行）：%s；当前不代表已经达到稳态。",
                         len(clean_df), clean_path)

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(_jsonable(self.report), f, ensure_ascii=False, indent=2)
        self.logger.info("已保存质量报告：%s", report_path)

        self.clean_df = clean_df
        self.flagged_df = flagged_df
        self.dropped_columns = drop_cols

    # ------------------------------------------------------------------
    # 16. 控制台汇总
    # ------------------------------------------------------------------
    def print_summary(self) -> None:
        """打印清洗结果汇总。"""
        assert self.df is not None
        n = len(self.df)
        bad = int(self.df["bad_data"].sum())
        clean = int((~self.df["bad_data"]).sum())

        def line(name: str, flag: str) -> str:
            cnt = int(self.df[flag].sum())
            pct = 100.0 * cnt / n if n else 0.0
            return f"{name:<8} {cnt:>8}  ({pct:6.2f}%)"

        sep = "=" * 60
        self.logger.info("\n%s\n工业数据清洗完成\n%s", sep, sep)
        self.logger.info("原始记录数: %d", n)
        self.logger.info("")
        self.logger.info(line("停机数据", "flag_stop"))
        self.logger.info(line("启动过渡", "flag_startup"))
        self.logger.info(line("报警数据", "flag_alarm"))
        self.logger.info(line("通信异常", "flag_comm"))
        self.logger.info(line("冻结数据", "flag_freeze"))
        self.logger.info(line("物理异常", "flag_physical"))
        self.logger.info(line("尖峰异常", "flag_spike"))
        self.logger.info(line("缺失数据", "flag_missing"))
        self.logger.info("")
        self.logger.info("总异常数据:     %8d  (%6.2f%%)", bad, 100.0 * bad / n if n else 0.0)
        self.logger.info("")
        self.logger.info("最终有效数据:   %d", clean)
        self.logger.info("数据保留率:     %6.2f%%", 100.0 * clean / n if n else 0.0)
        self.logger.info("当前 clean 仅为基础清洁运行数据，不代表已完成稳态识别。")
        self.logger.info("")
        self.logger.info("输出文件:")
        self.logger.info("  %s", OUTPUT_FLAGGED)
        self.logger.info("  %s", OUTPUT_CLEAN)
        self.logger.info("  %s", OUTPUT_REPORT)
        self.logger.info("%s", sep)
        self.logger.info("注意：各 flag 可能存在重叠，各项数量之和不一定等于总异常数量。")

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        """执行完整清洗流程。"""
        self.df = self.load_data()
        self.time_stats = self.check_time_axis()
        self.analyze_fields()

        # 通信异常必须在无效值转 NaN 之前判断（否则 '--' 会丢失）
        self.detect_communication_faults()
        self.normalize_invalid_values()

        self.detect_stop_periods()
        self.detect_startup_transient()
        self.detect_alarm_periods()
        self.detect_sensor_freeze()
        self.detect_physical_outliers()
        self.detect_sensor_spikes()
        self.handle_missing_values()
        self.analyze_constant_columns()
        self.finalize_missing_flags()

        self.build_bad_data_flag()
        self.report = self.build_report()
        self.save_results()
        self.print_summary()
        return self.report


# ============================================================
# 入口
# ============================================================
def main() -> None:
    cleaner = IndustrialDataCleaner()
    try:
        cleaner.run()
    except Exception:
        cleaner.logger.exception("数据清洗失败，详见异常堆栈。")
        raise


if __name__ == "__main__":
    main()
