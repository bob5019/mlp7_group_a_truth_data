import numpy as np
import pandas as pd

import steady_state_identifier as s


RUN = next(iter(s.RUNNING_RULES))


def frame(minutes):
    t0 = pd.Timestamp("2026-01-01")
    return pd.DataFrame({s.TIME_COL: [t0 + pd.Timedelta(minutes=x) for x in minutes], RUN: 1})


def test_large_gap_splits_segment_and_small_gap_does_not():
    # 两侧 ON 段均达到去抖最短时长；2 min 小缺口不断段，6 min 大缺口断段。
    df, _, _ = s.analyze_time_gaps(frame([0, 1, 3, 4, 10, 11, 12]))
    df = s.detect_running_state(df)
    df = s.debounce_running_state(df)
    df = s.assign_run_segments(df)
    assert df["run_segment_id"].astype(int).tolist() == [1, 1, 1, 1, 2, 2, 2]


def test_window_ratio_uses_theoretical_count_not_interpolation():
    old = s.STEADY_WINDOW_MIN
    try:
        s.STEADY_WINDOW_MIN = 5
        df, _, _ = s.analyze_time_gaps(frame([0, 1, 3, 4]))
        df = s.detect_running_state(df)
        df = s.debounce_running_state(df)
        df = s.assign_run_segments(df)
        df = s.calculate_window_valid_ratio(df)
        assert df.iloc[-1]["window_actual_count"] == 4
        assert np.isclose(df.iloc[-1]["window_valid_ratio"], .8)
    finally:
        s.STEADY_WINDOW_MIN = old


def test_unknown_thresholds_never_create_steady_rows():
    df = frame(range(40))
    df, _, _ = s.analyze_time_gaps(df)
    df = s.detect_running_state(df)
    df = s.debounce_running_state(df)
    df = s.assign_run_segments(df)
    df = s.mark_transition_periods(df)
    df["flag_window_valid"] = True
    for var in s.STEADY_VARS:
        for metric in ("rolling_std", "rolling_slope", "rolling_range"):
            df[f"{var}__{metric}"] = 0.0
    old = s.STEADY_THRESHOLDS
    try:
        s.STEADY_THRESHOLDS = {
            var: {"std_max": None, "slope_abs_max": None, "range_max": None}
            for var in s.STEADY_VARS
        }
        df, ready = s.detect_steady_state(df)
        df = s.confirm_continuous_steady(df, ready)
        assert not ready
        assert not df["flag_steady"].any()
    finally:
        s.STEADY_THRESHOLDS = old
