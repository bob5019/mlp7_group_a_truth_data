# -*- coding: utf-8 -*-
"""industrial_cleaner 的关键边界场景回归测试。"""

import logging
import unittest

import numpy as np
import pandas as pd

from src.industrial_cleaner import IndustrialDataCleaner, MAX_INTERPOLATION_GAP


class IndustrialCleanerTests(unittest.TestCase):
    def make_cleaner(self, df: pd.DataFrame) -> IndustrialDataCleaner:
        logger = logging.getLogger(f"industrial_cleaner_test_{id(df)}")
        logger.handlers = [logging.NullHandler()]
        cleaner = IndustrialDataCleaner(logger=logger)
        cleaner.df = df.copy()
        cleaner.time_col = "时间"
        cleaner.run_status_col = "机组运行信号"
        cleaner._columns = list(cleaner.df.columns)
        return cleaner

    @staticmethod
    def minute_times(n: int) -> pd.DatetimeIndex:
        return pd.date_range("2026-01-01 10:00", periods=n, freq="min")

    @staticmethod
    def initialize_other_flags(cleaner: IndustrialDataCleaner) -> None:
        for flag in cleaner.flag_cols:
            if flag not in cleaner.df:
                cleaner.df[flag] = False

    def test_1_first_row_already_running_is_not_startup(self) -> None:
        cleaner = self.make_cleaner(pd.DataFrame({
            "时间": self.minute_times(4),
            "机组运行信号": [1, 1, 1, 1],
        }))
        cleaner.detect_startup_transient()
        self.assertFalse(cleaner.df["flag_startup"].any())

    def test_2_real_zero_to_one_is_startup(self) -> None:
        cleaner = self.make_cleaner(pd.DataFrame({
            "时间": self.minute_times(5),
            "机组运行信号": [0, 0, 1, 1, 1],
        }))
        cleaner.detect_startup_transient()
        self.assertFalse(cleaner.df.loc[1, "flag_startup"])
        self.assertTrue(cleaner.df.loc[2, "flag_startup"])

    def test_3_time_gap_breaks_spike_and_freeze_detection(self) -> None:
        times = list(self.minute_times(4)) + list(
            pd.date_range("2026-01-01 10:35", periods=4, freq="min")
        )
        cleaner = self.make_cleaner(pd.DataFrame({
            "时间": times,
            "机组运行信号": 1,
            "新风温度": [20.0] * 4 + [100.0, 20.0, 20.0, 20.0],
        }))
        cleaner.detect_sensor_spikes()
        cleaner.detect_sensor_freeze()
        self.assertFalse(cleaner.df["flag_spike"].any())
        self.assertFalse(cleaner.df["flag_freeze"].any())

    def test_4_leading_short_missing_stays_missing_and_flagged(self) -> None:
        cleaner = self.make_cleaner(pd.DataFrame({
            "时间": self.minute_times(4),
            "机组运行信号": 1,
            "新风温度": [np.nan, 20.0, 21.0, 22.0],
        }))
        cleaner.handle_missing_values()
        self.assertTrue(pd.isna(cleaner.df.loc[0, "新风温度"]))
        self.assertTrue(cleaner.df.loc[0, "flag_missing"])

    def test_5_internal_short_missing_is_interpolated(self) -> None:
        cleaner = self.make_cleaner(pd.DataFrame({
            "时间": self.minute_times(3),
            "机组运行信号": 1,
            "新风温度": [20.0, np.nan, 22.0],
        }))
        cleaner.handle_missing_values()
        self.assertEqual(cleaner.df.loc[1, "新风温度"], 21.0)
        self.assertFalse(cleaner.df.loc[1, "flag_missing"])

    def test_6_long_missing_is_not_interpolated(self) -> None:
        gap = MAX_INTERPOLATION_GAP + 1
        cleaner = self.make_cleaner(pd.DataFrame({
            "时间": self.minute_times(gap + 2),
            "机组运行信号": 1,
            "新风温度": [20.0] + [np.nan] * gap + [24.0],
        }))
        cleaner.handle_missing_values()
        self.assertTrue(cleaner.df.loc[1:gap, "新风温度"].isna().all())
        self.assertTrue(cleaner.df.loc[1:gap, "flag_missing"].all())

    def test_7_valve_missing_is_not_interpolated(self) -> None:
        cleaner = self.make_cleaner(pd.DataFrame({
            "时间": self.minute_times(3),
            "机组运行信号": 1,
            "新风阀开度": [30.0, np.nan, 80.0],
        }))
        cleaner.handle_missing_values()
        self.assertTrue(pd.isna(cleaner.df.loc[1, "新风阀开度"]))
        self.assertTrue(cleaner.df.loc[1, "flag_missing"])

    def test_8_two_comm_faults_count_as_one_bad_row(self) -> None:
        cleaner = self.make_cleaner(pd.DataFrame({
            "时间": self.minute_times(2),
            "机组运行信号": 1,
            "通信状态": [0, 1],
            "采集状态": [0, 1],
        }))
        cleaner.detect_communication_faults()
        self.assertTrue(cleaner.df.loc[0, "flag_comm"])
        self.assertEqual(cleaner.comm_stats["总通信异常数量"], 1)

    def test_9_freeze_flag_enters_bad_data(self) -> None:
        cleaner = self.make_cleaner(pd.DataFrame({
            "时间": self.minute_times(7),
            "机组运行信号": 1,
            "新风温度": [20.0] * 7,
        }))
        cleaner.detect_sensor_freeze()
        self.initialize_other_flags(cleaner)
        cleaner.build_bad_data_flag()
        self.assertTrue(cleaner.df["flag_freeze"].any())
        freeze_rows = cleaner.df["flag_freeze"]
        self.assertTrue(cleaner.df.loc[freeze_rows, "data_quality_bad"].all())
        self.assertTrue(cleaner.df.loc[freeze_rows, "bad_data"].all())


if __name__ == "__main__":
    unittest.main()
