"""Regression tests for the independent temperature/humidity model contract."""
import unittest
import numpy as np
import pandas as pd
import torch

import config as cfg
from src.model import MLPRegressor
from src.preprocessing import extract_model_data, fit_scalers, split_indices


class DualMLPTests(unittest.TestCase):
    def test_architectures_and_output_shapes(self):
        for input_dim in (cfg.TEMPERATURE_INPUT_DIM, cfg.HUMIDITY_INPUT_DIM):
            model = MLPRegressor(input_dim, cfg.HIDDEN_LAYERS, cfg.OUTPUT_DIM,
                                 cfg.HIDDEN_ACTIVATION, cfg.WEIGHT_INIT,
                                 cfg.BIAS_INIT, cfg.DTYPE)
            self.assertEqual(tuple(model(torch.zeros(9, input_dim, dtype=torch.float64)).shape), (9, 1))
            self.assertEqual([type(layer).__name__ for layer in model.net],
                             ["Linear", "Tanh", "Linear", "Tanh", "Linear"])

    def test_shared_outer_split_and_independent_arrays(self):
        columns = list(dict.fromkeys(
            cfg.TEMPERATURE_INPUT_FEATURES + [cfg.TEMPERATURE_TARGET]
            + cfg.HUMIDITY_INPUT_FEATURES + [cfg.HUMIDITY_TARGET]))
        df = pd.DataFrame(np.arange(101 * len(columns)).reshape(101, -1), columns=columns)
        split = split_indices(df, cfg.TRAIN_RATIO, cfg.TEST_RATIO, cfg.RANDOM_SEED)
        self.assertFalse(set(split["idx_train"]) & set(split["idx_test"]))
        temperature = extract_model_data(df, cfg.TEMPERATURE_INPUT_FEATURES,
                                         cfg.TEMPERATURE_TARGET, **split)
        humidity = extract_model_data(df, cfg.HUMIDITY_INPUT_FEATURES,
                                      cfg.HUMIDITY_TARGET, **split)
        self.assertEqual(temperature["X_train"].shape[1], 6)
        self.assertEqual(humidity["X_train"].shape[1], 8)
        self.assertEqual(temperature["y_test"].shape[1], 1)
        self.assertEqual(humidity["y_test"].shape[1], 1)

    def test_duplicate_rows_never_cross_the_outer_split(self):
        df = pd.DataFrame({"x": [1, 1, 2, 2, 3, 4], "y": [5, 5, 6, 6, 7, 8]})
        split = split_indices(df, 0.8, 0.2, 42)
        train_rows = set(map(tuple, df.loc[split["idx_train"]].to_numpy()))
        test_rows = set(map(tuple, df.loc[split["idx_test"]].to_numpy()))
        self.assertFalse(train_rows & test_rows)

    def test_scalers_are_separate_and_fit_from_train_only(self):
        X_a, y_a = np.array([[0., 1.], [2., 3.]]), np.array([[10.], [20.]])
        X_b, y_b = np.array([[4., 5.], [6., 7.]]), np.array([[30.], [40.]])
        a_x, a_y = fit_scalers(X_a, y_a, cfg.FEATURE_RANGE)
        b_x, b_y = fit_scalers(X_b, y_b, cfg.FEATURE_RANGE)
        self.assertIsNot(a_x, b_x)
        self.assertIsNot(a_y, b_y)
        np.testing.assert_array_equal(a_x.data_min_, X_a.min(axis=0))
        np.testing.assert_array_equal(b_y.data_max_, y_b.max(axis=0))


if __name__ == "__main__":
    unittest.main()
