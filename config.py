"""Central configuration for two independent supply-air MLP regressors."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
LOGS_DIR = ROOT_DIR / "logs"

RANDOM_SEED = 42
DTYPE = "float64"
DEVICE = "auto"
TRAIN_RATIO = 0.80
TEST_RATIO = 0.20
DROP_MISSING = False
DROP_DUPLICATES = False
DROP_OUT_OF_RANGE = False
FEATURE_RANGE = (-1.0, 1.0)

# Actual full names in the industrial source files.
COLUMN_PREFIX = "SDHU阴极搅拌L1-01-"
TEMPERATURE_INPUT_FEATURES = [
    COLUMN_PREFIX + "二次回风阀开度", COLUMN_PREFIX + "三级后水阀开度",
    COLUMN_PREFIX + "一次回风阀开度", COLUMN_PREFIX + "热水再热开度",
    COLUMN_PREFIX + "初效压差值", COLUMN_PREFIX + "中效压差值",
]
TEMPERATURE_TARGET = COLUMN_PREFIX + "送风温度"
TEMPERATURE_INPUT_DIM = 6
HUMIDITY_INPUT_FEATURES = [
    COLUMN_PREFIX + "再生排风温度", COLUMN_PREFIX + "再生热水开度",
    COLUMN_PREFIX + "再生蒸汽开度", COLUMN_PREFIX + "再生风温度",
    COLUMN_PREFIX + "中效压差值", COLUMN_PREFIX + "新风阀开度",
    COLUMN_PREFIX + "新风温度", COLUMN_PREFIX + "热水再热开度",
]
HUMIDITY_TARGET = COLUMN_PREFIX + "送风湿度"
HUMIDITY_INPUT_DIM = 8

HIDDEN_LAYERS = [30, 30]
OUTPUT_DIM = 1
HIDDEN_ACTIVATION = "tanh"
WEIGHT_INIT = "xavier_uniform"
BIAS_INIT = 0.0

MODEL_SPECS = {
    "temperature": {
        "display_name": "Temperature Model", "input_features": TEMPERATURE_INPUT_FEATURES,
        "target": TEMPERATURE_TARGET, "input_dim": TEMPERATURE_INPUT_DIM,
        "output_column": "Predicted Supply Air Temperature",
    },
    "humidity": {
        "display_name": "Humidity Model", "input_features": HUMIDITY_INPUT_FEATURES,
        "target": HUMIDITY_TARGET, "input_dim": HUMIDITY_INPUT_DIM,
        "output_column": "Predicted Supply Air Humidity",
    },
}

# With no validation split, early stopping, scheduling, and stage selection use training loss.
ADAM_LEARNING_RATE = 1e-3
ADAM_EPOCHS = 2000
BATCH_SIZE = 256
ADAM_WEIGHT_DECAY = 0.0
EARLY_STOPPING_PATIENCE = 150
MIN_DELTA = 1e-8
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 50
LR_SCHEDULER_MIN_LR = 1e-7
LBFGS_LEARNING_RATE = 0.5
LBFGS_MAX_ITER = 500
LBFGS_HISTORY_SIZE = 100
LBFGS_TOLERANCE_GRAD = 1e-9
LBFGS_TOLERANCE_CHANGE = 1e-12
LBFGS_LINE_SEARCH_FN = "strong_wolfe"
FIGURE_DPI = 300
FIGURE_FORMAT = "png"
