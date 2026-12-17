"""Central configuration: paths, seeds and experiment constants.

Every experiment imports its settings from here so that one change (e.g. the
number of CV repeats) propagates everywhere and all runs share random_state=42.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "NEV_fault_dataset.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"
FINAL_MODEL_PATH = RESULTS_DIR / "final_model.joblib"
CONSOLE_LOG_PATH = RESULTS_DIR / "run_all_output.txt"
TREE_C_PATH = RESULTS_DIR / "final_model_tree.c"
TREE_PY_PATH = RESULTS_DIR / "final_model_tree.py"
C_BENCH_SRC = ROOT / "src" / "c" / "bench_tree.c"

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
LABEL_COL = "Fault Label"
CLASS_NAMES = ["Normal", "Motor", "Inverter", "Battery"]  # index = label value
NORMAL_LABEL = 0
FEATURES = [
    "Voltage (V)",
    "Current (A)",
    "Motor Speed (RPM)",
    "Temperature (°C)",
    "Vibration (g)",
    "Ambient Temp (°C)",
    "Humidity (%)",
]
# Short names for figure axes.
SHORT = {
    "Voltage (V)": "Voltage",
    "Current (A)": "Current",
    "Motor Speed (RPM)": "Motor speed",
    "Temperature (°C)": "Temperature",
    "Vibration (g)": "Vibration",
    "Ambient Temp (°C)": "Ambient temp.",
    "Humidity (%)": "Humidity",
}
# Phase 1 showed these two carry no information about the label.
NON_INFORMATIVE = ["Ambient Temp (°C)", "Humidity (%)"]
INFORMATIVE = [f for f in FEATURES if f not in NON_INFORMATIVE]

# ---------------------------------------------------------------------------
# Evaluation protocol
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
CV_REPEATS = 3
TUNING_ITER = 40
TUNING_FOLDS = 5

# Cost measurement
LATENCY_CALLS = 1000      # single-sample predict() calls that are timed
LATENCY_WARMUP = 100      # untimed calls before timing starts
TRAIN_TIME_RUNS = 5       # training time = median of this many fits
THROUGHPUT_RUNS = 5       # batch throughput = median of this many full-batch predicts

# Robustness
NOISE_SIGMAS = [0.0, 0.02, 0.05, 0.1, 0.2]
NOISE_SEEDS = 10
LC_FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00]
LC_SEEDS = 5
PERM_REPEATS = 10

# Noise-augmented training (experiment 9)
# Lower y-limit of the Pareto plots (fig05/fig06); configurations below it are counted in the caption.
PARETO_Y_MIN = 0.96

AUG_SIGMAS = [0.02, 0.05]
AUG_COPIES = 2

# Compact-model grids
RF_GRID_TREES = [1, 5, 10, 25, 50, 100, 200]
RF_GRID_DEPTH = [3, 5, 8, 12, None]
XGB_GRID_TREES = [10, 25, 50, 100, 200]
XGB_GRID_DEPTH = [2, 3, 4, 6]

# ---------------------------------------------------------------------------
# Final-model selection rule (fixed before looking at any test-set number)
# ---------------------------------------------------------------------------
# 1. Eligible: CV macro F1 not significantly different from the best CV model
#    (Nadeau-Bengio corrected resampled t-test, two-sided p >= ALPHA) AND
#    CV fault recall >= MIN_FAULT_RECALL.
# 2. Among eligible models pick the lowest median single-sample latency.
#    Latencies within LATENCY_TIE_TOL (relative) of the lowest count as a tie,
#    because timing jitter on this machine is of that order.
# 3. Ties are broken by model size (joblib bytes), then by CV macro F1 under
#    Gaussian noise sigma = 0.05 (computed on validation folds, not the test set).
SELECTION_ALPHA = 0.05
MIN_FAULT_RECALL = 0.999
LATENCY_TIE_TOL = 0.10
TIEBREAK_SIGMA = 0.05
