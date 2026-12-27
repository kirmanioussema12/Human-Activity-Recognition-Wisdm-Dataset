"""Shared configuration for the WISDM HAR modular pipeline."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = REPO_ROOT / "Data_WISDM" / "WISDM_cleaned.csv"
DEFAULT_RAW_DATA_PATH = REPO_ROOT / "Data_WISDM" / "WISDM.csv"
DEFAULT_EXISTING_MODEL = REPO_ROOT / "HAR.keras"

TIMESTEPS = 10
NUM_AXES = 3
FEATURE_COLUMNS = [
    f"{axis}{step}" for axis in ("X", "Y", "Z") for step in range(TIMESTEPS)
]
TIME_MAJOR_INDICES = [
    axis_index * TIMESTEPS + step
    for step in range(TIMESTEPS)
    for axis_index in range(NUM_AXES)
]

RANDOM_STATE = 42
N_SPLITS = 5
CLASS_NAMES = ["Downstairs", "Jogging", "Sitting", "Standing", "Upstairs", "Walking"]

# Experience 2
EXP2_AUGMENT_CLASSES = ["Downstairs", "Upstairs"]
EXP2_AUGMENT_FACTOR = 3
EXP2_EPOCHS = 150
EXP2_BATCH_SIZE = 64
EXP2_PATIENCE = 10

# Experience 3
EXP3_FIRST_AUGMENT_CLASSES = ["Downstairs", "Upstairs", "Standing"]
EXP3_FIRST_AUGMENT_FACTOR = 3
EXP3_EXTRA_SAMPLES = {
    "Jogging": 1200,
    "Walking": 1300,
    "Sitting": 2300,
    "Standing": 1900,
    "Downstairs": 500,
    "Upstairs": 400,
}
EXP3_EPOCHS = 100
EXP3_BATCH_SIZE = 64
EXP3_PATIENCE = 10

# Experience 1 SMOTE CV
EXP1_SMOTE_EPOCHS = 50
EXP1_SMOTE_BATCH_SIZE = 32
EXP1_SMOTE_PATIENCE = 5
EXP1_SMOTE_AUGMENT_FACTOR = 3

# Experience 1 simple CNN-LSTM holdout
EXP1_SIMPLE_EPOCHS = 30
EXP1_SIMPLE_BATCH_SIZE = 64
EXP1_SIMPLE_TEST_SIZE = 0.2

# Experience 1 CNN-BiLSTM holdout
EXP1_BILSTM_EPOCHS = 100
EXP1_BILSTM_BATCH_SIZE = 64
EXP1_BILSTM_TEST_SIZE = 0.2

# Experience 4
EXP4_EPOCHS = 100
EXP4_BATCH_SIZE = 32
EXP4_PATIENCE = 10

# Experience 5
EXP5_EPOCHS = 100
EXP5_BATCH_SIZE = 32
EXP5_PATIENCE = 10
EXP5_EXCLUDED_CLASSES = ["Walking", "Jogging", "Sitting", "Standing"]
EXP5_SHAP_BACKGROUND = 100
EXP5_SHAP_SAMPLES = 100

JITTER_SIGMA = 0.05
JITTER_SIGMA_SMALL = 0.01
TIME_WARP_SIGMA = 0.2

EXPERIENCE_CHOICES = [
    "inspect",
    "exp1-smote",
    "exp1-holdout",
    "exp2",
    "exp3",
    "exp4",
    "exp5",
    "evaluate-model",
]
