"""
Central configuration: file paths, the random seed and the feature list.

Keeping these in one place means the training script, the notebook and the
Streamlit app can never disagree about which columns the model uses.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (built relative to the project root, so the code works on any machine)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "student-por.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20   # 80% training data, 20% held-out test data
CV_FOLDS = 5       # 5-fold cross-validation

# ---------------------------------------------------------------------------
# Target and features
# ---------------------------------------------------------------------------
# G3 = final grade of the year, on the Portuguese 0-20 scale.
TARGET = "G3"

# Numeric features. Several are ordinal codes from the questionnaire
# (e.g. studytime 1-4); they are treated as numbers because their order matters.
NUMERIC_FEATURES = [
    "G1",         # first-period grade (0-20)       -> "previous marks"
    "G2",         # second-period grade (0-20)      -> "previous marks"
    "studytime",  # weekly study time, 1-4 band     -> "study hours"
    "absences",   # number of school absences       -> "attendance"
    "failures",   # number of past class failures (0-3, where 3 means 3+)
    "age",        # student age (15-22)
    "Medu",       # mother's education, 0 (none) to 4 (higher education)
    "goout",      # going out with friends, 1 (very low) to 5 (very high)
    "Dalc",       # workday alcohol consumption, 1 (very low) to 5 (very high)
]

# Binary yes/no features (one-hot encoded inside the pipeline).
CATEGORICAL_FEATURES = [
    "higher",     # wants to take higher education
    "schoolsup",  # receives extra educational support from school
    "internet",   # has internet access at home
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Weekly study-time bands as defined in the dataset documentation.
STUDYTIME_LABELS = {
    1: "Less than 2 hours",
    2: "2 to 5 hours",
    3: "5 to 10 hours",
    4: "More than 10 hours",
}

# Valid input ranges (taken from the dataset documentation). Used both for
# cleaning checks and for validating what a user types into the web app.
VALID_RANGES = {
    "G1": (0, 20),
    "G2": (0, 20),
    "studytime": (1, 4),
    "absences": (0, 93),
    "failures": (0, 3),
    "age": (15, 22),
    "Medu": (0, 4),
    "goout": (1, 5),
    "Dalc": (1, 5),
}
YES_NO = ("yes", "no")
