"""Central configuration. All paths are relative to the project root."""
import os
from pathlib import Path

try:  # optional: load a local .env file (never commit it)
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

DEFAULT_DATA_FILE = "WA_Fn-UseC_-HR-Employee-Attrition.csv"  # IBM HR Analytics (Kaggle)

MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR / "best_model.joblib"))
META_PATH = Path(os.getenv("META_PATH", MODELS_DIR / "metadata.json"))
METRICS_PATH = MODELS_DIR / "metrics.json"
SCORED_PATH = DATA_PROCESSED / "scored_employees.csv"

TARGET = "Attrition"
ID_COL = "EmployeeNumber"
# Constant / identifier columns in the IBM dataset: carry no predictive information.
DROP_COLS = ["EmployeeCount", "Over18", "StandardHours", ID_COL]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# The 12 fields the prediction system asks the user for.
KEY_INPUT_FIELDS = [
    "Age", "Department", "JobRole", "MonthlyIncome", "JobSatisfaction",
    "YearsAtCompany", "WorkLifeBalance", "OverTime", "JobInvolvement",
    "EnvironmentSatisfaction", "TotalWorkingYears", "YearsSinceLastPromotion",
]

# Business-impact scenario assumptions (EDITABLE - these are assumptions, not results).
REPLACEMENT_COST_PCT_OF_ANNUAL_SALARY = float(os.getenv("REPLACEMENT_COST_PCT", 0.5))
INTERVENTION_SUCCESS_RATE = float(os.getenv("INTERVENTION_SUCCESS_RATE", 0.2))


def find_dataset(path=None) -> Path:
    """Resolve the dataset: explicit path > $ATTRITION_DATA > default file > first CSV in data/raw."""
    candidates = [path, os.getenv("ATTRITION_DATA"), DATA_RAW / DEFAULT_DATA_FILE]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    csvs = sorted(DATA_RAW.glob("*.csv"))
    if csvs:
        return csvs[0]
    raise FileNotFoundError(
        f"Dataset not found. Download the IBM HR Analytics Employee Attrition CSV from Kaggle "
        f"and place it in '{DATA_RAW}' (expected name: {DEFAULT_DATA_FILE})."
    )
