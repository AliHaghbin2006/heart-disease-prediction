"""تنظیمات ثابت پروژه (مسیرها، نام ستون‌ها، رنگ‌ها)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "disease_prediction.csv"
RESULTS_DIR = BASE_DIR / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.2

NUM_COLS = ["age", "glucose_mg_dl", "cholesterol_mg_dl", "systolic_bp",
            "diastolic_bp", "bmi", "heart_rate"]
CAT_COLS = ["gender", "smoking", "alcohol_consumption",
            "physical_activity", "family_history"]
TEXT_COLS = CAT_COLS + ["disease"]

ENCODING = {"Yes": 1, "No": 0, "Male": 1, "Female": 0,
            "Low": 0, "Medium": 1, "High": 2}

COLORS = {"No": "#2a9d8f", "Yes": "#e63946"}
