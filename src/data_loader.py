"""خواندن داده و پیش‌پردازش (حذف ستون id، تبدیل متن به عدد)."""
import pandas as pd

from .config import DATA_PATH, TEXT_COLS, ENCODING


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    print("shape:", df.shape)
    return df


def check_quality(df):
    """تعداد مقدار گمشده و ردیف تکراری و ردیف‌هایی که فشار خون‌شان غیرمنطقی است."""
    print("missing values:", df.isnull().sum().sum())
    print("duplicates:", df.duplicated().sum())
    print("systolic <= diastolic:", (df["systolic_bp"] <= df["diastolic_bp"]).sum())


def preprocess(df):
    """خروجی: (df_text با مقادیر متنی برای نمودارها, df عددی برای مدل‌ها)."""
    df = df.drop(columns="patient_id")
    df_text = df.copy()
    df = df.copy()
    for col in TEXT_COLS:
        df[col] = df[col].map(ENCODING).astype(int)
    return df_text, df
