"""نمودارهای تحلیل اکتشافی داده (EDA). همه‌ی نمودارها داخل پوشه‌ی results ذخیره می‌شوند."""
import matplotlib.pyplot as plt
import seaborn as sns

from .config import COLORS, NUM_COLS, CAT_COLS, RESULTS_DIR

sns.set_style("whitegrid")


def _save(name):
    RESULTS_DIR.mkdir(exist_ok=True)
    plt.savefig(RESULTS_DIR / name, dpi=120, bbox_inches="tight")
    plt.close()


def plot_class_balance(df_text):
    sns.countplot(x="disease", data=df_text, order=["No", "Yes"], palette=COLORS)
    plt.title("Number of patients")
    _save("01_class_balance.png")


def plot_histograms(df_text):
    plt.figure(figsize=(15, 8))
    for i, col in enumerate(NUM_COLS):
        plt.subplot(2, 4, i + 1)
        sns.histplot(data=df_text, x=col, hue="disease", kde=True, palette=COLORS)
        plt.title(col)
    plt.tight_layout()
    _save("02_histograms.png")


def plot_boxplots(df_text):
    plt.figure(figsize=(15, 8))
    for i, col in enumerate(NUM_COLS):
        plt.subplot(2, 4, i + 1)
        sns.boxplot(x="disease", y=col, data=df_text, order=["No", "Yes"], palette=COLORS)
        plt.title(col)
    plt.tight_layout()
    _save("03_boxplots.png")


def plot_categorical(df_text):
    plt.figure(figsize=(16, 7))
    for i, col in enumerate(CAT_COLS):
        plt.subplot(2, 3, i + 1)
        sns.countplot(x=col, hue="disease", data=df_text, palette=COLORS)
        plt.title(col)
    plt.tight_layout()
    _save("04_categorical.png")


def plot_scatters(df_text):
    pairs = [("age", "glucose_mg_dl"), ("age", "bmi"), ("glucose_mg_dl", "bmi"),
             ("age", "systolic_bp"), ("glucose_mg_dl", "cholesterol_mg_dl"),
             ("bmi", "systolic_bp")]
    plt.figure(figsize=(16, 9))
    for i, (a, b) in enumerate(pairs):
        plt.subplot(2, 3, i + 1)
        sns.scatterplot(data=df_text, x=a, y=b, hue="disease", palette=COLORS, alpha=0.6, s=25)
        plt.title(a + " vs " + b)
    plt.tight_layout()
    _save("05_scatters.png")

    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=df_text, x="age", y="glucose_mg_dl", hue="disease",
                    style="physical_activity", palette=COLORS, alpha=0.7, s=45)
    plt.title("Age vs glucose")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    _save("06_age_glucose_activity.png")


def plot_pairplot(df_text):
    important = ["age", "glucose_mg_dl", "bmi", "systolic_bp"]
    sns.pairplot(df_text[important + ["disease"]], hue="disease", palette=COLORS,
                 corner=True, plot_kws={"alpha": 0.5, "s": 20})
    _save("07_pairplot.png")


def plot_correlation(df):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation matrix")
    _save("08_correlation.png")
    print(df.corr()["disease"].sort_values())


def run_eda(df_text, df):
    plot_class_balance(df_text)
    print(df["disease"].value_counts())
    plot_histograms(df_text)
    plot_boxplots(df_text)
    plot_categorical(df_text)
    plot_scatters(df_text)
    plot_pairplot(df_text)
    plot_correlation(df)
