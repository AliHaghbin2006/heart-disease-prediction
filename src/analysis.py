"""مقایسه‌ی مدل‌ها، ROC، cross-validation، اهمیت ویژگی‌ها و تحلیل خطاها."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_score

from .config import RESULTS_DIR


def _save(name):
    RESULTS_DIR.mkdir(exist_ok=True)
    plt.savefig(RESULTS_DIR / name, dpi=120, bbox_inches="tight")
    plt.close()


def compare_models(ev):
    results_df = pd.DataFrame(ev.rows).set_index("model").round(3)
    print(results_df)
    results_df.to_csv(RESULTS_DIR / "model_comparison.csv")

    results_df[["accuracy", "precision", "recall", "f1", "auc"]].plot(kind="bar", figsize=(10, 5))
    plt.ylim(0.6, 1); plt.xticks(rotation=0); plt.title("Model comparison")
    _save("model_comparison.png")
    return results_df


def plot_roc(ev, y_test):
    plt.figure(figsize=(6, 5))
    for name, prob in ev.probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, label=name + " (AUC=" + str(round(roc_auc_score(y_test, prob), 3)) + ")")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC curve"); plt.legend()
    _save("roc_curve.png")


def ten_fold_cv(ev, X_train_s, y_train):
    scores = {}
    for name, model in ev.models.items():
        scores[name] = cross_val_score(model, X_train_s, y_train, cv=10, scoring="f1")
        print(name, round(scores[name].mean(), 3), "+-", round(scores[name].std(), 3))
    sns.boxplot(data=pd.DataFrame(scores))
    plt.ylabel("F1"); plt.title("10-fold cross validation"); plt.xticks(rotation=15)
    _save("cv_10fold.png")


def feature_importance(ev, X):
    lr_coef = pd.Series(ev.models["Logistic Regression"].coef_[0], index=X.columns).sort_values()
    dt_imp = pd.Series(ev.models["Decision Tree"].feature_importances_, index=X.columns).sort_values()
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1); lr_coef.plot(kind="barh"); plt.title("Logistic Regression coefficients")
    plt.subplot(1, 2, 2); dt_imp.plot(kind="barh"); plt.title("Decision Tree importance")
    plt.tight_layout()
    _save("feature_importance.png")


def error_analysis(ev, results_df, X_test, X_test_s, y_test):
    best_name = results_df["f1"].idxmax()
    print("best model:", best_name)
    y_pred = ev.models[best_name].predict(X_test_s)
    wrong = X_test.copy()
    wrong["real"] = y_test
    wrong["predicted"] = y_pred
    wrong = wrong[wrong["real"] != wrong["predicted"]]
    print(len(wrong), "of", len(X_test))
    print(wrong.head(10))

    cols = ["age", "glucose_mg_dl", "bmi", "physical_activity"]
    print(pd.DataFrame({"wrong": wrong[cols].mean(), "all test": X_test[cols].mean()}).round(2))
