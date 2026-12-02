"""ارزیابی مدل‌ها روی داده‌ی test و ذخیره‌ی نتایج."""
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay)

from .config import RESULTS_DIR


def cv_f1(model, X_train_s, y_train, cv=5):
    """میانگین F1 در cross-validation."""
    return cross_val_score(model, X_train_s, y_train, cv=cv, scoring="f1").mean()


class Evaluator:
    """نتایج همه‌ی مدل‌ها را جمع می‌کند تا بعداً مقایسه شوند."""

    def __init__(self, X_test_s, y_test):
        self.X_test_s = X_test_s
        self.y_test = y_test
        self.models = {}
        self.probs = {}
        self.rows = []

    def evaluate(self, name, model):
        y_pred = model.predict(self.X_test_s)
        y_prob = model.predict_proba(self.X_test_s)[:, 1]
        tn, fp, fn, tp = confusion_matrix(self.y_test, y_pred).ravel()
        self.models[name] = model
        self.probs[name] = y_prob
        self.rows.append({
            "model": name,
            "accuracy": accuracy_score(self.y_test, y_pred),
            "precision": precision_score(self.y_test, y_pred),
            "recall": recall_score(self.y_test, y_pred),
            "f1": f1_score(self.y_test, y_pred),
            "auc": roc_auc_score(self.y_test, y_prob),
            "FN": fn,
            "FP": fp,
        })
        ConfusionMatrixDisplay.from_estimator(model, self.X_test_s, self.y_test, colorbar=False)
        plt.title(name)
        RESULTS_DIR.mkdir(exist_ok=True)
        plt.savefig(RESULTS_DIR / ("confusion_" + name.replace(" ", "_") + ".png"),
                    dpi=120, bbox_inches="tight")
        plt.close()
        print(name, "| accuracy:", round(accuracy_score(self.y_test, y_pred), 3),
              "| recall:", round(recall_score(self.y_test, y_pred), 3))
