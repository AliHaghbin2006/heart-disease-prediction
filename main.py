"""اجرای کل پروژه از ابتدا تا انتها:  python main.py"""
import warnings
import matplotlib
matplotlib.use("Agg")          # نمودارها فقط ذخیره می‌شوند، پنجره باز نمی‌شود
warnings.filterwarnings("ignore")

from src.data_loader import load_data, check_quality, preprocess
from src.eda import run_eda
from src.data_prep import split_and_scale
from src.evaluation import Evaluator
from src.models import run_knn, run_svm, run_decision_tree, run_logistic_regression
from src.analysis import (compare_models, plot_roc, ten_fold_cv,
                          feature_importance, error_analysis)


def main():
    print("== 1. Load data ==")
    df = load_data()
    check_quality(df)
    df_text, df = preprocess(df)

    print("== 2. EDA ==")
    run_eda(df_text, df)

    print("== 3. Split & scale ==")
    X, X_train, X_test, X_train_s, X_test_s, y_train, y_test = split_and_scale(df)
    ev = Evaluator(X_test_s, y_test)

    print("== 4. Models ==")
    run_knn(X_train_s, y_train, ev)
    run_svm(X_train_s, y_train, ev)
    run_decision_tree(X_train_s, y_train, X.columns, ev)
    run_logistic_regression(X_train_s, y_train, ev)

    print("== 5. Compare & analyse ==")
    results_df = compare_models(ev)
    plot_roc(ev, y_test)
    ten_fold_cv(ev, X_train_s, y_train)
    feature_importance(ev, X)
    error_analysis(ev, results_df, X_test, X_test_s, y_test)


if __name__ == "__main__":
    main()
