"""تنظیم و آموزش چهار مدل: KNN, SVM, Decision Tree, Logistic Regression."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

from .config import RANDOM_STATE, RESULTS_DIR
from .evaluation import cv_f1


def _save(name):
    RESULTS_DIR.mkdir(exist_ok=True)
    plt.savefig(RESULTS_DIR / name, dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------- KNN
def run_knn(X_train_s, y_train, ev):
    rows = []
    for k in range(1, 31):
        for w in ["uniform", "distance"]:
            for m in ["euclidean", "manhattan"]:
                model = KNeighborsClassifier(n_neighbors=k, weights=w, metric=m)
                cv = cv_f1(model, X_train_s, y_train)
                model.fit(X_train_s, y_train)
                train = f1_score(y_train, model.predict(X_train_s))
                rows.append({"k": k, "weights": w, "metric": m,
                             "train_f1": train, "cv_f1": cv})
    res = pd.DataFrame(rows)
    print(res.sort_values("cv_f1", ascending=False).head(10))

    plt.figure(figsize=(10, 5))
    for (w, m), g in res.groupby(["weights", "metric"]):
        plt.plot(g["k"], g["cv_f1"], marker="o", markersize=3, label=w + " / " + m)
    plt.xlabel("k"); plt.ylabel("CV F1"); plt.title("KNN: effect of k"); plt.legend()
    _save("knn_effect_of_k.png")

    g = res[(res["weights"] == "uniform") & (res["metric"] == "euclidean")]
    plt.plot(g["k"], g["train_f1"], label="train")
    plt.plot(g["k"], g["cv_f1"], label="cv")
    plt.xlabel("k"); plt.ylabel("F1"); plt.title("KNN: train vs cv"); plt.legend()
    _save("knn_train_vs_cv.png")

    best = res.sort_values("cv_f1", ascending=False).iloc[0]
    print(best)
    knn = KNeighborsClassifier(n_neighbors=int(best["k"]), weights=best["weights"],
                               metric=best["metric"])
    knn.fit(X_train_s, y_train)
    ev.evaluate("KNN", knn)


# ---------------------------------------------------------------- SVM
def run_svm(X_train_s, y_train, ev):
    rows = []
    for kernel in ["linear", "rbf", "poly", "sigmoid"]:
        for C in [0.01, 0.1, 1, 10, 100]:
            rows.append({"kernel": kernel, "C": C,
                         "cv_f1": cv_f1(SVC(kernel=kernel, C=C), X_train_s, y_train)})
    res = pd.DataFrame(rows)
    print(res.pivot(index="C", columns="kernel", values="cv_f1").round(3))

    plt.figure(figsize=(8, 5))
    for kernel, g in res.groupby("kernel"):
        plt.plot(g["C"], g["cv_f1"], marker="o", label=kernel)
    plt.xscale("log"); plt.xlabel("C"); plt.ylabel("CV F1"); plt.title("SVM: kernels"); plt.legend()
    _save("svm_kernels.png")

    gammas = [0.001, 0.01, 0.1, 1]
    Cs = [0.1, 1, 10, 100]
    grid = pd.DataFrame(index=Cs, columns=gammas, dtype=float)
    for C in Cs:
        for gamma in gammas:
            grid.loc[C, gamma] = cv_f1(SVC(kernel="rbf", C=C, gamma=gamma), X_train_s, y_train)

    plt.figure(figsize=(7, 5))
    sns.heatmap(grid, annot=True, fmt=".3f", cmap="viridis")
    plt.xlabel("gamma"); plt.ylabel("C"); plt.title("SVM rbf: CV F1")
    _save("svm_rbf_grid.png")

    best_C, best_gamma = grid.stack().idxmax()
    print("C =", best_C, "gamma =", best_gamma)
    svm = SVC(kernel="rbf", C=float(best_C), gamma=float(best_gamma),
              probability=True, random_state=RANDOM_STATE)
    svm.fit(X_train_s, y_train)
    ev.evaluate("SVM", svm)


# ------------------------------------------------------ Decision Tree
def run_decision_tree(X_train_s, y_train, feature_names, ev):
    rows = []
    for depth in range(1, 21):
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        cv = cv_f1(model, X_train_s, y_train)
        model.fit(X_train_s, y_train)
        train = f1_score(y_train, model.predict(X_train_s))
        rows.append({"max_depth": depth, "train_f1": train, "cv_f1": cv})
    depth_res = pd.DataFrame(rows)
    plt.plot(depth_res["max_depth"], depth_res["train_f1"], marker="o", label="train")
    plt.plot(depth_res["max_depth"], depth_res["cv_f1"], marker="o", label="cv")
    plt.xlabel("max_depth"); plt.ylabel("F1"); plt.title("Decision Tree: depth"); plt.legend()
    _save("dt_depth.png")

    rows = []
    for depth in [2, 3, 4, 5, 6, 8, 10, None]:
        for criterion in ["gini", "entropy"]:
            for leaf in [1, 2, 5, 10, 20, 30]:
                model = DecisionTreeClassifier(max_depth=depth, criterion=criterion,
                                               min_samples_leaf=leaf, random_state=RANDOM_STATE)
                rows.append({"max_depth": depth, "criterion": criterion,
                             "min_samples_leaf": leaf,
                             "cv_f1": cv_f1(model, X_train_s, y_train)})
    res = pd.DataFrame(rows)
    print(res.sort_values("cv_f1", ascending=False).head(10))

    best = res.sort_values("cv_f1", ascending=False).iloc[0]
    print(best)
    depth = None if pd.isnull(best["max_depth"]) else int(best["max_depth"])
    dt = DecisionTreeClassifier(max_depth=depth, criterion=best["criterion"],
                                min_samples_leaf=int(best["min_samples_leaf"]),
                                random_state=RANDOM_STATE)
    dt.fit(X_train_s, y_train)
    ev.evaluate("Decision Tree", dt)

    plt.figure(figsize=(18, 8))
    plot_tree(dt, feature_names=list(feature_names), class_names=["No", "Yes"],
              filled=True, max_depth=3, fontsize=8)
    _save("dt_tree.png")


# ------------------------------------------------ Logistic Regression
def run_logistic_regression(X_train_s, y_train, ev):
    rows = []
    for C in [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 100, 1000]:
        for penalty in ["l1", "l2"]:
            model = LogisticRegression(C=C, penalty=penalty, solver="liblinear")
            cv = cv_f1(model, X_train_s, y_train)
            model.fit(X_train_s, y_train)
            train = f1_score(y_train, model.predict(X_train_s))
            rows.append({"C": C, "penalty": penalty, "train_f1": train, "cv_f1": cv})
    res = pd.DataFrame(rows)
    print(res.sort_values("cv_f1", ascending=False).head(10))

    plt.figure(figsize=(8, 5))
    for penalty, g in res.groupby("penalty"):
        plt.plot(g["C"], g["cv_f1"], marker="o", label=penalty + " cv")
        plt.plot(g["C"], g["train_f1"], linestyle="--", label=penalty + " train")
    plt.xscale("log"); plt.xlabel("C"); plt.ylabel("F1")
    plt.title("Logistic Regression: C"); plt.legend()
    _save("lr_C.png")

    best = res.sort_values("cv_f1", ascending=False).iloc[0]
    print(best)
    lr = LogisticRegression(C=best["C"], penalty=best["penalty"], solver="liblinear")
    lr.fit(X_train_s, y_train)
    ev.evaluate("Logistic Regression", lr)
