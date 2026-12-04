"""Compare models with cross-validation, evaluate on a held-out test set, save the best."""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import ROOT, load_clean_data
from src.features import build_vectorizer

SEED = 42
MODEL_PATH = ROOT / "models" / "spam_model.joblib"
REPORTS = ROOT / "reports"


def get_models() -> dict:
    return {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                random_state=SEED),
    }


def build_pipeline(model) -> Pipeline:
    return Pipeline([("tfidf", build_vectorizer()), ("model", model)])


def scores(pipe, x):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(x)[:, 1]
    return pipe.decision_function(x)


def train(df: pd.DataFrame, model_path=MODEL_PATH, reports=REPORTS) -> pd.DataFrame:
    reports.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    x_train, x_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows, fitted = [], {}
    for name, model in get_models().items():
        pipe = build_pipeline(model)
        cv_f1 = cross_val_score(pipe, x_train, y_train, cv=cv, scoring="f1").mean()
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        fitted[name] = pipe
        rows.append({"model": name, "cv_f1": cv_f1,
                     "accuracy": accuracy_score(y_test, pred),
                     "precision": precision_score(y_test, pred, zero_division=0),
                     "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred),
                     "roc_auc": roc_auc_score(y_test, scores(pipe, x_test))})

    # Selection uses cross-validation only, so the test set stays unbiased.
    results = pd.DataFrame(rows).sort_values("cv_f1", ascending=False).reset_index(drop=True)
    best_name = results.loc[0, "model"]
    best = fitted[best_name]
    results.to_csv(reports / "model_comparison.csv", index=False)

    ConfusionMatrixDisplay.from_estimator(best, x_test, y_test, display_labels=["ham", "spam"])
    plt.title(f"Confusion matrix: {best_name}")
    plt.tight_layout()
    plt.savefig(reports / "confusion_matrix.png", dpi=150)
    plt.close()

    _, ax = plt.subplots()
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, x_test, y_test, name=name, ax=ax)
    ax.set_title("ROC curves")
    plt.tight_layout()
    plt.savefig(reports / "roc_curves.png", dpi=150)
    plt.close()

    joblib.dump({"pipeline": best, "name": best_name}, model_path)
    print(results.round(4).to_string(index=False))
    print(f"\nBest model: {best_name}\nSaved to: {model_path}")
    return results


if __name__ == "__main__":
    train(load_clean_data())
