"""Train fraud detectors and keep the best one.

Compares three algorithms on the fraud sample:
    - Logistic Regression (balanced)
    - Random Forest (balanced subsample)
    - Histogram Gradient Boosting (balanced)

Accuracy is meaningless at 0.17% fraud, so models are ranked by
fraud-class F1. Saves the best pipeline to models/model.pkl.
"""

import sys
import time

import joblib
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import TARGET, build_preprocessor

MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, class_weight="balanced"
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    ),
    "grad_boosting": HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        class_weight="balanced",
        random_state=42,
    ),
}


def main():
    df = pd.read_csv("data/fraud_sample.csv")
    print(f"Rows: {len(df)} | frauds: {int(df[TARGET].sum())}")
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns=[TARGET]),
        df[TARGET],
        test_size=0.2,
        stratify=df[TARGET],
        random_state=42,
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    best_name, best_f1, best_pipe = None, 0.0, None
    for name, model in MODELS.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", model)])
        t0 = time.time()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        f1 = f1_score(y_test, pred, pos_label=1)
        auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
        print(f"{name:20s} fraud F1 = {f1:.4f}  ROC-AUC = {auc:.4f}  ({time.time() - t0:.1f}s)")
        if f1 > best_f1:
            best_name, best_f1, best_pipe = name, f1, pipe

    print(f"\nBest model: {best_name} (fraud F1 = {best_f1:.4f})")
    print(classification_report(y_test, best_pipe.predict(X_test)))
    joblib.dump({"pipeline": best_pipe}, "models/model.pkl")
    print("Saved to models/model.pkl")


if __name__ == "__main__":
    sys.exit(main())
