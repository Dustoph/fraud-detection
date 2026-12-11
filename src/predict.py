"""Score a single transaction for fraud from a JSON feature file.

Usage:
    python src/predict.py ../examples/fraud.json
"""

import json
import sys

import joblib
import pandas as pd

from preprocess import TARGET


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    bundle = joblib.load("models/model.pkl")
    pipe = bundle["pipeline"]
    with open(sys.argv[1]) as fh:
        features = json.load(fh)
    features.pop(TARGET, None)
    txn = pd.DataFrame([features])
    proba = pipe.predict_proba(txn)[0][1]
    print(f"Fraud probability : {proba:.4f}")
    print(f"Verdict           : {'FRAUD' if proba >= 0.5 else 'LEGIT'}")


if __name__ == "__main__":
    main()
