"""Preprocessing for the credit-card fraud dataset.

V1..V28 are already PCA-scaled; only Time and Amount need scaling.
Class (0 = legit, 1 = fraud) is the target.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [f"V{i}" for i in range(1, 29)]
SCALE_COLS = ["Time", "Amount"]
TARGET = "Class"


def build_preprocessor():
    return ColumnTransformer(
        [("scale", StandardScaler(), SCALE_COLS)],
        remainder="passthrough",
    )
