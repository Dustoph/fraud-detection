# Intelligent Credit Card Fraud Detection Using Machine Learning

Flags fraudulent transactions from anonymized PCA features (V1–V28)
plus Time and Amount. Built on the public Credit Card Fraud Detection
dataset (284,807 transactions, 0.17% fraud).

## Results

Accuracy is meaningless at 0.17% fraud, so models are ranked by
fraud-class F1 on a 3,095-transaction held-out test set:

| Model | Fraud F1 | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.6641 | 0.9672 |
| **Random Forest** | **0.8889** | **0.9724** |
| Histogram Gradient Boosting | 0.8778 | 0.9514 |

Best model (Random Forest): fraud precision 1.00, fraud recall 0.80 —
it catches 4 out of 5 frauds with essentially no false alarms.

## Project structure

```
fraud-detection/
├── data/
│   └── fraud_sample.csv   # 15,473 transactions (all 473 frauds + 15k legit)
├── src/
│   ├── preprocess.py      # scales Time/Amount (V1–V28 already PCA-scaled)
│   ├── train.py           # trains LR / RF / HGB, saves best
│   └── predict.py         # single-transaction fraud scoring CLI
├── examples/
│   ├── fraud.json         # real fraud transaction
│   └── legit.json
├── notebooks/
│   └── fraud_detection_notebook.ipynb  # Kaggle-ready copy of this pipeline
└── models/                # created by train.py (model.pkl)
```

## Quickstart

```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py examples/fraud.json
```

## How it works

1. Time and Amount are standardized; the 28 PCA components pass through.
2. All three classifiers train class-weighted (fraud is 0.17% of data).
3. Models are compared on fraud F1; the best pipeline is saved to
   `models/model.pkl`. `predict.py` outputs a fraud probability plus a
   FRAUD/LEGIT verdict at 0.5 threshold.

## Kaggle notebook

`notebooks/fraud_detection_notebook.ipynb` is self-contained (downloads
the public CSV itself, needs no API keys). Upload via Kaggle → New
Notebook → Upload, then Run All.

## Dataset credit

Credit Card Fraud Detection (Kaggle, mlg-ulb): European cardholder
transactions over two days in September 2013. The CSV here keeps every
fraud plus a 15k legit subsample of the public 284k-row split.
