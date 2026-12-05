"""Train and evaluate the SMOTE-balanced Random Forest & Isolation Forest UPI Fraud Detection models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.dataset_generator import DATA_DIR, generate_upi_transaction_dataset

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

TRANSACTION_FEATURES = [
    "amount",
    "location_mismatch",
    "time_frequency",
    "tx_hour",
    "device_changed",
    "failed_attempts",
    "account_age_days",
    "merchant_risk_level",
]


def _evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)) * 100, 2),
        "confusion_matrix": cm,
    }


def train_transaction_models() -> dict[str, Any]:
    """Train SMOTE + RandomForest, benchmark models, and IsolationForest zero-day detector."""
    csv_path = DATA_DIR / "upi_transactions.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = generate_upi_transaction_dataset(output_path=csv_path)

    X = df[TRANSACTION_FEATURES]
    y = df["is_fraud"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    before_smote = {
        "genuine": int((y_train == 0).sum()),
        "fraud": int((y_train == 1).sum()),
    }

    # Apply SMOTE strictly on the training split to prevent validation data leakage
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    after_smote = {
        "genuine": int((y_train_bal == 0).sum()),
        "fraud": int((y_train_bal == 1).sum()),
    }

    # 1. Primary Classifier: Random Forest on SMOTE-balanced data
    rf_model = RandomForestClassifier(
        n_estimators=220,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train_bal, y_train_bal)
    rf_pred = rf_model.predict(X_test)
    rf_prob = rf_model.predict_proba(X_test)[:, 1]
    rf_metrics = _evaluate_binary(y_test, rf_pred, rf_prob)

    # 2. Benchmark: Gradient Boosting
    gb_model = GradientBoostingClassifier(random_state=42)
    gb_model.fit(X_train_bal, y_train_bal)
    gb_pred = gb_model.predict(X_test)
    gb_prob = gb_model.predict_proba(X_test)[:, 1]
    gb_metrics = _evaluate_binary(y_test, gb_pred, gb_prob)

    # 3. Benchmark: Logistic Regression
    lr_model = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
    )
    lr_model.fit(X_train_bal, y_train_bal)
    lr_pred = lr_model.predict(X_test)
    lr_prob = lr_model.predict_proba(X_test)[:, 1]
    lr_metrics = _evaluate_binary(y_test, lr_pred, lr_prob)

    # 4. Unsupervised Zero-Day Anomaly Detector (Isolation Forest on genuine baseline)
    X_genuine_train = X_train[y_train == 0]
    iso_model = IsolationForest(
        n_estimators=150,
        contamination=0.055,
        random_state=42,
        n_jobs=-1,
    )
    iso_model.fit(X_genuine_train)

    feature_importances = [
        {"feature": feat, "importance": round(float(imp), 4)}
        for feat, imp in sorted(
            zip(TRANSACTION_FEATURES, rf_model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_model, MODELS_DIR / "transaction_rf_model.joblib")
    joblib.dump(iso_model, MODELS_DIR / "transaction_iso_model.joblib")

    metrics_summary = {
        "dataset_rows": int(len(df)),
        "test_rows": int(len(X_test)),
        "fraud_rate_percent": round(float(df["is_fraud"].mean()) * 100, 2),
        "smote_distribution": {"before": before_smote, "after": after_smote},
        "primary_model": "Random Forest (SMOTE-Balanced)",
        "models": {
            "Random Forest (SMOTE)": rf_metrics,
            "Gradient Boosting (SMOTE)": gb_metrics,
            "Logistic Regression (SMOTE)": lr_metrics,
        },
        "feature_importances": feature_importances,
    }
    (MODELS_DIR / "transaction_metrics.json").write_text(
        json.dumps(metrics_summary, indent=2), encoding="utf-8"
    )
    return metrics_summary


if __name__ == "__main__":
    summary = train_transaction_models()
    print(json.dumps(summary, indent=2))
