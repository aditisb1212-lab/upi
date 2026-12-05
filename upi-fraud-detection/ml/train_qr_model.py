"""Train and evaluate the AI/ML Fake QR Code & UPI URI Scam Classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ml.dataset_generator import DATA_DIR, generate_qr_scam_dataset
from ml.qr_features import QR_STRUCTURAL_FEATURE_NAMES, extract_qr_structural_features

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def build_qr_feature_matrix(payloads: list[str], vectorizer: TfidfVectorizer) -> Any:
    """Combine char n-gram TF-IDF features with structural UPI URI security features."""
    tfidf_mat = vectorizer.transform(payloads)
    struct_mat = csr_matrix(np.array([extract_qr_structural_features(p) for p in payloads], dtype=float))
    return hstack([tfidf_mat, struct_mat])


def train_qr_model() -> dict[str, Any]:
    """Train Random Forest NLP+Structural classifier to detect fake/scam QR payloads."""
    csv_path = DATA_DIR / "qr_scam_dataset.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = generate_qr_scam_dataset(output_path=csv_path)

    payloads = df["qr_payload"].astype(str).tolist()
    y = df["is_scam"].values

    p_train, p_test, y_train, y_test = train_test_split(
        payloads, y, test_size=0.2, stratify=y, random_state=42
    )

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=900,
        lowercase=True,
    )
    tfidf_train = vectorizer.fit_transform(p_train)
    struct_train = csr_matrix(np.array([extract_qr_structural_features(p) for p in p_train], dtype=float))
    X_train = hstack([tfidf_train, struct_train])

    X_test = build_qr_feature_matrix(p_test, vectorizer)

    clf = RandomForestClassifier(
        n_estimators=180,
        max_depth=16,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "dataset_rows": int(len(df)),
        "test_rows": int(len(p_test)),
        "scam_rate_percent": round(float(df["is_scam"].mean()) * 100, 2),
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)) * 100, 2),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)) * 100, 2),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "structural_features": QR_STRUCTURAL_FEATURE_NAMES,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "classifier": clf}, MODELS_DIR / "qr_scam_model.joblib")
    (MODELS_DIR / "qr_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    summary = train_qr_model()
    print(json.dumps(summary, indent=2))
