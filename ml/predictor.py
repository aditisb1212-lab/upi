"""Unified AI/ML + Blockchain inference engine for UPI Transactions and Fake QR Code Alerts."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from blockchain.ledger import UPISecurityBlockchain, sha256_hex
from database.db_manager import DatabaseManager
from ml.qr_features import (
    BRAND_TOKENS,
    SUSPICIOUS_KEYWORDS,
    SUSPICIOUS_TLDS,
    URL_SHORTENERS,
    extract_qr_structural_features,
    parse_upi_uri,
)
from ml.train_qr_model import build_qr_feature_matrix, train_qr_model
from ml.train_transaction_model import MODELS_DIR, TRANSACTION_FEATURES, train_transaction_models


class FraudDetectionEngine:
    """Coordinates ML models, QR threat intelligence, DB logging, and Blockchain anchoring."""

    def __init__(
        self,
        blockchain: UPISecurityBlockchain | None = None,
        db: DatabaseManager | None = None,
    ) -> None:
        self.blockchain = blockchain or UPISecurityBlockchain()
        self.db = db or DatabaseManager()
        self._ensure_models_exist()
        self.tx_rf_model = joblib.load(MODELS_DIR / "transaction_rf_model.joblib")
        self.tx_iso_model = joblib.load(MODELS_DIR / "transaction_iso_model.joblib")
        qr_bundle = joblib.load(MODELS_DIR / "qr_scam_model.joblib")
        self.qr_vectorizer = qr_bundle["vectorizer"]
        self.qr_classifier = qr_bundle["classifier"]

    def _ensure_models_exist(self) -> None:
        if not (MODELS_DIR / "transaction_rf_model.joblib").exists() or not (
            MODELS_DIR / "transaction_iso_model.joblib"
        ).exists():
            train_transaction_models()
        if not (MODELS_DIR / "qr_scam_model.joblib").exists():
            train_qr_model()

    def get_model_metrics(self) -> dict[str, Any]:
        tx_metrics_path = MODELS_DIR / "transaction_metrics.json"
        qr_metrics_path = MODELS_DIR / "qr_metrics.json"
        return {
            "transaction_model": json.loads(tx_metrics_path.read_text(encoding="utf-8"))
            if tx_metrics_path.exists()
            else {},
            "qr_model": json.loads(qr_metrics_path.read_text(encoding="utf-8"))
            if qr_metrics_path.exists()
            else {},
        }

    def predict_transaction(self, tx_input: dict[str, Any], log_result: bool = True) -> dict[str, Any]:
        """Screen a UPI transaction in real time with Random Forest, Isolation Forest, and Blockchain."""
        row = {
            "amount": float(tx_input.get("amount", 0.0)),
            "location_mismatch": int(bool(tx_input.get("location_mismatch", 0))),
            "time_frequency": float(tx_input.get("time_frequency", 1.0)),
            "tx_hour": int(tx_input.get("tx_hour", 14)) % 24,
            "device_changed": int(bool(tx_input.get("device_changed", 0))),
            "failed_attempts": int(tx_input.get("failed_attempts", 0)),
            "account_age_days": int(tx_input.get("account_age_days", 365)),
            "merchant_risk_level": int(tx_input.get("merchant_risk_level", 1)),
        }
        vpa = str(tx_input.get("vpa", "")).strip().lower()
        tx_id = str(tx_input.get("tx_id") or f"TX-{uuid.uuid4().hex[:10].upper()}")

        df_in = pd.DataFrame([row], columns=TRANSACTION_FEATURES)
        rf_prob = float(self.tx_rf_model.predict_proba(df_in)[0, 1]) * 100.0

        iso_pred = int(self.tx_iso_model.predict(df_in)[0])  # -1 anomaly, 1 normal
        iso_raw_score = float(self.tx_iso_model.decision_function(df_in)[0])
        anomaly_risk = float(np.clip((0.15 - iso_raw_score) * 200.0, 0.0, 100.0))

        reasons: list[str] = []
        if row["amount"] >= 10000:
            reasons.append(f"High transaction amount (₹{row['amount']:,.2f})")
        if row["location_mismatch"] == 1:
            reasons.append("GPS/IP location mismatch detected from home profile")
        if row["time_frequency"] >= 5.0:
            reasons.append(f"Abnormal velocity burst ({row['time_frequency']:.1f} tx/hr)")
        if row["tx_hour"] <= 5 or row["tx_hour"] >= 23:
            reasons.append(f"High-risk late-night transaction hour ({row['tx_hour']:02d}:00)")
        if row["device_changed"] == 1:
            reasons.append("Unrecognized / newly switched mobile device")
        if row["failed_attempts"] >= 2:
            reasons.append(f"Multiple failed UPI PIN/auth attempts ({row['failed_attempts']})")
        if row["account_age_days"] < 60:
            reasons.append(f"Newly created UPI account ({row['account_age_days']} days old)")
        if row["merchant_risk_level"] >= 3:
            reasons.append("Unverified or high-risk payee category")
        if iso_pred == -1:
            reasons.append("Zero-day behavioral outlier flagged by Isolation Forest")

        vpa_blacklist = self.blockchain.check_vpa_blacklist(vpa) if vpa else None
        combined_score = 0.82 * rf_prob + 0.18 * anomaly_risk
        if vpa_blacklist:
            combined_score = max(combined_score, 96.0)
            reasons.insert(
                0,
                f"Payee VPA '{vpa}' is BLACKLISTED on Blockchain (Block #{vpa_blacklist['block_index']}: {vpa_blacklist['reason']})",
            )

        risk_score = round(float(np.clip(combined_score, 0.0, 100.0)), 2)
        verdict = "FRAUDULENT" if (rf_prob >= 50.0 or risk_score >= 55.0 or vpa_blacklist) else "GENUINE"
        alert_level = "CRITICAL" if risk_score >= 80 else ("HIGH" if verdict == "FRAUDULENT" else "LOW")

        if not reasons:
            reasons.append("Transaction aligns with normal historical spending & behavioral patterns")

        block_info: dict[str, Any] | None = None
        if verdict == "FRAUDULENT" and log_result:
            block_info = self.blockchain.record_fraud_transaction(
                {
                    "tx_id": tx_id,
                    "amount": row["amount"],
                    "vpa": vpa or "n/a",
                    "risk_score": risk_score,
                    "verdict": verdict,
                    "reasons": reasons,
                }
            )

        result = {
            "tx_id": tx_id,
            "vpa": vpa or None,
            **row,
            "rf_probability": round(rf_prob, 2),
            "anomaly_score": round(anomaly_risk, 2),
            "zero_day_anomaly": iso_pred == -1,
            "risk_score": risk_score,
            "verdict": verdict,
            "alert_level": alert_level,
            "reasons": reasons,
            "blockchain_anchored": block_info is not None,
            "blockchain_block_index": block_info["index"] if block_info else None,
            "blockchain_hash": block_info["hash"] if block_info else None,
            "blockchain_vpa_hit": vpa_blacklist,
        }

        if log_result:
            self.db.log_transaction(result)
            if verdict == "FRAUDULENT":
                self.db.log_alert(
                    alert_source="TRANSACTION_ML",
                    reference_id=tx_id,
                    severity=alert_level,
                    title=f"Fraudulent UPI Transaction Blocked (₹{row['amount']:,.2f})",
                    details="; ".join(reasons[:3]),
                    blockchain_hash=result["blockchain_hash"],
                )

        return result

    def analyze_qr_payload(
        self,
        raw_payload: str,
        auto_blacklist: bool = True,
        log_result: bool = True,
    ) -> dict[str, Any]:
        """
        Analyze a scanned QR payload for fake/scam UPI fraud, phishing URLs,
        collect-request traps, brand spoofing, and blockchain attestation/blacklist status.
        """
        payload = (raw_payload or "").strip()
        if not payload:
            raise ValueError("QR payload is empty")

        scan_id = f"QR-{uuid.uuid4().hex[:10].upper()}"
        meta = parse_upi_uri(payload)
        lower = payload.lower()

        # 1. AI/ML QR Scam Classifier inference
        X_qr = build_qr_feature_matrix([payload], self.qr_vectorizer)
        ml_scam_prob = float(self.qr_classifier.predict_proba(X_qr)[0, 1]) * 100.0
        struct_vals = extract_qr_structural_features(payload)

        # 2. Blockchain Threat Intelligence & Merchant Attestation checks
        vpa_hit = self.blockchain.check_vpa_blacklist(meta["vpa"])
        hash_hit = self.blockchain.check_qr_hash_blacklist(payload)
        merchant_check = self.blockchain.verify_merchant_attestation(
            meta["vpa"], meta["payee_name"], meta["sign"]
        )

        reasons: list[str] = []
        heuristic_boost = 0.0

        if vpa_hit:
            heuristic_boost = max(heuristic_boost, 95.0)
            reasons.append(
                f"🚨 BLOCKCHAIN BLACKLIST HIT: VPA '{meta['vpa']}' flagged in Block #{vpa_hit['block_index']} ({vpa_hit['reason']})"
            )
        if hash_hit:
            heuristic_boost = max(heuristic_boost, 98.0)
            reasons.append(
                f"🚨 EXACT SCAM QR HASH MATCH on Blockchain (Block #{hash_hit['block_index']})"
            )
        if merchant_check.get("tamper_detected"):
            heuristic_boost = max(heuristic_boost, 94.0)
            reasons.append(
                f"🚨 QR TAMPERING / STICKER-SWAP DETECTED: Blockchain attestation expects merchant "
                f"'{merchant_check['expected_merchant_name']}', but QR claims '{meta['payee_name']}' or has invalid signature!"
            )

        if meta["is_http_url"]:
            heuristic_boost = max(heuristic_boost, 85.0)
            reasons.append("⚠️ Non-UPI HTTP/HTTPS URL disguised as a payment QR (Phishing risk)")
        if struct_vals[2] > 0:
            heuristic_boost = max(heuristic_boost, 92.0)
            reasons.append("🚨 Raw IP address URL detected — typical malware/APK drop link")
        if any(s in lower for s in URL_SHORTENERS):
            heuristic_boost = max(heuristic_boost, 82.0)
            reasons.append("⚠️ Obfuscated URL shortener found inside QR payload")
        if any(tld in lower for tld in SUSPICIOUS_TLDS):
            heuristic_boost = max(heuristic_boost, 86.0)
            reasons.append("⚠️ High-risk domain extension / .apk payload detected")

        matched_kws = [kw for kw in SUSPICIOUS_KEYWORDS if kw in lower]
        if matched_kws:
            heuristic_boost = max(heuristic_boost, min(45.0 + 14.0 * len(matched_kws), 92.0))
            reasons.append(
                f"⚠️ Social-engineering / collect-scam keywords detected: {', '.join(matched_kws[:5])}"
            )

        if struct_vals[11] > 0:
            heuristic_boost = max(heuristic_boost, 88.0)
            reasons.append(
                f"⚠️ Brand impersonation mismatch: Payee Name '{meta['payee_name']}' does not match VPA '{meta['vpa']}'"
            )

        if meta["is_upi_scheme"] and not meta["vpa"]:
            heuristic_boost = max(heuristic_boost, 80.0)
            reasons.append("⚠️ Malformed UPI QR: missing payee VPA ('pa' parameter)")

        if meta["is_upi_scheme"] and meta["amount"] and meta["amount"] >= 2000 and not meta["sign"] and not merchant_check.get("attested"):
            heuristic_boost = max(heuristic_boost, 60.0)
            reasons.append(
                f"⚠️ Unverified high pre-filled amount (₹{meta['amount']:,.2f}) without digital signature ('sign')"
            )

        if not meta["is_upi_scheme"] and not meta["is_http_url"]:
            heuristic_boost = max(heuristic_boost, 65.0)
            reasons.append("⚠️ Unrecognized non-UPI QR payload format")

        # Combine ML probability with Blockchain & Deep URI inspection
        if merchant_check.get("status") == "VERIFIED_MERCHANT" and not reasons:
            threat_score = round(min(ml_scam_prob * 0.25, 12.0), 2)
        else:
            threat_score = round(float(np.clip(max(ml_scam_prob, 0.55 * ml_scam_prob + 0.45 * heuristic_boost), 0.0, 100.0)), 2)

        if threat_score >= 65.0:
            verdict = "SCAM_QR"
            alert_level = "CRITICAL"
            alert_banner = "🚨 FAKE / SCAM QR CODE ALERT! Payment blocked — do NOT scan with your UPI app or enter your PIN."
        elif threat_score >= 35.0:
            verdict = "SUSPICIOUS_QR"
            alert_level = "WARNING"
            alert_banner = "⚠️ SUSPICIOUS QR CODE: Verify payee identity carefully before paying."
        else:
            verdict = "SAFE_QR"
            alert_level = "SAFE"
            if merchant_check.get("status") == "VERIFIED_MERCHANT":
                alert_banner = f"✅ VERIFIED MERCHANT QR: Cryptographically attested on Blockchain ({merchant_check['expected_merchant_name']})."
                reasons.append(
                    f"✅ Blockchain Merchant Attestation Validated (Block #{merchant_check['block_index']})"
                )
            else:
                alert_banner = "✅ SAFE UPI QR CODE: No phishing, tampering, or scam patterns detected."
                reasons.append("✅ Passed AI/ML NLP + Structural QR Fraud Screening")

        blockchain_block_index = None
        blockchain_status = merchant_check.get("status", "UNREGISTERED_VPA")
        if vpa_hit or hash_hit:
            blockchain_status = "BLACKLISTED"
        elif verdict == "SCAM_QR" and auto_blacklist and log_result:
            # Automatically publish newly discovered scam QR to the decentralized blockchain registry
            blk = self.blockchain.blacklist_scam_qr(
                vpa=meta["vpa"] or "phishing-url",
                qr_payload=payload,
                reason=reasons[0] if reasons else "AI/ML Scam QR Detection",
                risk_score=threat_score,
                reported_by="AI-QR-Shield-Auto",
            )
            blockchain_block_index = blk["index"]
            blockchain_status = "NEWLY_BLACKLISTED_ON_CHAIN"

        result = {
            "scan_id": scan_id,
            "raw_payload": payload,
            "payload_hash": sha256_hex(payload),
            "parsed": meta,
            "vpa": meta["vpa"] or None,
            "payee_name": meta["payee_name"] or None,
            "amount": meta["amount"],
            "ml_scam_probability": round(ml_scam_prob, 2),
            "threat_score": threat_score,
            "verdict": verdict,
            "alert_level": alert_level,
            "alert_banner": alert_banner,
            "reasons": reasons,
            "blockchain_status": blockchain_status,
            "blockchain_block_index": blockchain_block_index
            or (vpa_hit["block_index"] if vpa_hit else merchant_check.get("block_index")),
            "merchant_attestation": merchant_check,
        }

        if log_result:
            self.db.log_qr_scan(result)
            if verdict in ("SCAM_QR", "SUSPICIOUS_QR"):
                self.db.log_alert(
                    alert_source="QR_SCANNER",
                    reference_id=scan_id,
                    severity=alert_level,
                    title=f"{verdict.replace('_', ' ')} Detected ({meta['vpa'] or meta['host'] or 'Unknown'})",
                    details="; ".join(reasons[:3]),
                    blockchain_hash=result["payload_hash"],
                )

        return result
