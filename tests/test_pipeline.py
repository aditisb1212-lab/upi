"""Comprehensive test suite for AI/ML models, Fake QR detection, Blockchain integrity, and Flask API."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from blockchain.ledger import UPISecurityBlockchain, compute_merchant_signature
from database.db_manager import DatabaseManager
from ml.predictor import FraudDetectionEngine
from qr_engine.generator import generate_qr_png_bytes
from qr_engine.scanner import decode_qr_image_bytes


@pytest.fixture()
def isolated_engine(tmp_path: Path) -> FraudDetectionEngine:
    chain = UPISecurityBlockchain(chain_path=tmp_path / "test_chain.json")
    db = DatabaseManager(db_path=tmp_path / "test_db.sqlite")
    return FraudDetectionEngine(blockchain=chain, db=db)


def test_blockchain_integrity_and_tamper_detection(tmp_path: Path) -> None:
    chain = UPISecurityBlockchain(chain_path=tmp_path / "chain.json")
    initial = chain.verify_chain()
    assert initial["valid"] is True
    assert initial["block_count"] >= 9

    reg = chain.register_verified_merchant("test.shop@icici", "Test Shop", "5411")
    att = chain.verify_merchant_attestation("test.shop@icici", "Test Shop", reg["signature"])
    assert att["status"] == "VERIFIED_MERCHANT"
    assert att["tamper_detected"] is False

    # Sticker-swap / name tampering
    tampered_att = chain.verify_merchant_attestation("test.shop@icici", "Fake Refund Desk", "bad_sig")
    assert tampered_att["status"] == "TAMPERED"
    assert tampered_att["tamper_detected"] is True

    # Mutate block #1 without re-mining
    tamper_res = chain.simulate_tamper(1)
    assert tamper_res["verification"]["valid"] is False
    assert len(tamper_res["verification"]["errors"]) >= 1

    # Reset restores clean valid chain
    chain.reset_chain()
    assert chain.verify_chain()["valid"] is True


def test_transaction_fraud_prediction_and_blockchain_anchor(isolated_engine: FraudDetectionEngine) -> None:
    genuine = isolated_engine.predict_transaction(
        {
            "amount": 450,
            "location_mismatch": 0,
            "time_frequency": 1.2,
            "tx_hour": 14,
            "device_changed": 0,
            "failed_attempts": 0,
            "account_age_days": 800,
            "merchant_risk_level": 1,
            "vpa": "dmart.retail@icici",
        }
    )
    assert genuine["verdict"] == "GENUINE"
    assert genuine["blockchain_anchored"] is False

    fraud = isolated_engine.predict_transaction(
        {
            "amount": 55000,
            "location_mismatch": 1,
            "time_frequency": 14.0,
            "tx_hour": 2,
            "device_changed": 1,
            "failed_attempts": 4,
            "account_age_days": 10,
            "merchant_risk_level": 3,
            "vpa": "kyc.update.sbi@ybl",
        }
    )
    assert fraud["verdict"] == "FRAUDULENT"
    assert fraud["risk_score"] >= 80.0
    assert fraud["blockchain_anchored"] is True
    assert fraud["blockchain_block_index"] is not None
    assert isolated_engine.blockchain.verify_chain()["valid"] is True


def test_qr_generation_decoding_and_scam_alerts(isolated_engine: FraudDetectionEngine) -> None:
    # 1. Verified merchant QR -> SAFE_QR
    sig = compute_merchant_signature("dmart.retail@icici", "DMart Supermarket")
    legit_uri = f"upi://pay?pa=dmart.retail@icici&pn=DMart+Supermarket&mc=5411&am=350&cu=INR&mode=02&sign={sig}"
    png_bytes = generate_qr_png_bytes(legit_uri)
    decoded = decode_qr_image_bytes(png_bytes)
    assert decoded["decoded"] is True
    assert decoded["primary_payload"] == legit_uri

    safe_res = isolated_engine.analyze_qr_payload(decoded["primary_payload"])
    assert safe_res["verdict"] == "SAFE_QR"
    assert safe_res["blockchain_status"] == "VERIFIED_MERCHANT"

    # 2. Phishing APK URL QR -> SCAM_QR
    phish_png = generate_qr_png_bytes("https://sbi-kyc-verify-now.xyz/claim.apk?id=101")
    phish_dec = decode_qr_image_bytes(phish_png)
    assert phish_dec["decoded"] is True
    scam_res = isolated_engine.analyze_qr_payload(phish_dec["primary_payload"])
    assert scam_res["verdict"] == "SCAM_QR"
    assert scam_res["alert_level"] == "CRITICAL"
    assert scam_res["threat_score"] >= 65.0

    # 3. Sticker-swap tampered merchant QR -> SCAM_QR
    tampered_uri = "upi://pay?pa=dmart.retail@icici&pn=DMart+Refund+Desk&am=4999&cu=INR&sign=bad000"
    tamper_res = isolated_engine.analyze_qr_payload(tampered_uri)
    assert tamper_res["verdict"] == "SCAM_QR"
    assert tamper_res["merchant_attestation"]["tamper_detected"] is True


def test_flask_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.app as app_module

    test_chain = UPISecurityBlockchain(chain_path=tmp_path / "api_chain.json")
    test_db = DatabaseManager(db_path=tmp_path / "api_db.sqlite")
    monkeypatch.setattr(app_module, "engine", FraudDetectionEngine(blockchain=test_chain, db=test_db))

    client = app_module.app.test_client()

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["blockchain_valid"] is True

    # Multipart PNG upload QR scan
    scam_png = generate_qr_png_bytes("upi://pay?pa=cashback.claim99@paytm&pn=Claim+Cashback&am=5000&cu=INR&tn=Receive+money")
    resp = client.post(
        "/api/scan-qr",
        data={"file": (io.BytesIO(scam_png), "scam.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["decoded"] is True
    assert body["verdict"] == "SCAM_QR"

    # Predict transaction
    tx_resp = client.post(
        "/api/predict",
        json={"amount": 32000, "location_mismatch": 1, "time_frequency": 9.5, "failed_attempts": 3},
    )
    assert tx_resp.status_code == 200
    assert tx_resp.get_json()["verdict"] == "FRAUDULENT"

    # Metrics endpoint
    m_resp = client.get("/api/metrics")
    assert m_resp.status_code == 200
    assert "transaction_model" in m_resp.get_json()
