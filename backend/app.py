"""Flask REST API & Interactive Web Portal for AI-Powered UPI Fraud Detection, Fake QR Alerts & Blockchain."""

from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

from ml.predictor import FraudDetectionEngine
from qr_engine.generator import SAMPLE_QR_DIR, generate_qr_png_bytes, generate_sample_qrs, get_sample_qr_catalog
from qr_engine.scanner import decode_qr_image_bytes

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))

# Ensure sample QR images exist on startup
if not SAMPLE_QR_DIR.exists() or not any(SAMPLE_QR_DIR.glob("*.png")):
    generate_sample_qrs()

engine = FraudDetectionEngine()


@app.route("/")
def index():
    """Serve the built-in interactive Web Console (includes live webcam QR scanner)."""
    return render_template("index.html")


@app.route("/download", methods=["GET"])
def download_project_zip():
    """Stream a clean ZIP archive of the complete project for one-click browser download."""
    skip_parts = {"__pycache__", ".pytest_cache", ".venv", "venv"}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(PROJECT_ROOT.rglob("*")):
            if p.is_file() and not any(part in skip_parts for part in p.parts) and p.suffix != ".pyc":
                zf.write(p, Path("upi-fraud-detection") / p.relative_to(PROJECT_ROOT))
    buf.seek(0)
    return send_file(
        buf,
        mimetype="application/zip",
        as_attachment=True,
        download_name="upi-fraud-detection.zip",
    )


@app.route("/api/health", methods=["GET"])
def health():
    chain_check = engine.blockchain.verify_chain()
    return jsonify(
        {
            "status": "ok",
            "service": "UPI Fraud & Fake QR Shield API",
            "db_backend": engine.db.backend,
            "blockchain_valid": chain_check["valid"],
            "blockchain_blocks": chain_check["block_count"],
        }
    )


@app.route("/api/stats", methods=["GET"])
def stats():
    db_stats = engine.db.get_dashboard_stats()
    chain_summary = engine.blockchain.verify_chain()
    return jsonify(
        {
            **db_stats,
            "blockchain_valid": chain_summary["valid"],
            "blockchain_blocks": chain_summary["block_count"],
        }
    )


@app.route("/api/metrics", methods=["GET"])
def model_metrics():
    return jsonify(engine.get_model_metrics())


@app.route("/api/predict", methods=["POST"])
def predict_transaction():
    data = request.get_json(silent=True) or {}
    required = ["amount", "location_mismatch", "time_frequency"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 400
    try:
        result = engine.predict_transaction(data, log_result=bool(data.get("log_result", True)))
        return jsonify(result)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/scan-qr", methods=["POST"])
def scan_qr():
    """
    Scan and analyze a QR code from:
      - multipart file upload (`file`)
      - JSON (`payload` string or `image_base64` string)
    """
    raw_payload: str | None = None
    decode_meta: dict[str, Any] = {"source": "text"}
    auto_blacklist = True

    if "file" in request.files:
        file_obj = request.files["file"]
        img_bytes = file_obj.read()
        decoded = decode_qr_image_bytes(img_bytes)
        if not decoded["decoded"]:
            return jsonify({"decoded": False, "error": decoded.get("error", "QR decode failed")}), 400
        raw_payload = decoded["primary_payload"]
        decode_meta = {"source": "image_upload", "method": decoded.get("method"), "all_payloads": decoded["payloads"]}
        auto_blacklist = request.form.get("auto_blacklist", "true").lower() != "false"
    else:
        data = request.get_json(silent=True) or {}
        auto_blacklist = bool(data.get("auto_blacklist", True))
        if data.get("image_base64"):
            b64_str = str(data["image_base64"]).split(",")[-1]
            try:
                img_bytes = base64.b64decode(b64_str)
            except Exception:
                return jsonify({"error": "Invalid base64 image payload"}), 400
            decoded = decode_qr_image_bytes(img_bytes)
            if not decoded["decoded"]:
                return jsonify({"decoded": False, "error": decoded.get("error", "QR decode failed")}), 400
            raw_payload = decoded["primary_payload"]
            decode_meta = {"source": "camera_or_base64", "method": decoded.get("method")}
        elif data.get("payload"):
            raw_payload = str(data["payload"])
        else:
            return jsonify({"error": "Provide a QR image file, image_base64, or payload text"}), 400

    try:
        analysis = engine.analyze_qr_payload(raw_payload or "", auto_blacklist=auto_blacklist)
        return jsonify({"decoded": True, "decode_meta": decode_meta, **analysis})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/sample-qrs", methods=["GET"])
def list_sample_qrs():
    return jsonify({"samples": get_sample_qr_catalog()})


@app.route("/api/sample-qrs/<path:filename>", methods=["GET"])
def serve_sample_qr(filename: str):
    return send_from_directory(str(SAMPLE_QR_DIR), filename)


@app.route("/api/generate-qr", methods=["POST"])
def generate_qr():
    data = request.get_json(silent=True) or {}
    payload = str(data.get("payload", "")).strip()
    if not payload:
        return jsonify({"error": "payload is required"}), 400
    png_bytes = generate_qr_png_bytes(payload)
    return jsonify(
        {
            "payload": payload,
            "image_base64": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
        }
    )


@app.route("/api/transactions", methods=["GET"])
def recent_transactions():
    limit = int(request.args.get("limit", 50))
    return jsonify({"transactions": engine.db.get_recent_transactions(limit=limit)})


@app.route("/api/qr-scans", methods=["GET"])
def recent_qr_scans():
    limit = int(request.args.get("limit", 50))
    return jsonify({"qr_scans": engine.db.get_recent_qr_scans(limit=limit)})


@app.route("/api/alerts", methods=["GET"])
def recent_alerts():
    limit = int(request.args.get("limit", 50))
    return jsonify({"alerts": engine.db.get_recent_alerts(limit=limit)})


@app.route("/api/blockchain", methods=["GET"])
def get_blockchain():
    return jsonify(engine.blockchain.get_summary())


@app.route("/api/blockchain/verify", methods=["GET"])
def verify_blockchain():
    return jsonify(engine.blockchain.verify_chain())


@app.route("/api/blockchain/blacklist", methods=["POST"])
def blacklist_vpa_qr():
    data = request.get_json(silent=True) or {}
    vpa = str(data.get("vpa", "")).strip()
    qr_payload = str(data.get("qr_payload", "")).strip() or f"upi://pay?pa={vpa}"
    reason = str(data.get("reason", "Manually reported scam VPA/QR")).strip()
    risk_score = float(data.get("risk_score", 95.0))
    if not vpa and not data.get("qr_payload"):
        return jsonify({"error": "vpa or qr_payload is required"}), 400
    block = engine.blockchain.blacklist_scam_qr(
        vpa=vpa or "reported-qr",
        qr_payload=qr_payload,
        reason=reason,
        risk_score=risk_score,
        reported_by="User-Community-Report",
    )
    engine.db.log_alert(
        alert_source="COMMUNITY_BLOCKCHAIN",
        reference_id=f"BLK-{block['index']}",
        severity="HIGH",
        title=f"Scam VPA Blacklisted On-Chain: {vpa or 'QR Hash'}",
        details=reason,
        blockchain_hash=block["hash"],
    )
    return jsonify({"status": "blacklisted", "block": block})


@app.route("/api/blockchain/register-merchant", methods=["POST"])
def register_merchant():
    data = request.get_json(silent=True) or {}
    vpa = str(data.get("vpa", "")).strip()
    merchant_name = str(data.get("merchant_name", "")).strip()
    mcc = str(data.get("mcc", "5999")).strip()
    if not vpa or not merchant_name:
        return jsonify({"error": "vpa and merchant_name are required"}), 400
    reg = engine.blockchain.register_verified_merchant(vpa=vpa, merchant_name=merchant_name, mcc=mcc)
    signed_uri = (
        f"upi://pay?pa={reg['vpa']}&pn={merchant_name.replace(' ', '+')}"
        f"&mc={mcc}&cu=INR&mode=02&sign={reg['signature']}"
    )
    png_bytes = generate_qr_png_bytes(signed_uri)
    return jsonify(
        {
            **reg,
            "signed_upi_uri": signed_uri,
            "qr_image_base64": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
        }
    )


@app.route("/api/blockchain/tamper-demo", methods=["POST"])
def tamper_demo():
    data = request.get_json(silent=True) or {}
    block_index = int(data.get("block_index", 1))
    try:
        res = engine.blockchain.simulate_tamper(block_index=block_index)
        return jsonify(res)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/blockchain/reset", methods=["POST"])
def reset_blockchain():
    return jsonify(engine.blockchain.reset_chain())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
