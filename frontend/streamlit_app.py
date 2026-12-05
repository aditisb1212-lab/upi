"""Streamlit Interactive Dashboard sitting on top of the Flask AI/ML + Blockchain API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE = os.environ.get("UPI_API_URL", "http://127.0.0.1:5000").rstrip("/")
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_qrs"

st.set_page_config(
    page_title="UPI Fraud Shield · AI/ML & Fake QR Alert System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def api_get(path: str) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=8)
        if resp.ok:
            return resp.json()
        return None
    except requests.RequestException:
        return None


def api_post_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    resp = requests.post(f"{API_BASE}{path}", json=payload, timeout=12)
    data = resp.json()
    if not resp.ok:
        raise RuntimeError(data.get("error", f"API Error {resp.status_code}"))
    return data


def api_post_file(path: str, file_bytes: bytes, filename: str) -> dict[str, Any]:
    resp = requests.post(
        f"{API_BASE}{path}",
        files={"file": (filename, file_bytes, "image/png")},
        timeout=12,
    )
    data = resp.json()
    if not resp.ok:
        raise RuntimeError(data.get("error", f"API Error {resp.status_code}"))
    return data


def render_qr_result(res: dict[str, Any]) -> None:
    verdict = res.get("verdict", "UNKNOWN")
    threat = float(res.get("threat_score", 0.0))
    banner = res.get("alert_banner", "")

    if verdict == "SCAM_QR":
        st.error(f"### {banner}")
    elif verdict == "SUSPICIOUS_QR":
        st.warning(f"### {banner}")
    else:
        st.success(f"### {banner}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Verdict", verdict.replace("_", " "))
    c2.metric("Threat Score", f"{threat:.1f} / 100")
    c3.metric("ML Scam Prob.", f"{res.get('ml_scam_probability', 0):.1f}%")
    c4.metric("Blockchain Status", str(res.get("blockchain_status", "N/A")))

    st.progress(min(max(int(threat), 0), 100))

    parsed = res.get("parsed", {})
    with st.expander("🔍 Decoded QR & UPI Metadata", expanded=True):
        col_a, col_b = st.columns(2)
        col_a.write(f"**Payee VPA:** `{parsed.get('vpa') or 'None (Non-UPI / URL)'}`")
        col_a.write(f"**Payee Name:** {parsed.get('payee_name') or 'N/A'}")
        col_a.write(f"**Amount:** {'₹' + str(parsed['amount']) if parsed.get('amount') is not None else 'User-entered'}")
        col_b.write(f"**Scheme:** `{parsed.get('scheme', 'unknown')}`")
        col_b.write(f"**Digital Signature (`sign`):** `{parsed.get('sign') or 'Missing'}`")
        col_b.write(f"**Blockchain Block #:** {res.get('blockchain_block_index') or '—'}")
        st.code(res.get("raw_payload", ""), language="text")

    st.markdown("#### 🛡️ Alert & Detection Breakdown")
    for reason in res.get("reasons", []):
        st.write(f"- {reason}")


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("🛡️ UPI Fraud Shield")
    st.caption("AI/ML · Fake QR Scanner · Blockchain")

    health = api_get("/api/health")
    if health:
        st.success(f"Flask API Connected (`{API_BASE}`)")
        st.info(
            f"**DB Backend:** `{health.get('db_backend', 'sqlite').upper()}`\n\n"
            f"**Blockchain:** {'✅ Valid' if health.get('blockchain_valid') else '🚨 TAMPERED'} "
            f"({health.get('blockchain_blocks', 0)} blocks)"
        )
    else:
        st.error(
            f"Cannot reach Flask API at `{API_BASE}`.\n\n"
            "Start Flask first:\n`python -m backend.app`"
        )
        st.stop()

    page = st.radio(
        "Navigation",
        [
            "📷 Fake QR Scanner & Alerts",
            "💳 Transaction Fraud Screener",
            "⛓️ Blockchain Security Ledger",
            "📊 ML & SMOTE Analytics",
            "🚨 Live Alert Feed & History",
        ],
    )
    st.divider()
    st.link_button("⬇️ Download Project ZIP", f"{API_BASE}/download", use_container_width=True)

# Top KPI Strip
stats = api_get("/api/stats") or {}
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Transactions Screened", stats.get("total_transactions", 0))
k2.metric("Fraud Tx Blocked", stats.get("fraud_transactions", 0))
k3.metric("QR Codes Scanned", stats.get("total_qr_scans", 0))
k4.metric("Fake QR Alerts", stats.get("scam_qr_alerts", 0))
k5.metric("Blockchain Blocks", stats.get("blockchain_blocks", 0))
st.divider()

# ---------------- Page 1: Fake QR Code Scanner ----------------
if page == "📷 Fake QR Scanner & Alerts":
    st.subheader("📷 Fake / Scam QR Code Scanner & Real-Time Threat Alerts")
    st.write(
        "Scan any UPI QR code via **Camera**, **Image Upload**, **Raw URI**, or **1-Click Sample QRs**. "
        "Combines NLP + Structural ML classification with Blockchain Blacklist & Merchant Attestation."
    )

    tab_up, tab_cam, tab_txt, tab_samples = st.tabs(
        ["📁 Upload QR Image", "🎥 Camera Scan", "📝 Paste UPI URI / Payload", "🧪 Sample Scam & Legit QRs"]
    )

    with tab_up:
        uploaded = st.file_uploader("Upload a QR code image (PNG / JPG / WEBP)", type=["png", "jpg", "jpeg", "webp"])
        if uploaded is not None:
            col_img, col_res = st.columns([1, 2])
            col_img.image(uploaded, caption="Uploaded QR Code", width=260)
            if col_img.button("🔍 Scan Uploaded QR", type="primary", use_container_width=True):
                try:
                    res = api_post_file("/api/scan-qr", uploaded.getvalue(), uploaded.name)
                    with col_res:
                        render_qr_result(res)
                except Exception as exc:
                    st.error(f"Scan failed: {exc}")

    with tab_cam:
        cam_img = st.camera_input("Hold a UPI QR code in front of your webcam and capture")
        if cam_img is not None:
            try:
                res = api_post_file("/api/scan-qr", cam_img.getvalue(), "camera_qr.png")
                render_qr_result(res)
            except Exception as exc:
                st.error(f"Could not decode QR from camera frame: {exc}")

    with tab_txt:
        uri_input = st.text_area(
            "Enter UPI Payment URI or QR URL payload",
            value="upi://pay?pa=kyc.update.sbi@ybl&pn=SBI+KYC+Update&am=4999&cu=INR&tn=Urgent+KYC+Fee",
            height=90,
        )
        if st.button("🚨 Analyze QR Payload", type="primary"):
            try:
                res = api_post_json("/api/scan-qr", {"payload": uri_input})
                render_qr_result(res)
            except Exception as exc:
                st.error(str(exc))

    with tab_samples:
        st.caption("Click any sample QR code below to decode & analyze it through the live AI + Blockchain pipeline:")
        samples_resp = api_get("/api/sample-qrs") or {}
        samples = samples_resp.get("samples", [])
        cols = st.columns(3)
        selected_sample = None
        for idx, item in enumerate(samples):
            with cols[idx % 3]:
                img_path = SAMPLE_DIR / item["filename"]
                if img_path.exists():
                    st.image(str(img_path), width=170)
                st.markdown(f"**{item['title']}**")
                btn_type = "secondary" if item["category"] == "LEGITIMATE" else "primary"
                if st.button(f"Scan ({item['category']})", key=f"sample_{idx}", type=btn_type):
                    selected_sample = item
        if selected_sample:
            st.divider()
            img_path = SAMPLE_DIR / selected_sample["filename"]
            res = api_post_file("/api/scan-qr", img_path.read_bytes(), selected_sample["filename"])
            render_qr_result(res)

# ---------------- Page 2: Transaction Fraud Screener ----------------
elif page == "💳 Transaction Fraud Screener":
    st.subheader("💳 Real-Time UPI Transaction Fraud Screening")
    st.write("Powered by **SMOTE-Balanced Random Forest** + **Isolation Forest Zero-Day Anomaly Detector** + **Blockchain Audit Trail**.")

    preset_col1, preset_col2, _ = st.columns([1, 1, 3])
    if preset_col1.button("Load Genuine Preset"):
        st.session_state["tx_preset"] = {
            "amount": 640.0, "time_frequency": 1.2, "location_mismatch": 0, "tx_hour": 15,
            "device_changed": 0, "failed_attempts": 0, "account_age_days": 720, "merchant_risk_level": 1,
            "vpa": "dmart.retail@icici",
        }
    if preset_col2.button("Load Fraud Preset", type="primary"):
        st.session_state["tx_preset"] = {
            "amount": 48500.0, "time_frequency": 11.5, "location_mismatch": 1, "tx_hour": 2,
            "device_changed": 1, "failed_attempts": 4, "account_age_days": 14, "merchant_risk_level": 3,
            "vpa": "kyc.update.sbi@ybl",
        }

    p = st.session_state.get(
        "tx_preset",
        {
            "amount": 1250.0, "time_frequency": 1.5, "location_mismatch": 0, "tx_hour": 14,
            "device_changed": 0, "failed_attempts": 0, "account_age_days": 540, "merchant_risk_level": 1,
            "vpa": "",
        },
    )

    with st.form("tx_form"):
        c1, c2, c3, c4 = st.columns(4)
        amount = c1.number_input("Amount (INR ₹)", min_value=1.0, max_value=500000.0, value=float(p["amount"]))
        time_freq = c2.number_input("Time Frequency (tx/hr)", min_value=0.1, max_value=50.0, value=float(p["time_frequency"]))
        loc_mismatch = c3.selectbox("Location Mismatch", [0, 1], index=int(p["location_mismatch"]))
        tx_hour = c4.slider("Transaction Hour (0-23)", 0, 23, int(p["tx_hour"]))

        c5, c6, c7, c8 = st.columns(4)
        dev_changed = c5.selectbox("Device Changed", [0, 1], index=int(p["device_changed"]))
        failed_att = c6.number_input("Failed PIN Attempts", min_value=0, max_value=10, value=int(p["failed_attempts"]))
        acc_age = c7.number_input("Account Age (days)", min_value=1, max_value=4000, value=int(p["account_age_days"]))
        merch_risk = c8.selectbox("Merchant Risk Level (1=Low, 3=High)", [1, 2, 3], index=int(p["merchant_risk_level"]) - 1)

        vpa = st.text_input("Payee VPA (optional, checked on Blockchain Threat Registry)", value=str(p["vpa"]))
        submitted = st.form_submit_button("⚡ Screen Transaction Now", type="primary")

    if submitted:
        try:
            res = api_post_json(
                "/api/predict",
                {
                    "amount": amount,
                    "time_frequency": time_freq,
                    "location_mismatch": loc_mismatch,
                    "tx_hour": tx_hour,
                    "device_changed": dev_changed,
                    "failed_attempts": failed_att,
                    "account_age_days": acc_age,
                    "merchant_risk_level": merch_risk,
                    "vpa": vpa,
                },
            )
            if res["verdict"] == "FRAUDULENT":
                st.error(f"### 🚨 FRAUDULENT TRANSACTION FLAGGED (Risk Score: {res['risk_score']}/100)")
            else:
                st.success(f"### ✅ GENUINE TRANSACTION APPROVED (Risk Score: {res['risk_score']}/100)")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("RF Fraud Probability", f"{res['rf_probability']}%")
            m2.metric("Isolation Forest Anomaly", f"{res['anomaly_score']}%")
            m3.metric("Zero-Day Outlier", "Yes" if res["zero_day_anomaly"] else "No")
            m4.metric("Blockchain Block", f"#{res['blockchain_block_index']}" if res["blockchain_anchored"] else "Not Needed")

            if res["blockchain_anchored"]:
                st.info(f"⛓️ **Immutable Audit Block Committed:** `{res['blockchain_hash']}`")

            st.markdown("#### Explainable AI (XAI) Reasons")
            for r in res["reasons"]:
                st.write(f"- {r}")
        except Exception as exc:
            st.error(str(exc))

# ---------------- Page 3: Blockchain Security Ledger ----------------
elif page == "⛓️ Blockchain Security Ledger":
    st.subheader("⛓️ Blockchain Fraud Audit Trail, Scam QR Registry & Merchant Attestation")
    chain_data = api_get("/api/blockchain") or {}

    if chain_data.get("valid"):
        st.success(
            f"✅ Cryptographic Verification Passed · **{chain_data.get('block_count', 0)} Blocks** · "
            f"PoW Difficulty: {chain_data.get('difficulty', 2)}"
        )
    else:
        st.error("🚨 CHAIN INTEGRITY COMPROMISED! Tampering detected in blockchain blocks:")
        for err in chain_data.get("errors", []):
            st.write(f"- **Block #{err.get('block_index')}**: {err.get('error')}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### 🏪 Attest Verified Merchant QR On-Chain")
        with st.form("reg_merchant_form"):
            m_vpa = st.text_input("Merchant VPA", placeholder="freshmart.store@icici")
            m_name = st.text_input("Merchant Legal Name", placeholder="FreshMart Organics")
            m_mcc = st.text_input("MCC Code", value="5411")
            if st.form_submit_button("✅ Register & Generate Attested QR"):
                if m_vpa and m_name:
                    reg = api_post_json(
                        "/api/blockchain/register-merchant",
                        {"vpa": m_vpa, "merchant_name": m_name, "mcc": m_mcc},
                    )
                    st.success(f"Attested in Block #{reg['block']['index']}! Signature: `{reg['signature']}`")
                    st.image(reg["qr_image_base64"], width=180, caption="Cryptographically Attested Merchant QR")
                    st.code(reg["signed_upi_uri"])
                else:
                    st.warning("Provide both VPA and Merchant Name.")

    with col_right:
        st.markdown("#### 🚫 Report Scam VPA & 🧪 Tamper Detection Lab")
        with st.form("blacklist_form"):
            b_vpa = st.text_input("Scam VPA to Blacklist", placeholder="scam.refund99@ybl")
            b_reason = st.text_input("Reason", value="Fake refund / collect request scam")
            if st.form_submit_button("🚨 Commit to Decentralized Blacklist"):
                if b_vpa:
                    blk = api_post_json("/api/blockchain/blacklist", {"vpa": b_vpa, "reason": b_reason})
                    st.success(f"Committed in Block #{blk['block']['index']}")
                    st.rerun()

        t1, t2 = st.columns(2)
        if t1.button("🧪 Simulate Tamper on Block #1", type="primary", use_container_width=True):
            api_post_json("/api/blockchain/tamper-demo", {"block_index": 1})
            st.rerun()
        if t2.button("♻️ Reset Clean Chain", use_container_width=True):
            api_post_json("/api/blockchain/reset", {})
            st.rerun()

    st.markdown("#### 📜 Full Blockchain Explorer")
    blocks = chain_data.get("chain", [])
    if blocks:
        df_chain = pd.DataFrame(
            [
                {
                    "Index": b["index"],
                    "Event": b["event_type"],
                    "Timestamp": b["timestamp"],
                    "Nonce": b["nonce"],
                    "Prev Hash": b["previous_hash"][:16] + "...",
                    "Block Hash": b["hash"][:20] + "...",
                    "Payload": str(b["payload"])[:110],
                }
                for b in reversed(blocks)
            ]
        )
        st.dataframe(df_chain, use_container_width=True, hide_index=True)

# ---------------- Page 4: ML & SMOTE Analytics ----------------
elif page == "📊 ML & SMOTE Analytics":
    st.subheader("📊 Machine Learning Pipeline & SMOTE Validation Performance")
    metrics = api_get("/api/metrics") or {}
    tx_m = metrics.get("transaction_model", {})
    qr_m = metrics.get("qr_model", {})

    if tx_m:
        rf = tx_m.get("models", {}).get("Random Forest (SMOTE)", {})
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("RF Validation Accuracy", f"{rf.get('accuracy', 0)}%")
        c2.metric("Precision", f"{rf.get('precision', 0)}%")
        c3.metric("Recall (Fraud Caught)", f"{rf.get('recall', 0)}%")
        c4.metric("F1 Score", f"{rf.get('f1_score', 0)}%")
        c5.metric("ROC-AUC", f"{rf.get('roc_auc', 0)}%")

        col_smote, col_imp = st.columns(2)
        with col_smote:
            st.markdown("#### ⚖️ Class Imbalance Handling with SMOTE (Training Split)")
            sm = tx_m.get("smote_distribution", {})
            df_smote = pd.DataFrame(
                [
                    {"Stage": "Before SMOTE", "Class": "Genuine (0)", "Count": sm.get("before", {}).get("genuine", 0)},
                    {"Stage": "Before SMOTE", "Class": "Fraud (1)", "Count": sm.get("before", {}).get("fraud", 0)},
                    {"Stage": "After SMOTE", "Class": "Genuine (0)", "Count": sm.get("after", {}).get("genuine", 0)},
                    {"Stage": "After SMOTE", "Class": "Fraud (1)", "Count": sm.get("after", {}).get("fraud", 0)},
                ]
            )
            st.bar_chart(df_smote, x="Stage", y="Count", color="Class")

        with col_imp:
            st.markdown("#### 🌲 Random Forest Feature Importance")
            df_imp = pd.DataFrame(tx_m.get("feature_importances", []))
            if not df_imp.empty:
                st.bar_chart(df_imp.set_index("feature")["importance"])

        st.markdown("#### 🏆 Model Benchmark Comparison (Unseen Validation Set)")
        bench_rows = [
            {"Model": name, **{k: v for k, v in vals.items() if k != "confusion_matrix"}}
            for name, vals in tx_m.get("models", {}).items()
        ]
        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

    if qr_m:
        st.divider()
        st.subheader("📷 Fake QR / UPI URI ML Classifier Performance")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("QR Dataset Size", qr_m.get("dataset_rows", 0))
        q2.metric("QR Accuracy", f"{qr_m.get('accuracy', 0)}%")
        q3.metric("QR F1 Score", f"{qr_m.get('f1_score', 0)}%")
        q4.metric("QR ROC-AUC", f"{qr_m.get('roc_auc', 0)}%")

# ---------------- Page 5: Live Alert Feed & History ----------------
elif page == "🚨 Live Alert Feed & History":
    st.subheader("🚨 Live Fraud Alerts & Screening Audit History")
    alerts = (api_get("/api/alerts?limit=30") or {}).get("alerts", [])
    txs = (api_get("/api/transactions?limit=30") or {}).get("transactions", [])
    qrs = (api_get("/api/qr-scans?limit=30") or {}).get("qr_scans", [])

    t_alerts, t_tx, t_qr = st.tabs(["🚨 Security Alerts", "💳 Transaction Logs", "📷 QR Scan Logs"])
    with t_alerts:
        if alerts:
            st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)
        else:
            st.info("No fraud alerts recorded yet. Screen a fraudulent transaction or scan a scam QR to see live alerts!")
    with t_tx:
        if txs:
            st.dataframe(pd.DataFrame(txs)[["tx_id", "amount", "vpa", "risk_score", "verdict", "blockchain_block_index", "created_at"]], use_container_width=True, hide_index=True)
        else:
            st.info("No transactions screened yet.")
    with t_qr:
        if qrs:
            st.dataframe(pd.DataFrame(qrs)[["scan_id", "vpa", "payee_name", "amount", "threat_score", "verdict", "blockchain_status", "created_at"]], use_container_width=True, hide_index=True)
        else:
            st.info("No QR scans logged yet.")
