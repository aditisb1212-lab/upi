# 🛡️ AI-Powered UPI Fraud Detection, Fake QR Alert & Blockchain Shield

An end-to-end **AI/ML + Blockchain Cybersecurity System** for UPI digital payments.  
Built on the **Python · Scikit-Learn · Pandas · NumPy · Flask · Streamlit · SQLite/MySQL** stack, upgraded with **Fake/Scam QR Code Scanning & Instant Alerts**, **Zero-Day Anomaly Detection**, and an **Immutable SHA-256 Blockchain Ledger**.

---

## ✨ Key Capabilities

1. **AI/ML UPI Transaction Fraud Detection (`ml/train_transaction_model.py`)**
   - Handles severe class imbalance (`~5.5%` fraud rate) using **SMOTE** applied strictly on the training split.
   - **Random Forest Classifier** (primary) benchmarked against Gradient Boosting & Logistic Regression.
   - **Isolation Forest** unsupervised anomaly detector to catch unseen/zero-day fraud tactics.
   - **Explainable AI (XAI)** risk breakdown per transaction.

2. **Fake / Scam QR Code Scanner & Real-Time Alerts (`qr_engine/`, `ml/train_qr_model.py`)**
   - Scan QR codes via **Live Webcam**, **PNG/JPG Image Upload** (multi-pass OpenCV decoder), **Raw UPI URI Paste**, or **1-Click Sample Test QRs**.
   - **Hybrid NLP + Structural ML Classifier** (`TfidfVectorizer` character n-grams + 13 UPI URI security features + `RandomForestClassifier`).
   - Detects:
     - Fake Bank KYC / Refund / Cashback **Collect-Request Traps**
     - **Malicious Phishing / APK URLs** disguised as payment QRs
     - **QR Sticker-Swap / Brand Impersonation** attacks
     - **Blacklisted VPAs & Exact Scam QR Hashes** on Blockchain
   - Fires instant **CRITICAL / WARNING / SAFE** visual banners + Web Audio siren alerts in the web UI.

3. **Cryptographic Blockchain Security Layer (`blockchain/ledger.py`)**
   - **Immutable Fraud Audit Trail**: Every flagged fraudulent transaction is mined into a SHA-256 Proof-of-Work block.
   - **Decentralized Scam QR / Blacklisted VPA Threat Registry**: Shared tamper-proof blacklist checked on every transaction and QR scan.
   - **Verified Merchant QR Attestation**: HMAC-SHA256 merchant signatures anchored on-chain to catch sticker-swap QR tampering.
   - **Interactive Tamper Detection Lab**: Simulate modifying a historical block and verify cryptographic chain validation catching the breach immediately.

4. **Database Persistence (`database/db_manager.py`, `database/schema.sql`)**
   - Works **out of the box with SQLite** (`database/upi_fraud.db`) and includes a full **MySQL schema** (`database/schema.sql`, enabled via `USE_MYSQL=1`).

---

## 🚀 Quick Start

```powershell
cd upi-fraud-detection

# 1. Install dependencies (already installed if using workspace Python)
pip install -r requirements.txt

# 2. Train ML models & generate sample QR images (auto-runs if missing)
python -m ml.train_transaction_model
python -m ml.train_qr_model
python -m qr_engine.generator

# 3. Run automated test suite
python -m pytest -v

# 4. Launch Flask API (port 5000) + Streamlit Dashboard (port 8501)
.\run_project.ps1
```

### URLs
- **Streamlit Interactive Dashboard**: `http://127.0.0.1:8501`
- **Flask Web Console (with Live Webcam QR Scanner) & REST API**: `http://127.0.0.1:5000`
