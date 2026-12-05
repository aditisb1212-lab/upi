-- MySQL Schema for AI-Powered UPI Fraud Detection & Fake QR Shield
CREATE DATABASE IF NOT EXISTS upi_fraud_shield;
USE upi_fraud_shield;

CREATE TABLE IF NOT EXISTS transactions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    tx_id VARCHAR(64) NOT NULL UNIQUE,
    amount DOUBLE NOT NULL,
    location_mismatch TINYINT(1) NOT NULL DEFAULT 0,
    time_frequency DOUBLE NOT NULL,
    tx_hour INT NOT NULL,
    device_changed TINYINT(1) NOT NULL DEFAULT 0,
    failed_attempts INT NOT NULL DEFAULT 0,
    account_age_days INT NOT NULL DEFAULT 365,
    merchant_risk_level INT NOT NULL DEFAULT 1,
    vpa VARCHAR(160) DEFAULT NULL,
    rf_probability DOUBLE NOT NULL,
    anomaly_score DOUBLE NOT NULL,
    risk_score DOUBLE NOT NULL,
    verdict VARCHAR(32) NOT NULL,
    reasons_json TEXT,
    blockchain_block_index INT DEFAULT NULL,
    blockchain_hash VARCHAR(128) DEFAULT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS qr_scans (
    id INT AUTO_INCREMENT PRIMARY KEY,
    scan_id VARCHAR(64) NOT NULL UNIQUE,
    raw_payload TEXT NOT NULL,
    payload_hash VARCHAR(128) NOT NULL,
    vpa VARCHAR(160) DEFAULT NULL,
    payee_name VARCHAR(160) DEFAULT NULL,
    amount DOUBLE DEFAULT NULL,
    threat_score DOUBLE NOT NULL,
    verdict VARCHAR(32) NOT NULL,
    alert_level VARCHAR(16) NOT NULL,
    reasons_json TEXT,
    blockchain_status VARCHAR(64) DEFAULT NULL,
    blockchain_block_index INT DEFAULT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fraud_alerts (
    id INT AUTO_INCREMENT PRIMARY KEY,
    alert_source VARCHAR(32) NOT NULL,
    reference_id VARCHAR(64) NOT NULL,
    severity VARCHAR(16) NOT NULL,
    title VARCHAR(255) NOT NULL,
    details TEXT,
    blockchain_hash VARCHAR(128) DEFAULT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
