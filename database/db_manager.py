"""Unified database manager supporting MySQL (via env config) with seamless SQLite fallback."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parent / "upi_fraud.db"


class DatabaseManager:
    """Persists transaction screenings, QR scan alerts, and real-time security feed."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_SQLITE_PATH
        self._lock = threading.RLock()
        self.backend = "sqlite"
        self._mysql_config = self._read_mysql_config()
        if self._mysql_config:
            try:
                import mysql.connector  # type: ignore  # noqa: F401
                self.backend = "mysql"
            except ImportError:
                self.backend = "sqlite"
        self._init_schema()

    def _read_mysql_config(self) -> dict[str, Any] | None:
        if os.environ.get("USE_MYSQL", "0") != "1":
            return None
        return {
            "host": os.environ.get("MYSQL_HOST", "localhost"),
            "port": int(os.environ.get("MYSQL_PORT", "3306")),
            "user": os.environ.get("MYSQL_USER", "root"),
            "password": os.environ.get("MYSQL_PASSWORD", ""),
            "database": os.environ.get("MYSQL_DATABASE", "upi_fraud_shield"),
        }

    def _connect(self):
        if self.backend == "mysql" and self._mysql_config:
            import mysql.connector  # type: ignore
            return mysql.connector.connect(**self._mysql_config)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            if self.backend == "mysql":
                return  # Assume schema.sql applied on MySQL server
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS transactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        tx_id TEXT NOT NULL UNIQUE,
                        amount REAL NOT NULL,
                        location_mismatch INTEGER NOT NULL DEFAULT 0,
                        time_frequency REAL NOT NULL,
                        tx_hour INTEGER NOT NULL,
                        device_changed INTEGER NOT NULL DEFAULT 0,
                        failed_attempts INTEGER NOT NULL DEFAULT 0,
                        account_age_days INTEGER NOT NULL DEFAULT 365,
                        merchant_risk_level INTEGER NOT NULL DEFAULT 1,
                        vpa TEXT,
                        rf_probability REAL NOT NULL,
                        anomaly_score REAL NOT NULL,
                        risk_score REAL NOT NULL,
                        verdict TEXT NOT NULL,
                        reasons_json TEXT,
                        blockchain_block_index INTEGER,
                        blockchain_hash TEXT,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS qr_scans (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        scan_id TEXT NOT NULL UNIQUE,
                        raw_payload TEXT NOT NULL,
                        payload_hash TEXT NOT NULL,
                        vpa TEXT,
                        payee_name TEXT,
                        amount REAL,
                        threat_score REAL NOT NULL,
                        verdict TEXT NOT NULL,
                        alert_level TEXT NOT NULL,
                        reasons_json TEXT,
                        blockchain_status TEXT,
                        blockchain_block_index INTEGER,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS fraud_alerts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        alert_source TEXT NOT NULL,
                        reference_id TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        title TEXT NOT NULL,
                        details TEXT,
                        blockchain_hash TEXT,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _placeholder(self) -> str:
        return "%s" if self.backend == "mysql" else "?"

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def log_transaction(self, record: dict[str, Any]) -> None:
        p = self._placeholder()
        sql = (
            f"INSERT INTO transactions "
            f"(tx_id, amount, location_mismatch, time_frequency, tx_hour, device_changed, "
            f"failed_attempts, account_age_days, merchant_risk_level, vpa, rf_probability, "
            f"anomaly_score, risk_score, verdict, reasons_json, blockchain_block_index, blockchain_hash, created_at) "
            f"VALUES ({', '.join([p] * 18)})"
        )
        params = (
            record["tx_id"],
            float(record["amount"]),
            int(record["location_mismatch"]),
            float(record["time_frequency"]),
            int(record["tx_hour"]),
            int(record["device_changed"]),
            int(record["failed_attempts"]),
            int(record["account_age_days"]),
            int(record["merchant_risk_level"]),
            record.get("vpa", ""),
            float(record["rf_probability"]),
            float(record["anomaly_score"]),
            float(record["risk_score"]),
            record["verdict"],
            json.dumps(record.get("reasons", [])),
            record.get("blockchain_block_index"),
            record.get("blockchain_hash"),
            self._now(),
        )
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(sql, params)
                conn.commit()
            finally:
                conn.close()

    def log_qr_scan(self, record: dict[str, Any]) -> None:
        p = self._placeholder()
        sql = (
            f"INSERT INTO qr_scans "
            f"(scan_id, raw_payload, payload_hash, vpa, payee_name, amount, threat_score, "
            f"verdict, alert_level, reasons_json, blockchain_status, blockchain_block_index, created_at) "
            f"VALUES ({', '.join([p] * 13)})"
        )
        params = (
            record["scan_id"],
            record["raw_payload"],
            record["payload_hash"],
            record.get("vpa"),
            record.get("payee_name"),
            record.get("amount"),
            float(record["threat_score"]),
            record["verdict"],
            record["alert_level"],
            json.dumps(record.get("reasons", [])),
            record.get("blockchain_status"),
            record.get("blockchain_block_index"),
            self._now(),
        )
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(sql, params)
                conn.commit()
            finally:
                conn.close()

    def log_alert(
        self,
        alert_source: str,
        reference_id: str,
        severity: str,
        title: str,
        details: str,
        blockchain_hash: str | None = None,
    ) -> None:
        p = self._placeholder()
        sql = (
            f"INSERT INTO fraud_alerts "
            f"(alert_source, reference_id, severity, title, details, blockchain_hash, created_at) "
            f"VALUES ({', '.join([p] * 7)})"
        )
        params = (alert_source, reference_id, severity, title, details, blockchain_hash, self._now())
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(sql, params)
                conn.commit()
            finally:
                conn.close()

    def _fetch_all(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if self.backend == "mysql":
                    cur = conn.cursor(dictionary=True)
                else:
                    cur = conn.cursor()
                cur.execute(query, params)
                rows = cur.fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def get_recent_transactions(self, limit: int = 50) -> list[dict[str, Any]]:
        p = self._placeholder()
        rows = self._fetch_all(f"SELECT * FROM transactions ORDER BY id DESC LIMIT {p}", (limit,))
        for r in rows:
            r["reasons"] = json.loads(r.get("reasons_json") or "[]")
        return rows

    def get_recent_qr_scans(self, limit: int = 50) -> list[dict[str, Any]]:
        p = self._placeholder()
        rows = self._fetch_all(f"SELECT * FROM qr_scans ORDER BY id DESC LIMIT {p}", (limit,))
        for r in rows:
            r["reasons"] = json.loads(r.get("reasons_json") or "[]")
        return rows

    def get_recent_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        p = self._placeholder()
        return self._fetch_all(f"SELECT * FROM fraud_alerts ORDER BY id DESC LIMIT {p}", (limit,))

    def get_dashboard_stats(self) -> dict[str, Any]:
        txs = self._fetch_all("SELECT verdict, amount FROM transactions")
        qrs = self._fetch_all("SELECT verdict, alert_level FROM qr_scans")
        alerts = self._fetch_all("SELECT severity FROM fraud_alerts")

        fraud_txs = [t for t in txs if t["verdict"] == "FRAUDULENT"]
        scam_qrs = [q for q in qrs if q["verdict"] in ("SCAM_QR", "SUSPICIOUS_QR")]
        return {
            "db_backend": self.backend,
            "total_transactions": len(txs),
            "fraud_transactions": len(fraud_txs),
            "genuine_transactions": len(txs) - len(fraud_txs),
            "blocked_amount_inr": round(sum(float(t["amount"]) for t in fraud_txs), 2),
            "total_qr_scans": len(qrs),
            "scam_qr_alerts": len(scam_qrs),
            "total_alerts": len(alerts),
        }
