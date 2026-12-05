"""Cryptographic Blockchain Ledger for UPI Fraud Audit Trail, Scam QR Registry, and Merchant Attestation."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CHAIN_PATH = Path(__file__).resolve().parent / "chain_data.json"
AUTHORITY_SECRET = os.environ.get("UPI_BLOCKCHAIN_SECRET", "npci-upi-shield-authority-key-2026")
POW_DIFFICULTY = 2


def sha256_hex(data: str) -> str:
    """Compute SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    """Serialize object deterministically for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_merchant_signature(vpa: str, merchant_name: str) -> str:
    """Create a deterministic HMAC-SHA256 verification signature for a registered merchant."""
    message = f"{vpa.strip().lower()}|{merchant_name.strip().lower()}".encode("utf-8")
    return hmac.new(AUTHORITY_SECRET.encode("utf-8"), message, hashlib.sha256).hexdigest()[:24]


class Block:
    """Single immutable block in the UPI Security Blockchain."""

    def __init__(
        self,
        index: int,
        timestamp: str,
        event_type: str,
        payload: dict[str, Any],
        previous_hash: str,
        nonce: int = 0,
        block_hash: str | None = None,
    ) -> None:
        self.index = index
        self.timestamp = timestamp
        self.event_type = event_type
        self.payload = payload
        self.previous_hash = previous_hash
        self.nonce = nonce
        self.hash = block_hash or self.compute_hash()

    def compute_hash(self) -> str:
        """Recompute the SHA-256 hash of this block's header and payload."""
        body = {
            "index": self.index,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "payload": self.payload,
            "previous_hash": self.previous_hash,
            "nonce": self.nonce,
        }
        return sha256_hex(canonical_json(body))

    def mine(self, difficulty: int = POW_DIFFICULTY) -> str:
        """Perform lightweight Proof-of-Work until hash starts with `difficulty` zeros."""
        prefix = "0" * difficulty
        self.hash = self.compute_hash()
        while not self.hash.startswith(prefix):
            self.nonce += 1
            self.hash = self.compute_hash()
        return self.hash

    def to_dict(self) -> dict[str, Any]:
        """Convert block to serializable dictionary."""
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "payload": self.payload,
            "previous_hash": self.previous_hash,
            "nonce": self.nonce,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Block":
        """Reconstruct Block from dictionary."""
        return cls(
            index=int(data["index"]),
            timestamp=str(data["timestamp"]),
            event_type=str(data["event_type"]),
            payload=dict(data["payload"]),
            previous_hash=str(data["previous_hash"]),
            nonce=int(data.get("nonce", 0)),
            block_hash=str(data["hash"]),
        )


class UPISecurityBlockchain:
    """
    Permissioned Proof-of-Work Blockchain serving three roles in UPI Fraud Shield:
      1. Immutable Fraud & QR Alert Audit Trail (tamper-proof logging)
      2. Decentralized Scam QR / Blacklisted VPA Threat Registry
      3. Verified Merchant QR Cryptographic Attestation (prevents QR sticker tampering)
    """

    def __init__(self, chain_path: Path | str | None = None, difficulty: int = POW_DIFFICULTY) -> None:
        self.chain_path = Path(chain_path) if chain_path else DEFAULT_CHAIN_PATH
        self.difficulty = difficulty
        self._lock = threading.RLock()
        self.chain: list[Block] = []
        self._load_or_initialize()

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _load_or_initialize(self) -> None:
        with self._lock:
            if self.chain_path.exists():
                try:
                    raw = json.loads(self.chain_path.read_text(encoding="utf-8"))
                    self.chain = [Block.from_dict(item) for item in raw.get("chain", [])]
                    if self.chain:
                        return
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    pass
            self._initialize_seed_chain()

    def _save(self) -> None:
        self.chain_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "difficulty": self.difficulty,
            "chain": [block.to_dict() for block in self.chain],
        }
        self.chain_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _initialize_seed_chain(self) -> None:
        self.chain = []
        genesis = Block(
            index=0,
            timestamp=self._now_iso(),
            event_type="GENESIS",
            payload={
                "network": "UPI-Fraud-Shield-Chain",
                "consensus": "Authority-PoW",
                "version": "1.0.0",
                "description": "Immutable ledger for UPI fraud alerts, scam QR registry & merchant attestations",
            },
            previous_hash="0" * 64,
        )
        genesis.mine(self.difficulty)
        self.chain.append(genesis)

        seed_merchants = [
            ("dmart.retail@icici", "DMart Supermarket", "5411"),
            ("irctc.rail@sbi", "IRCTC Official", "4112"),
            ("apollo.pharma@hdfcbank", "Apollo Pharmacy", "5912"),
            ("chai.corner@okaxis", "Chai Corner Cafe", "5814"),
        ]
        for vpa, name, mcc in seed_merchants:
            self._append_block_unlocked(
                "MERCHANT_ATTESTATION",
                {
                    "vpa": vpa.lower(),
                    "merchant_name": name,
                    "mcc": mcc,
                    "signature": compute_merchant_signature(vpa, name),
                    "status": "VERIFIED",
                },
            )

        seed_scams = [
            ("kyc.update.sbi@ybl", "Fake Bank KYC Phishing VPA", 96),
            ("cashback.claim99@paytm", "Fake Cashback Collect-Request Scam", 94),
            ("lottery.prize.upi@okicici", "Lottery / Reward QR Scam", 98),
            ("rbi.refund.help@axl", "Impersonation Refund Fraud VPA", 97),
        ]
        for vpa, reason, risk in seed_scams:
            payload_uri = f"upi://pay?pa={vpa}&pn=Urgent+Refund&am=4999&cu=INR"
            self._append_block_unlocked(
                "FAKE_QR_BLACKLIST",
                {
                    "vpa": vpa.lower(),
                    "qr_hash": sha256_hex(payload_uri),
                    "reason": reason,
                    "risk_score": risk,
                    "reported_by": "Threat-Intel-Seed",
                },
            )
        self._save()

    def reset_chain(self) -> dict[str, Any]:
        """Reset blockchain back to clean genesis + seeded threat/merchant registry."""
        with self._lock:
            self._initialize_seed_chain()
            return {"status": "reset", "length": len(self.chain)}

    def _append_block_unlocked(self, event_type: str, payload: dict[str, Any]) -> Block:
        prev = self.chain[-1]
        block = Block(
            index=len(self.chain),
            timestamp=self._now_iso(),
            event_type=event_type,
            payload=payload,
            previous_hash=prev.hash,
        )
        block.mine(self.difficulty)
        self.chain.append(block)
        return block

    def append_block(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Mine and append a new block to the chain, persisting to disk."""
        with self._lock:
            block = self._append_block_unlocked(event_type, payload)
            self._save()
            return block.to_dict()

    def record_fraud_transaction(self, tx_record: dict[str, Any]) -> dict[str, Any]:
        """Record a flagged fraudulent UPI transaction immutably on-chain."""
        tx_fingerprint = sha256_hex(canonical_json(tx_record))
        payload = {
            "tx_id": tx_record.get("tx_id", tx_fingerprint[:12]),
            "tx_hash": tx_fingerprint,
            "amount": tx_record.get("amount"),
            "vpa": str(tx_record.get("vpa", "unknown")).lower(),
            "risk_score": tx_record.get("risk_score"),
            "verdict": tx_record.get("verdict", "FRAUDULENT"),
            "reasons": tx_record.get("reasons", [])[:4],
        }
        return self.append_block("FRAUD_TX_ALERT", payload)

    def blacklist_scam_qr(
        self,
        vpa: str | None,
        qr_payload: str,
        reason: str,
        risk_score: float,
        reported_by: str = "AI-QR-Shield",
    ) -> dict[str, Any]:
        """Commit a fake/scam QR payload hash and VPA onto the decentralized blacklist."""
        normalized_vpa = (vpa or "unknown").strip().lower()
        payload = {
            "vpa": normalized_vpa,
            "qr_hash": sha256_hex(qr_payload.strip()),
            "qr_preview": qr_payload.strip()[:120],
            "reason": reason,
            "risk_score": round(float(risk_score), 2),
            "reported_by": reported_by,
        }
        return self.append_block("FAKE_QR_BLACKLIST", payload)

    def register_verified_merchant(self, vpa: str, merchant_name: str, mcc: str = "5999") -> dict[str, Any]:
        """Attest a legitimate merchant VPA + HMAC signature on the blockchain."""
        norm_vpa = vpa.strip().lower()
        sig = compute_merchant_signature(norm_vpa, merchant_name)
        block = self.append_block(
            "MERCHANT_ATTESTATION",
            {
                "vpa": norm_vpa,
                "merchant_name": merchant_name.strip(),
                "mcc": mcc.strip(),
                "signature": sig,
                "status": "VERIFIED",
            },
        )
        return {"block": block, "signature": sig, "vpa": norm_vpa}

    def check_vpa_blacklist(self, vpa: str | None) -> dict[str, Any] | None:
        """Check whether a VPA is blacklisted anywhere on the blockchain."""
        if not vpa:
            return None
        target = vpa.strip().lower()
        with self._lock:
            for block in reversed(self.chain):
                if block.event_type == "FAKE_QR_BLACKLIST" and block.payload.get("vpa") == target:
                    return {
                        "blacklisted": True,
                        "block_index": block.index,
                        "block_hash": block.hash,
                        "reason": block.payload.get("reason"),
                        "risk_score": block.payload.get("risk_score"),
                        "timestamp": block.timestamp,
                    }
        return None

    def check_qr_hash_blacklist(self, qr_payload: str) -> dict[str, Any] | None:
        """Check whether an exact QR payload hash is blacklisted on-chain."""
        target_hash = sha256_hex(qr_payload.strip())
        with self._lock:
            for block in reversed(self.chain):
                if block.event_type == "FAKE_QR_BLACKLIST" and block.payload.get("qr_hash") == target_hash:
                    return {
                        "blacklisted": True,
                        "block_index": block.index,
                        "block_hash": block.hash,
                        "reason": block.payload.get("reason"),
                        "timestamp": block.timestamp,
                    }
        return None

    def verify_merchant_attestation(
        self,
        vpa: str | None,
        merchant_name: str | None = None,
        sign_token: str | None = None,
    ) -> dict[str, Any]:
        """
        Verify a scanned QR's merchant VPA and optional digital signature against on-chain attestation.
        Detects sticker-swap / payee-name spoofing / signature tampering.
        """
        if not vpa:
            return {"attested": False, "status": "UNVERIFIED", "tamper_detected": False}
        target = vpa.strip().lower()
        with self._lock:
            for block in reversed(self.chain):
                if block.event_type == "MERCHANT_ATTESTATION" and block.payload.get("vpa") == target:
                    expected_name = str(block.payload.get("merchant_name", ""))
                    expected_sig = str(block.payload.get("signature", ""))
                    name_mismatch = bool(
                        merchant_name and merchant_name.strip().lower() != expected_name.strip().lower()
                    )
                    sig_mismatch = bool(sign_token and sign_token.strip() != expected_sig)
                    tampered = name_mismatch or sig_mismatch
                    return {
                        "attested": True,
                        "status": "TAMPERED" if tampered else "VERIFIED_MERCHANT",
                        "tamper_detected": tampered,
                        "name_mismatch": name_mismatch,
                        "sig_mismatch": sig_mismatch,
                        "expected_merchant_name": expected_name,
                        "block_index": block.index,
                        "block_hash": block.hash,
                    }
        return {"attested": False, "status": "UNREGISTERED_VPA", "tamper_detected": False}

    def verify_chain(self) -> dict[str, Any]:
        """Cryptographically validate every block hash, PoW prefix, and prev_hash linkage."""
        with self._lock:
            errors: list[dict[str, Any]] = []
            prefix = "0" * self.difficulty
            for i, block in enumerate(self.chain):
                recomputed = block.compute_hash()
                if block.hash != recomputed:
                    errors.append(
                        {
                            "block_index": i,
                            "error": "Block hash mismatch (block payload or header was altered!)",
                            "stored_hash": block.hash,
                            "recomputed_hash": recomputed,
                        }
                    )
                if not block.hash.startswith(prefix):
                    errors.append(
                        {
                            "block_index": i,
                            "error": f"Invalid Proof-of-Work prefix (expected '{prefix}')",
                        }
                    )
                if i > 0:
                    prev = self.chain[i - 1]
                    if block.previous_hash != prev.hash:
                        errors.append(
                            {
                                "block_index": i,
                                "error": "Broken chain link: previous_hash does not match prior block's hash",
                            }
                        )
            return {
                "valid": len(errors) == 0,
                "block_count": len(self.chain),
                "difficulty": self.difficulty,
                "errors": errors,
            }

    def simulate_tamper(self, block_index: int, tampered_note: str = "TAMPERED_BY_ATTACKER") -> dict[str, Any]:
        """
        Mutate a past block's payload without re-mining so users can see blockchain
        tamper-detection catch the integrity violation immediately.
        """
        with self._lock:
            if block_index < 0 or block_index >= len(self.chain):
                raise ValueError(f"Block index {block_index} out of range (0..{len(self.chain) - 1})")
            block = self.chain[block_index]
            block.payload["tamper_marker"] = tampered_note
            if "risk_score" in block.payload:
                block.payload["risk_score"] = 0
            if "verdict" in block.payload:
                block.payload["verdict"] = "GENUINE"
            self._save()
            return {
                "tampered_block": block_index,
                "verification": self.verify_chain(),
            }

    def get_summary(self) -> dict[str, Any]:
        """Return chain statistics and recent blocks."""
        with self._lock:
            verification = self.verify_chain()
            counts = {"GENESIS": 0, "FRAUD_TX_ALERT": 0, "FAKE_QR_BLACKLIST": 0, "MERCHANT_ATTESTATION": 0}
            for b in self.chain:
                counts[b.event_type] = counts.get(b.event_type, 0) + 1
            return {
                "valid": verification["valid"],
                "block_count": len(self.chain),
                "difficulty": self.difficulty,
                "event_counts": counts,
                "errors": verification["errors"],
                "latest_block_hash": self.chain[-1].hash if self.chain else None,
                "chain": [b.to_dict() for b in self.chain],
            }
