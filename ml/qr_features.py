"""Shared UPI QR payload parser and ML feature engineering utilities."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qs, unquote_plus, urlparse

SUSPICIOUS_KEYWORDS = (
    "kyc",
    "refund",
    "cashback",
    "lottery",
    "prize",
    "reward",
    "urgent",
    "verify",
    "block",
    "suspend",
    "unblock",
    "claim",
    "bonus",
    "pin",
    "otp",
    "penalty",
    "helpdesk",
    "support",
    "apk",
    "receive",
    "winner",
    "customs",
    "tax",
    "gift",
    "scratch",
    "disconnect",
)

URL_SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "rb.gy", "cutt.ly", "goo.gl", "is.gd", "shorturl")
SUSPICIOUS_TLDS = (".xyz", ".top", ".click", ".shop", ".online", ".tk", ".ml", ".apk")
BRAND_TOKENS = ("sbi", "hdfc", "icici", "rbi", "npci", "paytm", "phonepe", "gpay", "google", "amazon", "irctc", "dmart", "apollo")

QR_STRUCTURAL_FEATURE_NAMES = [
    "is_upi_scheme",
    "is_http_url",
    "has_ip_address",
    "has_url_shortener",
    "has_suspicious_tld",
    "has_amount",
    "amount_value",
    "has_sign",
    "has_mcc",
    "suspicious_keyword_count",
    "vpa_digit_ratio",
    "vpa_brand_mismatch",
    "payload_length",
]


def parse_upi_uri(payload: str) -> dict[str, Any]:
    """Parse a raw QR code payload into structured UPI or URL metadata."""
    text = (payload or "").strip()
    lower = text.lower()
    is_upi = lower.startswith("upi://pay") or lower.startswith("upi://")
    is_url = lower.startswith("http://") or lower.startswith("https://")

    parsed = urlparse(text)
    qs = parse_qs(parsed.query, keep_blank_values=True)

    def _first(key: str) -> str:
        vals = qs.get(key)
        return unquote_plus(vals[0]).strip() if vals else ""

    vpa = _first("pa").lower()
    payee_name = _first("pn")
    raw_am = _first("am")
    amount: float | None = None
    if raw_am:
        try:
            amount = float(raw_am)
        except ValueError:
            amount = None

    return {
        "raw_payload": text,
        "scheme": parsed.scheme.lower() or ("upi" if is_upi else "text"),
        "is_upi_scheme": is_upi,
        "is_http_url": is_url,
        "host": parsed.netloc.lower(),
        "vpa": vpa,
        "payee_name": payee_name,
        "amount": amount,
        "currency": _first("cu") or ("INR" if is_upi else ""),
        "mcc": _first("mc"),
        "note": _first("tn"),
        "mode": _first("mode"),
        "sign": _first("sign"),
        "ref_id": _first("tr"),
    }


def extract_qr_structural_features(payload: str) -> list[float]:
    """Extract deterministic numeric security features from a QR payload string."""
    meta = parse_upi_uri(payload)
    text = meta["raw_payload"]
    lower = text.lower()

    has_ip = 1.0 if re.search(r"https?://\d{1,3}(?:\.\d{1,3}){3}", lower) else 0.0
    has_shortener = 1.0 if any(s in lower for s in URL_SHORTENERS) else 0.0
    has_bad_tld = 1.0 if any(tld in lower for tld in SUSPICIOUS_TLDS) else 0.0

    kw_count = float(sum(1 for kw in SUSPICIOUS_KEYWORDS if re.search(rf"\b{re.escape(kw)}", lower)))

    vpa = meta["vpa"]
    local_part = vpa.split("@")[0] if "@" in vpa else ""
    digit_ratio = (
        sum(c.isdigit() for c in local_part) / max(len(local_part), 1)
        if local_part
        else 0.0
    )

    pn_lower = meta["payee_name"].lower()
    brand_mismatch = 0.0
    if vpa and pn_lower:
        for brand in BRAND_TOKENS:
            if brand in pn_lower and brand not in local_part:
                brand_mismatch = 1.0
                break

    amount_val = float(meta["amount"]) if meta["amount"] is not None else 0.0

    return [
        1.0 if meta["is_upi_scheme"] else 0.0,
        1.0 if meta["is_http_url"] else 0.0,
        has_ip,
        has_shortener,
        has_bad_tld,
        1.0 if meta["amount"] is not None else 0.0,
        amount_val,
        1.0 if meta["sign"] else 0.0,
        1.0 if meta["mcc"] else 0.0,
        kw_count,
        round(digit_ratio, 4),
        brand_mismatch,
        float(len(text)),
    ]
