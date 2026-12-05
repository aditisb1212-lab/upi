"""QR Code PNG generator for test scam/legit QRs and on-demand verified merchant QRs."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import qrcode
from PIL import Image

from blockchain.ledger import compute_merchant_signature

SAMPLE_QR_DIR = Path(__file__).resolve().parent.parent / "sample_qrs"


def generate_qr_png_bytes(payload: str, box_size: int = 10, border: int = 4) -> bytes:
    """Render any QR payload string into PNG bytes."""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=box_size,
        border=border,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    img: Image.Image = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def get_sample_qr_catalog() -> list[dict[str, Any]]:
    """Return curated legitimate and scam QR payloads for testing and live demos."""
    dmart_sig = compute_merchant_signature("dmart.retail@icici", "DMart Supermarket")
    chai_sig = compute_merchant_signature("chai.corner@okaxis", "Chai Corner Cafe")

    return [
        {
            "filename": "legit_dmart_verified.png",
            "title": "Legitimate Verified Merchant (DMart)",
            "category": "LEGITIMATE",
            "payload": (
                f"upi://pay?pa=dmart.retail@icici&pn=DMart+Supermarket"
                f"&mc=5411&am=640.00&cu=INR&mode=02&sign={dmart_sig}&tn=Grocery+Bill"
            ),
        },
        {
            "filename": "legit_chai_corner.png",
            "title": "Legitimate Local Cafe (Chai Corner)",
            "category": "LEGITIMATE",
            "payload": (
                f"upi://pay?pa=chai.corner@okaxis&pn=Chai+Corner+Cafe"
                f"&mc=5814&am=45.00&cu=INR&mode=02&sign={chai_sig}&tn=Tea+and+Snacks"
            ),
        },
        {
            "filename": "scam_kyc_phishing.png",
            "title": "Fake Bank KYC Phishing QR (Blacklisted)",
            "category": "SCAM",
            "payload": (
                "upi://pay?pa=kyc.update.sbi@ybl&pn=SBI+KYC+Update"
                "&am=4999.00&cu=INR&tn=Urgent+KYC+Verification+Fee+Avoid+Block"
            ),
        },
        {
            "filename": "scam_cashback_trap.png",
            "title": "Cashback / Collect-Request Trap QR",
            "category": "SCAM",
            "payload": (
                "upi://pay?pa=cashback.claim99@paytm&pn=Claim+Cashback+5000"
                "&am=5000.00&cu=INR&tn=Scan+and+enter+PIN+to+receive+reward"
            ),
        },
        {
            "filename": "scam_phishing_url.png",
            "title": "Malicious Phishing / APK URL QR",
            "category": "SCAM",
            "payload": "https://sbi-kyc-verify-now.xyz/claim-reward.apk?ref=99182",
        },
        {
            "filename": "scam_tampered_sticker.png",
            "title": "Tampered Merchant QR (Sticker-Swap Attack)",
            "category": "SCAM",
            "payload": (
                "upi://pay?pa=dmart.retail@icici&pn=DMart+Bonus+Refund+Cell"
                "&am=8500.00&cu=INR&mode=02&sign=deadbeef0000111122223333&tn=Urgent+Refund"
            ),
        },
    ]


def generate_sample_qrs(output_dir: Path | None = None) -> list[dict[str, Any]]:
    """Write sample legitimate and scam QR PNGs to disk."""
    target = output_dir or SAMPLE_QR_DIR
    target.mkdir(parents=True, exist_ok=True)
    generated = []
    for item in get_sample_qr_catalog():
        png_bytes = generate_qr_png_bytes(item["payload"])
        path = target / item["filename"]
        path.write_bytes(png_bytes)
        generated.append({**item, "path": str(path)})
    return generated


if __name__ == "__main__":
    items = generate_sample_qrs()
    for it in items:
        print(f"Created {it['filename']} ({it['category']})")
