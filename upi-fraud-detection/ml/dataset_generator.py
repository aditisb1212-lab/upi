"""Generates realistic imbalanced UPI Transaction and Fake QR/UPI URI datasets for AI/ML training."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def generate_upi_transaction_dataset(
    n_samples: int = 12000,
    fraud_ratio: float = 0.055,
    seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic historical UPI transactions with severe class imbalance (~5.5% fraud).
    Captures non-linear combinations of amount, location mismatch, time frequency,
    late-night timing, device swaps, failed PIN attempts, account age, and merchant risk.
    """
    rng = np.random.default_rng(seed)
    n_fraud = int(n_samples * fraud_ratio)
    n_genuine = n_samples - n_fraud

    # Genuine transactions (including ~10% legitimate high-amount / travel / late-night edge cases)
    gen_amount = np.clip(rng.lognormal(mean=6.5, sigma=1.25, size=n_genuine), 10, 65000)
    gen_loc_mismatch = rng.binomial(1, 0.08, size=n_genuine)
    gen_time_freq = np.clip(rng.gamma(shape=1.8, scale=1.1, size=n_genuine), 0.1, 12.0)
    gen_hour_probs = np.array([
        0.015, 0.01, 0.008, 0.008, 0.01, 0.018,
        0.03, 0.045, 0.06, 0.07, 0.075, 0.075,
        0.07, 0.065, 0.06, 0.06, 0.065, 0.07,
        0.072, 0.068, 0.055, 0.04, 0.03, 0.02,
    ], dtype=float)
    gen_hour_probs /= gen_hour_probs.sum()
    gen_hour = rng.choice(np.arange(24), size=n_genuine, p=gen_hour_probs)
    gen_device_changed = rng.binomial(1, 0.06, size=n_genuine)
    gen_failed_attempts = rng.choice([0, 1, 2, 3], size=n_genuine, p=[0.80, 0.13, 0.05, 0.02])
    gen_account_age = rng.integers(15, 2000, size=n_genuine)
    gen_merchant_risk = rng.choice([1, 2, 3], size=n_genuine, p=[0.65, 0.25, 0.10])

    # Fraudulent transactions (multi-signal anomaly patterns + ~20% stealthy low-signal cases)
    fr_amount = np.concatenate([
        rng.uniform(7500, 95000, size=int(n_fraud * 0.65)),
        rng.uniform(500, 7000, size=n_fraud - int(n_fraud * 0.65)),
    ])
    rng.shuffle(fr_amount)
    fr_loc_mismatch = rng.binomial(1, 0.66, size=n_fraud)
    fr_time_freq = np.clip(rng.gamma(shape=3.4, scale=2.0, size=n_fraud), 0.8, 25.0)
    fr_hour_probs = np.array([
        0.09, 0.10, 0.11, 0.09, 0.07, 0.04,
        0.025, 0.025, 0.025, 0.025, 0.025, 0.025,
        0.025, 0.025, 0.025, 0.025, 0.025, 0.025,
        0.025, 0.03, 0.035, 0.04, 0.05, 0.04,
    ], dtype=float)
    fr_hour_probs /= fr_hour_probs.sum()
    fr_hour = rng.choice(np.arange(24), size=n_fraud, p=fr_hour_probs)
    fr_device_changed = rng.binomial(1, 0.58, size=n_fraud)
    fr_failed_attempts = rng.choice([0, 1, 2, 3, 4, 5], size=n_fraud, p=[0.24, 0.20, 0.22, 0.16, 0.11, 0.07])
    fr_account_age = rng.integers(1, 700, size=n_fraud)
    fr_merchant_risk = rng.choice([1, 2, 3], size=n_fraud, p=[0.14, 0.30, 0.56])

    df_gen = pd.DataFrame(
        {
            "amount": np.round(gen_amount, 2),
            "location_mismatch": gen_loc_mismatch,
            "time_frequency": np.round(gen_time_freq, 2),
            "tx_hour": gen_hour,
            "device_changed": gen_device_changed,
            "failed_attempts": gen_failed_attempts,
            "account_age_days": gen_account_age,
            "merchant_risk_level": gen_merchant_risk,
            "is_fraud": 0,
        }
    )

    df_fr = pd.DataFrame(
        {
            "amount": np.round(fr_amount, 2),
            "location_mismatch": fr_loc_mismatch,
            "time_frequency": np.round(fr_time_freq, 2),
            "tx_hour": fr_hour,
            "device_changed": fr_device_changed,
            "failed_attempts": fr_failed_attempts,
            "account_age_days": fr_account_age,
            "merchant_risk_level": fr_merchant_risk,
            "is_fraud": 1,
        }
    )

    df = pd.concat([df_gen, df_fr], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    out = output_path or (DATA_DIR / "upi_transactions.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def generate_qr_scam_dataset(
    n_samples: int = 4000,
    scam_ratio: float = 0.38,
    seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Generate realistic UPI QR & Phishing QR payloads for AI/ML QR Scam detection.
    Covers legitimate merchant/P2P QRs vs fake KYC, cashback/lottery collect scams,
    typosquatted VPAs, and malicious phishing/APK URLs.
    """
    rng = np.random.default_rng(seed)
    n_scam = int(n_samples * scam_ratio)
    n_legit = n_samples - n_scam

    legit_merchants = [
        ("dmart.retail@icici", "DMart Supermarket", "5411"),
        ("apollo.pharma@hdfcbank", "Apollo Pharmacy", "5912"),
        ("irctc.rail@sbi", "IRCTC Official", "4112"),
        ("chai.corner@okaxis", "Chai Corner Cafe", "5814"),
        ("reliance.fresh@icici", "Reliance Fresh", "5411"),
        ("bharat.petrol@sbi", "Bharat Petroleum", "5541"),
        ("medplus.store@ybl", "MedPlus Pharmacy", "5912"),
        ("haldiram.foods@okhdfcbank", "Haldirams Foods", "5812"),
        ("bigbazaar.pay@axisbank", "Smart Bazaar", "5411"),
        ("metro.card@paytm", "Metro Rail Recharge", "4111"),
    ]
    p2p_first = ["rohit", "ananya", "vikram", "priya", "arjun", "neha", "karthik", "sneha", "rahul", "divya"]
    p2p_last = ["sharma", "verma", "patel", "iyer", "nair", "gupta", "mehta", "singh", "joshi", "rao"]
    bank_handles = ["okicici", "okaxis", "okhdfcbank", "oksbi", "ybl", "ibl", "axl", "paytm"]
    legit_notes = ["Groceries", "Lunch", "Tea", "Medicine", "Cab+fare", "Book+store", "Dinner", "Bill+payment", ""]

    scam_prefixes = [
        "kyc.update", "sbi.kyc", "hdfc.verify", "rbi.refund", "cashback.claim", "lottery.winner",
        "prize.reward", "paytm.bonus", "phonepe.gift", "gpay.scratch", "upi.support", "helpdesk.refund",
        "pan.link.verify", "electricity.disconnect", "customs.clearance", "tax.refund.claim",
    ]
    scam_names = [
        "SBI KYC Urgent", "Claim Cashback 5000", "RBI Refund Desk", "Lottery Prize Winner",
        "Paytm Official Bonus", "Amazon Refund Help", "Electricity Bill Urgent", "HDFC Account Unblock",
        "Receive Reward Money", "PhonePe Cashback", "NPCI Support Desk", "Google Pay Prize",
    ]
    scam_notes = [
        "Scan to receive cashback", "Enter PIN to claim refund", "Urgent KYC verification fee",
        "Receive lottery prize amount", "Account will be blocked pay verification", "Claim reward now",
        "Instant cashback credit", "Refund approval fee", "Verify UPI PIN to receive money",
    ]
    phishing_urls = [
        "http://bit.ly/upi-kyc-update-{i}",
        "https://sbi-kyc-verify-now.xyz/login?id={i}",
        "http://192.168.{a}.{b}/claim-cashback.apk",
        "https://tinyurl.com/gpay-reward-{i}",
        "http://paytm-bonus-claim.top/verify?u={i}",
        "https://rbi-refund-portal.click/upi?ref={i}",
        "http://npci-support-help.online/pin-verify-{i}",
        "https://electricity-bill-urgent.shop/pay/{i}",
    ]

    rows: list[dict[str, object]] = []

    for i in range(n_legit):
        if rng.random() < 0.55:
            vpa, pn, mcc = legit_merchants[i % len(legit_merchants)]
            amt = round(float(rng.uniform(25, 4500)), 2) if rng.random() < 0.6 else ""
            note = legit_notes[i % len(legit_notes)]
            sign_hex = f"{rng.integers(10**12, 10**13 - 1):x}"
            uri = f"upi://pay?pa={vpa}&pn={pn.replace(' ', '+')}&mc={mcc}&cu=INR&mode=02&sign={sign_hex}"
            if amt != "":
                uri += f"&am={amt}"
            if note:
                uri += f"&tn={note}"
        else:
            fn = p2p_first[int(rng.integers(0, len(p2p_first)))]
            ln = p2p_last[int(rng.integers(0, len(p2p_last)))]
            num = int(rng.integers(10, 99))
            handle = bank_handles[int(rng.integers(0, len(bank_handles)))]
            vpa = f"{fn}.{ln}{num}@{handle}"
            pn = f"{fn.title()}+{ln.title()}"
            uri = f"upi://pay?pa={vpa}&pn={pn}&cu=INR"
            if rng.random() < 0.4:
                uri += f"&am={round(float(rng.uniform(50, 2500)), 2)}"
            if rng.random() < 0.5:
                uri += f"&tn={legit_notes[int(rng.integers(0, len(legit_notes) - 1))]}"
        rows.append({"qr_payload": uri, "is_scam": 0})

    for i in range(n_scam):
        kind = rng.random()
        if kind < 0.30:
            # Malicious phishing / APK URL disguised as payment QR
            tmpl = phishing_urls[int(rng.integers(0, len(phishing_urls)))]
            payload = tmpl.format(
                i=int(rng.integers(1000, 99999)),
                a=int(rng.integers(1, 254)),
                b=int(rng.integers(1, 254)),
            )
        elif kind < 0.68:
            # Fake KYC / Cashback / Collect-Request Scam UPI URI
            pref = scam_prefixes[int(rng.integers(0, len(scam_prefixes)))]
            handle = bank_handles[int(rng.integers(0, len(bank_handles)))]
            vpa = f"{pref}{int(rng.integers(1, 999))}@{handle}"
            pn = scam_names[int(rng.integers(0, len(scam_names)))].replace(" ", "+")
            amt = round(float(rng.choice([499, 999, 1999, 2999, 4999, 9999, 14999])), 2)
            note = scam_notes[int(rng.integers(0, len(scam_notes)))].replace(" ", "+")
            payload = f"upi://pay?pa={vpa}&pn={pn}&am={amt}&cu=INR&tn={note}"
        else:
            # Brand impersonation / sticker-swap mismatch (random VPA pretending to be official brand)
            rand_vpa = f"user{int(rng.integers(10000, 99999))}.{p2p_first[int(rng.integers(0, len(p2p_first)))]}@{bank_handles[int(rng.integers(0, len(bank_handles)))]}"
            fake_brand = rng.choice(["DMart+Official+Pay", "SBI+Support+Refund", "IRCTC+Refund+Cell", "Amazon+Pay+Cashback"])
            amt = round(float(rng.uniform(1500, 25000)), 2)
            note = rng.choice(["Refund+credit", "Urgent+verify", "Claim+cashback", "Penalty+waiver"])
            payload = f"upi://pay?pa={rand_vpa}&pn={fake_brand}&am={amt}&cu=INR&tn={note}"
        rows.append({"qr_payload": payload, "is_scam": 1})

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out = output_path or (DATA_DIR / "qr_scam_dataset.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    tx_df = generate_upi_transaction_dataset()
    qr_df = generate_qr_scam_dataset()
    print(f"Generated transactions: {tx_df.shape}, fraud rate: {tx_df['is_fraud'].mean():.2%}")
    print(f"Generated QR payloads: {qr_df.shape}, scam rate: {qr_df['is_scam'].mean():.2%}")
