#!/usr/bin/env python3
"""
Generate a synthetic Direct Carrier Billing (DCB) subscription dataset with
labelled fraud, for the telecom DCB anti-fraud project.

All data is fake. Operators, publishers, services and MSISDNs are invented.

Fraud patterns injected (column `fraud_type`):
  bot_burst        - many subscriptions from one IP within minutes
  click_injection  - click-to-subscribe time under 2 seconds
  msisdn_velocity  - one MSISDN subscribing many times in a day
  device_farm      - one device ID used by many different MSISDNs
  night_spike      - a publisher pushing unusual volume between 01:00 and 05:00

Usage:
  python generate_data.py --days 30 --users 20000 --fraud-rate 0.12 --out data
"""
import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def setup_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("generate_data")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


OPERATORS = [
    # operator_id, name, country, currency, usd_rate (local per USD, illustrative)
    ("OP_GH1", "Ghana Operator A", "Ghana", "GHS", 15.0),
    ("OP_NG1", "Nigeria Operator A", "Nigeria", "NGN", 1500.0),
    ("OP_NG2", "Nigeria Operator B", "Nigeria", "NGN", 1500.0),
    ("OP_KE1", "Kenya Operator A", "Kenya", "KES", 130.0),
]

SERVICES = [
    # service_id, name, category, price_usd
    ("SVC01", "GameZone Daily", "Games", 0.20),
    ("SVC02", "Football Alerts", "Sports", 0.15),
    ("SVC03", "Faith Quotes", "Lifestyle", 0.10),
    ("SVC04", "Music Box", "Music", 0.25),
    ("SVC05", "Learn English", "Education", 0.30),
    ("SVC06", "Video Clips Plus", "Video", 0.35),
]

N_PUBLISHERS = 25
N_BAD_PUBLISHERS = 5


def rand_ip(rng, n):
    return [f"{rng.integers(41, 197)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}" for _ in range(n)]


def make_dims(rng):
    operators = pd.DataFrame(OPERATORS, columns=["operator_id", "operator_name", "country", "currency", "local_per_usd"])
    services = pd.DataFrame(SERVICES, columns=["service_id", "service_name", "category", "price_usd"])
    pubs = []
    bad_ids = set(rng.choice(N_PUBLISHERS, N_BAD_PUBLISHERS, replace=False))
    for i in range(N_PUBLISHERS):
        pubs.append({
            "publisher_id": f"PUB{i+1:03d}",
            "publisher_name": f"Publisher {i+1:03d}",
            "traffic_source": rng.choice(["Social", "Search", "Display", "Affiliate", "In-App"]),
            "payout_usd_per_sub": round(float(rng.uniform(0.3, 1.2)), 2),
            "is_risky_ground_truth": i in bad_ids,
        })
    return operators, services, pd.DataFrame(pubs)


def clean_traffic(rng, n, start, days, users, operators, services, publishers):
    good_pubs = publishers.loc[~publishers.is_risky_ground_truth, "publisher_id"].to_numpy()
    all_pubs = publishers.publisher_id.to_numpy()
    # most clean traffic from good publishers, some from bad ones too
    pub = np.where(rng.random(n) < 0.8, rng.choice(good_pubs, n), rng.choice(all_pubs, n))
    # daytime-heavy hour distribution
    hour_w = np.array([1, 1, 1, 1, 1, 2, 3, 5, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 8, 6, 4, 2], float)
    hours = rng.choice(24, n, p=hour_w / hour_w.sum())
    ts = [start + timedelta(days=int(d), hours=int(h), minutes=int(m), seconds=int(s))
          for d, h, m, s in zip(rng.integers(0, days, n), hours, rng.integers(0, 60, n), rng.integers(0, 60, n))]
    msisdn_pool = np.array([f"2{rng.integers(30, 60)}{rng.integers(10**8, 10**9)}" for _ in range(users)])
    return pd.DataFrame({
        "timestamp": ts,
        "msisdn": rng.choice(msisdn_pool, n),
        "operator_id": rng.choice(operators.operator_id, n, p=[0.25, 0.3, 0.2, 0.25]),
        "service_id": rng.choice(services.service_id, n),
        "publisher_id": pub,
        "ip_address": rand_ip(rng, n),
        "device_id": [f"DEV{x:08d}" for x in rng.integers(0, 10**8, n)],
        # ~20s median; ~1.5% of genuine users are very fast (saved details / autofill)
        "click_to_sub_sec": np.where(rng.random(n) < 0.015, np.round(rng.uniform(0.8, 3.0, n), 1),
                                     np.round(rng.lognormal(mean=3.0, sigma=0.6, size=n), 1)),
        "is_fraud": 0,
        "fraud_type": "none",
    }), msisdn_pool


def fraud_traffic(rng, n_fraud, start, days, operators, services, publishers, msisdn_pool):
    bad = publishers.loc[publishers.is_risky_ground_truth, "publisher_id"].to_numpy()
    rows = []
    types = ["bot_burst", "click_injection", "msisdn_velocity", "device_farm", "night_spike"]
    per_type = n_fraud // len(types)
    for ftype in types:
        made = 0
        while made < per_type:
            pub = rng.choice(bad)
            day = start + timedelta(days=int(rng.integers(0, days)))
            op = rng.choice(operators.operator_id)
            svc = rng.choice(services.service_id)
            k = int(rng.integers(15, 60))
            base = day + timedelta(hours=int(rng.integers(8, 22)), minutes=int(rng.integers(0, 60)))
            if ftype == "bot_burst":
                ip = rand_ip(rng, 1)[0]
                for _ in range(k):
                    rows.append((base + timedelta(seconds=int(rng.integers(0, 300))), rng.choice(msisdn_pool), op, svc, pub,
                                 ip, f"DEV{rng.integers(0, 10**8):08d}", round(float(rng.uniform(3, 8)), 1), ftype))
            elif ftype == "click_injection":
                for _ in range(k):
                    rows.append((base + timedelta(minutes=int(rng.integers(0, 120))), rng.choice(msisdn_pool), op, svc, pub,
                                 rand_ip(rng, 1)[0], f"DEV{rng.integers(0, 10**8):08d}", round(float(rng.uniform(0.2, 1.9)), 1), ftype))
            elif ftype == "msisdn_velocity":
                m = rng.choice(msisdn_pool)
                k = int(rng.integers(6, 15))
                for _ in range(k):
                    rows.append((base + timedelta(minutes=int(rng.integers(0, 600))), m, op, rng.choice(services.service_id), pub,
                                 rand_ip(rng, 1)[0], f"DEV{rng.integers(0, 10**8):08d}", round(float(rng.uniform(4, 15)), 1), ftype))
            elif ftype == "device_farm":
                dev = f"DEV{rng.integers(0, 10**8):08d}"
                for _ in range(k):
                    rows.append((base + timedelta(minutes=int(rng.integers(0, 240))), rng.choice(msisdn_pool), op, svc, pub,
                                 rand_ip(rng, 1)[0], dev, round(float(rng.uniform(5, 20)), 1), ftype))
            else:  # night_spike
                night = day + timedelta(hours=int(rng.integers(1, 5)))
                for _ in range(k):
                    rows.append((night + timedelta(minutes=int(rng.integers(0, 60))), rng.choice(msisdn_pool), op, svc, pub,
                                 rand_ip(rng, 1)[0], f"DEV{rng.integers(0, 10**8):08d}", round(float(rng.uniform(5, 25)), 1), ftype))
            made += k
    df = pd.DataFrame(rows, columns=["timestamp", "msisdn", "operator_id", "service_id", "publisher_id",
                                     "ip_address", "device_id", "click_to_sub_sec", "fraud_type"])
    df["is_fraud"] = 1
    return df


def finalise(df, rng, operators, services, publishers):
    df = df.merge(services[["service_id", "price_usd"]], on="service_id").merge(
        operators[["operator_id", "currency", "local_per_usd"]], on="operator_id")
    # charge outcome: fraud traffic fails/refunds more often
    p_success = np.where(df.is_fraud == 1, 0.55, 0.82)
    r = rng.random(len(df))
    df["charge_status"] = np.select([r < p_success, r < p_success + 0.12], ["SUCCESS", "INSUFFICIENT_BALANCE"], "FAILED")
    refund_p = np.where(df.is_fraud == 1, 0.25, 0.02)
    df["refunded"] = ((df.charge_status == "SUCCESS") & (rng.random(len(df)) < refund_p)).astype(int)
    df["amount_usd"] = np.where(df.charge_status == "SUCCESS", df.price_usd, 0.0)
    df["amount_local"] = (df.amount_usd * df.local_per_usd).round(2)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "txn_id", [f"TXN{i:09d}" for i in range(1, len(df) + 1)])
    df["timestamp"] = pd.to_datetime(df.timestamp)
    cols = ["txn_id", "timestamp", "msisdn", "operator_id", "service_id", "publisher_id", "ip_address", "device_id",
            "click_to_sub_sec", "charge_status", "refunded", "currency", "amount_local", "amount_usd", "is_fraud", "fraud_type"]
    return df[cols]


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic DCB transactions with labelled fraud.")
    ap.add_argument("--days", type=int, default=30, help="number of days of data")
    ap.add_argument("--users", type=int, default=20000, help="size of the MSISDN pool")
    ap.add_argument("--transactions", type=int, default=60000, help="approx. number of clean transactions")
    ap.add_argument("--fraud-rate", type=float, default=0.12, help="share of fraud transactions (0-1)")
    ap.add_argument("--start", default="2026-11-01", help="first day, YYYY-MM-DD")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data", help="output folder")
    args = ap.parse_args()

    out = Path(args.out)
    log = setup_logging(Path("logs") / "generate_data.log")
    rng = np.random.default_rng(args.seed)
    start = datetime.strptime(args.start, "%Y-%m-%d")

    operators, services, publishers = make_dims(rng)
    clean, pool = clean_traffic(rng, args.transactions, start, args.days, args.users, operators, services, publishers)
    n_fraud = int(args.transactions * args.fraud_rate / (1 - args.fraud_rate))
    fraud = fraud_traffic(rng, n_fraud, start, args.days, operators, services, publishers, pool)
    df = finalise(pd.concat([clean, fraud], ignore_index=True), rng, operators, services, publishers)

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "transactions.csv", index=False)
    operators.to_csv(out / "dim_operators.csv", index=False)
    services.to_csv(out / "dim_services.csv", index=False)
    publishers.to_csv(out / "dim_publishers.csv", index=False)

    log.info("Wrote %s transactions (%.1f%% fraud) to %s", f"{len(df):,}", 100 * df.is_fraud.mean(), out.resolve())
    log.info("Fraud mix: %s", df[df.is_fraud == 1].fraud_type.value_counts().to_dict())


if __name__ == "__main__":
    main()
