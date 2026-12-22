#!/usr/bin/env python3
"""
Score DCB transactions for fraud with explainable rules plus an anomaly model,
and write Power BI-ready outputs.

Layer 1 - transaction rules (each adds to a risk score, and is named in `reasons`):
  R1 click_injection  click-to-subscribe under --min-click-sec seconds
  R2 ip_burst         same IP with >= --ip-burst subscriptions in a 10-minute window
  R3 msisdn_velocity  same MSISDN with >= --msisdn-daily subscriptions in a day
  R4 device_farm      same device used by >= --device-msisdns different MSISDNs in a day
  R5 night_spike      publisher volume between 01:00-05:00 far above its own normal

Layer 2 - publisher-day anomaly model (IsolationForest) on traffic-quality features.

Because the synthetic data is labelled, the script also reports precision and recall.

Usage:
  python detect_fraud.py --data data --out output --threshold 40
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

RULE_WEIGHTS = {"click_injection": 45, "ip_burst": 45, "msisdn_velocity": 40, "device_farm": 45, "night_spike": 40}


def setup_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("detect_fraud")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def apply_rules(df: pd.DataFrame, args) -> pd.DataFrame:
    df = df.copy()
    df["date"] = df.timestamp.dt.date
    df["hour"] = df.timestamp.dt.hour

    df["click_injection"] = df.click_to_sub_sec < args.min_click_sec

    bucket = df.timestamp.dt.floor("10min")
    df["ip_burst"] = df.groupby([df.ip_address, bucket]).txn_id.transform("count") >= args.ip_burst

    df["msisdn_velocity"] = df.groupby(["msisdn", "date"]).txn_id.transform("count") >= args.msisdn_daily

    df["device_farm"] = df.groupby(["device_id", "date"]).msisdn.transform("nunique") >= args.device_msisdns

    # night spike: publisher-hour volume vs that publisher's typical hourly volume
    ph = df.groupby(["publisher_id", "date", "hour"]).size().rename("vol").reset_index()
    stats = ph.groupby("publisher_id").vol.agg(["median", "std"]).fillna(0)
    ph = ph.join(stats, on="publisher_id")
    ph["night_spike"] = ph.hour.between(1, 4) & (ph.vol > ph["median"] + 3 * ph["std"].clip(lower=1)) & (ph.vol >= 10)
    df = df.merge(ph[["publisher_id", "date", "hour", "night_spike"]], on=["publisher_id", "date", "hour"], how="left")

    rules = list(RULE_WEIGHTS)
    df["risk_score"] = sum(df[r].astype(int) * w for r, w in RULE_WEIGHTS.items()).clip(upper=100)
    df["reasons"] = df[rules].apply(lambda r: ", ".join([k for k in rules if r[k]]), axis=1)
    df["flagged"] = (df.risk_score >= args.threshold).astype(int)
    return df


def publisher_daily(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    g = df.groupby(["publisher_id", "date"])
    feat = pd.DataFrame({
        "subs": g.size(),
        "median_click_sec": g.click_to_sub_sec.median(),
        "night_share": g.hour.apply(lambda h: h.between(1, 4).mean()),
        "ip_reuse_ratio": 1 - g.ip_address.nunique() / g.size(),
        "device_reuse_ratio": 1 - g.device_id.nunique() / g.size(),
        "failure_rate": g.charge_status.apply(lambda s: (s != "SUCCESS").mean()),
        "refund_rate": g.refunded.mean(),
        "flagged_share": g.flagged.mean(),
        "revenue_usd": g.amount_usd.sum(),
        "true_fraud_share": g.is_fraud.mean(),
    }).reset_index()
    cols = ["subs", "median_click_sec", "night_share", "ip_reuse_ratio", "device_reuse_ratio", "failure_rate", "refund_rate"]
    model = IsolationForest(n_estimators=200, contamination=0.08, random_state=seed)
    model.fit(feat[cols])
    # higher = more anomalous, scaled 0-100
    raw = -model.score_samples(feat[cols])
    feat["anomaly_score"] = (100 * (raw - raw.min()) / (raw.max() - raw.min())).round(1)
    feat["anomaly_flag"] = (model.predict(feat[cols]) == -1).astype(int)
    feat["risk_band"] = pd.cut(feat.flagged_share.clip(0, 1) * 60 + feat.anomaly_score * 0.4,
                               bins=[-1, 20, 40, 101], labels=["Low", "Medium", "High"])
    return feat


def metrics(df: pd.DataFrame) -> dict:
    def pr(pred):
        tp = int(((pred == 1) & (df.is_fraud == 1)).sum())
        fp = int(((pred == 1) & (df.is_fraud == 0)).sum())
        fn = int(((pred == 0) & (df.is_fraud == 1)).sum())
        return {"flagged": tp + fp, "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3)}
    out = {"overall": pr(df.flagged)}
    for r in RULE_WEIGHTS:
        out[r] = pr(df[r].astype(int))
    out["recall_by_fraud_type"] = (df[df.is_fraud == 1].groupby("fraud_type").flagged.mean().round(3).to_dict())
    return out


def main():
    ap = argparse.ArgumentParser(description="Rule + anomaly-based fraud scoring for DCB transactions.")
    ap.add_argument("--data", default="data", help="folder with transactions.csv")
    ap.add_argument("--out", default="output", help="output folder")
    ap.add_argument("--threshold", type=int, default=40, help="risk score at which a transaction is flagged")
    ap.add_argument("--min-click-sec", type=float, default=2.0)
    ap.add_argument("--ip-burst", type=int, default=8)
    ap.add_argument("--msisdn-daily", type=int, default=5)
    ap.add_argument("--device-msisdns", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    log = setup_logging(Path("logs") / "detect_fraud.log")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(args.data) / "transactions.csv", parse_dates=["timestamp"])
    log.info("Loaded %s transactions", f"{len(df):,}")

    scored = apply_rules(df, args)
    pub = publisher_daily(scored, args.seed)
    m = metrics(scored)

    alerts = scored[scored.flagged == 1].groupby(["date", "publisher_id"]).agg(
        flagged_txns=("txn_id", "count"),
        revenue_at_risk_usd=("amount_usd", "sum"),
        top_reasons=("reasons", lambda s: ", ".join(s.str.split(", ").explode().value_counts().head(3).index)),
    ).reset_index().sort_values(["date", "flagged_txns"], ascending=[True, False])

    scored.drop(columns=["hour"]).to_csv(out / "scored_transactions.csv", index=False)
    pub.to_csv(out / "publisher_daily_risk.csv", index=False)
    alerts.to_csv(out / "alerts.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))

    o = m["overall"]
    log.info("Flagged %s txns | precision %.1f%% | recall %.1f%%", f"{o['flagged']:,}", 100 * o["precision"], 100 * o["recall"])
    log.info("Recall by fraud type: %s", m["recall_by_fraud_type"])
    log.info("Revenue at risk: $%s across %s publisher-day alerts", f"{alerts.revenue_at_risk_usd.sum():,.2f}", len(alerts))
    log.info("Outputs written to %s", out.resolve())


if __name__ == "__main__":
    main()
