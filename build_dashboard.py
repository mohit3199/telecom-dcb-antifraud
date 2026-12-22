#!/usr/bin/env python3
"""
Build the web fraud-monitoring dashboard (docs/index.html) from detect_fraud.py outputs.
The page is static and is published with GitHub Pages.

Usage:
  python build_dashboard.py --data data --output output --out docs/index.html
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from dashboard_template import render

RULES = ["click_injection", "ip_burst", "msisdn_velocity", "device_farm", "night_spike"]


def setup_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("build_dashboard")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def main():
    ap = argparse.ArgumentParser(description="Build the static fraud dashboard.")
    ap.add_argument("--data", default="data")
    ap.add_argument("--output", default="output")
    ap.add_argument("--out", default="docs/index.html")
    args = ap.parse_args()
    log = setup_logging(Path("logs") / "build_dashboard.log")

    t = pd.read_csv(Path(args.output) / "scored_transactions.csv", parse_dates=["timestamp"])
    p = pd.read_csv(Path(args.output) / "publisher_daily_risk.csv")
    a = pd.read_csv(Path(args.output) / "alerts.csv")
    m = json.loads((Path(args.output) / "metrics.json").read_text())
    ops = pd.read_csv(Path(args.data) / "dim_operators.csv").set_index("operator_id").operator_name.to_dict()
    for r in RULES:
        t[r] = t[r].astype(str).str.lower().isin(["true", "1"])

    daily = t.groupby("date").agg(txns=("txn_id", "count"), flagged=("flagged", "sum")).reset_index()
    daily = daily[daily.txns >= 0.5 * daily.txns.median()]  # drop partial spill-over days
    hourly = t[t.flagged == 1].groupby(t.timestamp.dt.hour).size().reindex(range(24), fill_value=0)
    by_op = t.groupby("operator_id").agg(txns=("txn_id", "count"), flagged=("flagged", "sum")).reset_index()
    by_op["name"] = by_op.operator_id.map(ops)
    pub = p.groupby("publisher_id").agg(
        anomaly=("anomaly_score", "mean"), high_days=("risk_band", lambda s: (s == "High").sum()),
        subs=("subs", "sum"), flagged_share=("flagged_share", "mean"), ip_reuse=("ip_reuse_ratio", "mean"),
        click=("median_click_sec", "median")).reset_index()
    pub["band"] = pd.cut(pub.high_days, [-1, 0, 5, 999], labels=["Low", "Medium", "High"]).astype(str)
    pub = pub.sort_values("anomaly", ascending=False)
    reasons = a.top_reasons.str.split(", ").explode().value_counts()
    top_reason = a.assign(r=a.top_reasons.str.split(", ").str[0]).groupby("publisher_id").r.agg(lambda s: s.mode()[0])
    pub["top_reason"] = pub.publisher_id.map(top_reason).fillna("-")

    data = {
        "kpi": {"txns": len(t), "flagged": int(t.flagged.sum()), "rate": float(t.flagged.mean()),
                "precision": m["overall"]["precision"], "recall": m["overall"]["recall"],
                "risk_rev": float(t.loc[t.flagged == 1, "amount_usd"].sum()),
                "high_pubs": int((pub.band == "High").sum()), "alerts": len(a)},
        "daily": {"d": daily.date.tolist(), "t": daily.txns.tolist(), "f": daily.flagged.astype(int).tolist()},
        "hourly": hourly.astype(int).tolist(),
        "rules": {"n": RULES, "v": [int(t[r].sum()) for r in RULES]},
        "recall": m["recall_by_fraud_type"],
        "ops": {"n": by_op.name.tolist(), "rate": (by_op.flagged / by_op.txns).round(4).tolist()},
        "pub": pub.head(12).round(3).to_dict("records"),
        "alerts": a.sort_values("flagged_txns", ascending=False).head(12).round(2).to_dict("records"),
        "scatter": [{"x": round(r.ip_reuse, 3), "y": round(r.click, 1), "id": r.publisher_id, "b": r.band}
                    for r in pub.itertuples()],
    }

    body = """
<div class="kpis">
 <div class="kpi"><div class="l">Transactions</div><div class="v" id="k1"></div><div class="s">30 days, 4 operators</div></div>
 <div class="kpi"><div class="l">Flagged</div><div class="v" id="k2"></div><div class="s" id="k2s"></div></div>
 <div class="kpi"><div class="l">Precision</div><div class="v" id="k3"></div><div class="s">flags that are real fraud</div></div>
 <div class="kpi"><div class="l">Recall</div><div class="v" id="k4"></div><div class="s">fraud that was caught</div></div>
 <div class="kpi"><div class="l">Revenue at risk</div><div class="v" id="k5"></div><div class="s">billed on flagged subs</div></div>
 <div class="kpi"><div class="l">High-risk publishers</div><div class="v" id="k6"></div><div class="s" id="k6s"></div></div>
</div>
<div class="grid">
 <div class="card wide"><h2>Daily traffic and flagged subscriptions</h2><p class="sub">Flagged share stays around 12%: fraud is constant, not a one-off spike</p><div class="chart"><canvas id="c1"></canvas></div></div>
 <div class="card"><h2>Which rules fire</h2><p class="sub">Transactions hit by each rule (one transaction can hit several)</p><div class="chart"><canvas id="c2"></canvas></div></div>
 <div class="card"><h2>Flagged subscriptions by hour</h2><p class="sub">The 01:00–04:00 bump is night-spike fraud; genuine users are asleep</p><div class="chart"><canvas id="c3"></canvas></div></div>
 <div class="card"><h2>Detection rate by fraud type</h2><p class="sub">Night spikes are hardest per transaction, so the publisher model backs them up</p><div class="chart"><canvas id="c4"></canvas></div></div>
 <div class="card"><h2>Publisher quality map</h2><p class="sub">Bottom-right = reused IPs + instant clicks = bot traffic. Colour = risk band</p><div class="chart"><canvas id="c5"></canvas></div></div>
 <div class="card"><h2>Riskiest publishers</h2><p class="sub">Ranked by average anomaly score over 30 days</p><table id="t1"></table></div>
 <div class="card"><h2>Largest daily alerts</h2><p class="sub">Publisher-days with the most flagged subscriptions</p><table id="t2"></table></div>
</div>"""

    script = """
const K=D.kpi;k1.textContent=K.txns.toLocaleString();k2.textContent=K.flagged.toLocaleString();k2s.textContent=pct(K.rate)+' of traffic';
k3.textContent=pct(K.precision);k4.textContent=pct(K.recall);k5.textContent=usd(K.risk_rev);k6.textContent=K.high_pubs;k6s.textContent=K.alerts+' publisher-day alerts';
mk('c1',{type:'line',data:{labels:D.daily.d,datasets:[{label:'All subscriptions',data:D.daily.t,borderColor:C[0],backgroundColor:C[0]+'22',fill:true,pointRadius:0,tension:.3},
 {label:'Flagged',data:D.daily.f,borderColor:C[1],backgroundColor:C[1]+'33',fill:true,pointRadius:0,tension:.3}]},options:{interaction:{mode:'index',intersect:false},scales:{x:{ticks:{maxTicksLimit:10,maxRotation:0}}}}});
mk('c2',{type:'bar',data:{labels:D.rules.n.map(s=>s.replace('_',' ')),datasets:[{data:D.rules.v,backgroundColor:C[0]}]},options:{indexAxis:'y',plugins:{legend:{display:false}}}});
mk('c3',{type:'bar',data:{labels:[...Array(24).keys()].map(h=>String(h).padStart(2,'0')+':00'),datasets:[{data:D.hourly,backgroundColor:D.hourly.map((v,i)=>i>=1&&i<=4?C[1]:C[0])}]},options:{plugins:{legend:{display:false}}}});
const rk=Object.keys(D.recall);mk('c4',{type:'bar',data:{labels:rk.map(s=>s.replace('_',' ')),datasets:[{data:rk.map(k=>D.recall[k]*100),backgroundColor:rk.map(k=>D.recall[k]<.85?C[2]:C[3])}]},
 options:{plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>c.raw.toFixed(1)+'%'}}},scales:{y:{min:0,max:100,ticks:{callback:v=>v+'%'}}}}});
const bc={High:C[1],Medium:C[2],Low:C[3]};mk('c5',{type:'scatter',data:{datasets:['High','Medium','Low'].map(b=>({label:b,data:D.scatter.filter(p=>p.b==b),backgroundColor:bc[b],pointRadius:6}))},
 options:{plugins:{tooltip:{callbacks:{label:c=>c.raw.id+': IP reuse '+pct(c.raw.x)+', median click '+c.raw.y+'s'}}},scales:{x:{title:{display:true,text:'IP reuse ratio'},ticks:{callback:v=>pct(v)}},y:{title:{display:true,text:'Median click-to-sub (s)'}}}}});
t1.innerHTML='<tr><th>Publisher</th><th class=n>Anomaly</th><th class=n>High days</th><th class=n>Flagged share</th><th>Main reason</th><th>Band</th></tr>'+
 D.pub.map(r=>`<tr><td>${r.publisher_id}</td><td class=n>${r.anomaly.toFixed(1)}</td><td class=n>${r.high_days}</td><td class=n>${pct(r.flagged_share)}</td><td>${r.top_reason.replace('_',' ')}</td><td><span class="pill ${r.band}">${r.band}</span></td></tr>`).join('');
t2.innerHTML='<tr><th>Date</th><th>Publisher</th><th class=n>Flagged</th><th class=n>At risk</th><th>Top reasons</th></tr>'+
 D.alerts.map(r=>`<tr><td>${r.date}</td><td>${r.publisher_id}</td><td class=n>${r.flagged_txns}</td><td class=n>${usd(r.revenue_at_risk_usd)}</td><td>${r.top_reasons.replaceAll('_',' ')}</td></tr>`).join('');
"""
    html = render("Telecom DCB Fraud Monitoring",
                  "Direct Carrier Billing subscriptions scored by 5 rules + an IsolationForest publisher model · synthetic data",
                  body, data, script,
                  'All data is synthetic, generated by <code>generate_data.py</code>. Source: '
                  '<a href="https://github.com/mohit3199/telecom-dcb-antifraud">github.com/mohit3199/telecom-dcb-antifraud</a>')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    log.info("Dashboard written to %s (%d KB)", out.resolve(), out.stat().st_size // 1024)


if __name__ == "__main__":
    main()
