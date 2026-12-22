# Power BI build guide: DCB Fraud Monitoring Dashboard

Build time: about 1–1.5 hours. Run `generate_data.py` and `detect_fraud.py` first so that `data/` and `output/` exist.

## 1. Load

**Get data → Text/CSV**, and load:
- `output/scored_transactions.csv`
- `output/publisher_daily_risk.csv`
- `output/alerts.csv`
- `data/dim_operators.csv`, `data/dim_services.csv`, `data/dim_publishers.csv`

In Power Query:
- `timestamp` → Date/Time; `date` → Date.
- The rule columns (`click_injection`, `ip_burst`, …) and `flagged`, `is_fraud` → True/False or Whole number.
- Add a date table: **Modeling → New table**:

```DAX
dim_date = CALENDAR ( MIN ( scored_transactions[date] ), MAX ( scored_transactions[date] ) )
```

Mark it as the date table.

## 2. Relationships

| From (one) | To (many) |
| --- | --- |
| `dim_date[Date]` | `scored_transactions[date]`, `publisher_daily_risk[date]`, `alerts[date]` |
| `dim_publishers[publisher_id]` | `scored_transactions[publisher_id]`, `publisher_daily_risk[publisher_id]`, `alerts[publisher_id]` |
| `dim_operators[operator_id]` | `scored_transactions[operator_id]` |
| `dim_services[service_id]` | `scored_transactions[service_id]` |

## 3. Measures

```DAX
Transactions = COUNTROWS ( scored_transactions )
Flagged Txns = CALCULATE ( [Transactions], scored_transactions[flagged] = 1 )
Flag Rate = DIVIDE ( [Flagged Txns], [Transactions] )
Revenue USD = SUM ( scored_transactions[amount_usd] )
Revenue at Risk = CALCULATE ( [Revenue USD], scored_transactions[flagged] = 1 )
Avg Risk Score = AVERAGE ( scored_transactions[risk_score] )
Median Click Sec = MEDIAN ( scored_transactions[click_to_sub_sec] )
High Risk Publisher Days = CALCULATE ( COUNTROWS ( publisher_daily_risk ), publisher_daily_risk[risk_band] = "High" )

// validation: possible only because the synthetic data is labelled
True Fraud = CALCULATE ( [Transactions], scored_transactions[is_fraud] = 1 )
Caught = CALCULATE ( [Transactions], scored_transactions[is_fraud] = 1, scored_transactions[flagged] = 1 )
Precision = DIVIDE ( [Caught], [Flagged Txns] )
Recall = DIVIDE ( [Caught], [True Fraud] )

Rule Hits =
VAR r = SELECTEDVALUE ( Rules[Rule] )
RETURN
    SWITCH ( r,
        "click_injection", CALCULATE ( [Transactions], scored_transactions[click_injection] = TRUE () ),
        "ip_burst", CALCULATE ( [Transactions], scored_transactions[ip_burst] = TRUE () ),
        "msisdn_velocity", CALCULATE ( [Transactions], scored_transactions[msisdn_velocity] = TRUE () ),
        "device_farm", CALCULATE ( [Transactions], scored_transactions[device_farm] = TRUE () ),
        "night_spike", CALCULATE ( [Transactions], scored_transactions[night_spike] = TRUE () )
    )
```

For `Rule Hits`, create a `Rules` table with **Enter data** and one column, `Rule`, listing the 5 rule names. If Power Query loaded the rule columns as 1/0 instead of True/False, replace `TRUE ()` with `1`.

## 4. Pages

**Page 1: Fraud Overview**
- Cards: Transactions, Flagged Txns, Flag Rate, Revenue at Risk, High Risk Publisher Days.
- Line: Flagged Txns and Transactions by `dim_date[Date]`.
- Bar: Rule Hits by `Rules[Rule]`, which shows the fraud mix.
- Column: Flagged Txns by hour. Add a column `hour = HOUR ( scored_transactions[timestamp] )` to see the night spikes.

**Page 2: Publisher Risk**
- Matrix (heatmap): rows = `publisher_id`, columns = `date`, values = Avg of `anomaly_score`, with a background colour scale from white to red. Risky publishers show up as red rows.
- Scatter: X = `ip_reuse_ratio`, Y = `median_click_sec`, details = `publisher_id`, legend = `risk_band`.
- Table from `alerts`: date, publisher_id, flagged_txns, revenue_at_risk_usd, top_reasons, sorted by flagged_txns.

**Page 3: Transaction Drill-through**
- Table: txn_id, timestamp, msisdn, publisher_id, ip_address, device_id, click_to_sub_sec, risk_score, reasons.
- Set up **drill-through** on `publisher_id`, so right-clicking a publisher on Page 2 opens its transactions here.

**Page 4: Model Quality**
- Cards: Precision, Recall.
- Bar: Recall by `fraud_type`, using `Caught / True Fraud` with `fraud_type` on the axis and a filter of `is_fraud = 1`.
- Text box: explain the trade-off. A lower threshold catches more fraud but flags more genuine users.

## 5. Finish

Add conditional formatting (red for High), sync slicers for date and operator, and save screenshots to `screenshots/dashboard.png` for the README.
