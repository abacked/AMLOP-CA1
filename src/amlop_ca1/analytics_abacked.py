"""Joshua's current-database Trust & Safety analyses and repeatable Prefect flow.

Run ``PYTHONPATH=src python -m amlop_ca1.analytics_abacked --days 56`` after
configuring the team's SELECT-only RDS account in local environment variables.
No credentials, customer identifiers or order identifiers are written to reports.
"""

import argparse
import base64
from datetime import date, datetime, timedelta, timezone
from html import escape
import logging
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
import seaborn as sns

from amlop_ca1 import db

LOG = logging.getLogger(__name__)
MIN_LABELLED = 20
VALUE_BANDS = ("zero", "0–24.99", "25–49.99", "50–99.99", "100–249.99", "250+")
VALUE_CASE = """CASE WHEN o.order_value = 0 THEN 'zero'
 WHEN o.order_value < 25 THEN '0–24.99' WHEN o.order_value < 50 THEN '25–49.99'
 WHEN o.order_value < 100 THEN '50–99.99'
 WHEN o.order_value < 250 THEN '100–249.99' ELSE '250+' END"""
METRICS = """COUNT(*) AS orders, COUNT(l.is_fraud) AS labelled_orders,
 SUM(CASE WHEN l.is_fraud=1 THEN 1 ELSE 0 END) AS fraud_orders,
 SUM(CASE WHEN l.is_fraud=1 THEN o.order_value ELSE 0 END) AS fraud_order_value_sgd,
 SUM(CASE WHEN l.is_fraud IS NOT NULL THEN o.order_value ELSE 0 END) AS labelled_value_sgd"""
JOINS = """FROM orders o LEFT JOIN labels l
 ON l.country_code=o.country_code AND l.order_id=o.order_id
 WHERE o.order_date >= %s AND o.order_date < %s"""
QUERIES = {
    "payment_exposure": f"""SELECT o.country_code,
        COALESCE(o.payment_method, '(missing)') AS segment, {METRICS}
        {JOINS} GROUP BY o.country_code, segment""",
    "value_bands": f"""SELECT o.country_code, {VALUE_CASE} AS segment, {METRICS}
        {JOINS} GROUP BY o.country_code, segment""",
    "weekly_trends": f"""SELECT o.country_code,
        DATE_SUB(o.order_date, INTERVAL WEEKDAY(o.order_date) DAY) AS segment, {METRICS}
        {JOINS} GROUP BY o.country_code, segment ORDER BY segment, o.country_code""",
}
QUESTIONS = {
    "payment_exposure": "Where is confirmed fraud order-value exposure concentrated by payment method and country?",
    "value_bands": "How do fraud rate and review volume differ by order-size band within each country?",
    "weekly_trends": "Which countries show recent changes in observed weekly fraud rates and label coverage?",
}


def window(as_of, days):
    if not isinstance(days, int) or isinstance(days, bool) or not 1 <= days <= 3650:
        raise ValueError("days must be an integer between 1 and 3650")
    if pd.isna(as_of):
        raise ValueError("No dated orders available for analytics")
    end = pd.Timestamp(as_of).date()
    return end - timedelta(days=days - 1), end + timedelta(days=1)


def enrich(frame):
    """Use labelled orders as the fraud denominator, never unlabeled orders."""
    result = frame.copy()
    for column in ("orders", "labelled_orders", "fraud_orders", "fraud_order_value_sgd", "labelled_value_sgd"):
        result[column] = pd.to_numeric(result[column], errors="raise")
    n = result["labelled_orders"].to_numpy(dtype=float)
    k = result["fraud_orders"].to_numpy(dtype=float)
    if ((k < 0) | (k > n) | (n > result["orders"])).any():
        raise ValueError("Inconsistent analytical counts")
    p = np.divide(k, n, out=np.full(len(n), np.nan), where=n > 0)
    z = 1.959963984540054
    safe = np.where(n > 0, n, np.nan)
    centre = (p + z*z/(2*safe)) / (1 + z*z/safe)
    radius = z*np.sqrt(p*(1-p)/safe + z*z/(4*safe*safe)) / (1 + z*z/safe)
    result["fraud_rate_pct"] = p * 100
    result["rate_ci_low_pct"] = np.maximum(0, centre-radius) * 100
    result["rate_ci_high_pct"] = np.minimum(1, centre+radius) * 100
    result["label_coverage_pct"] = np.divide(
        n*100, result["orders"], out=np.full(len(n), np.nan), where=result["orders"].to_numpy() > 0)
    result["small_sample"] = n < MIN_LABELLED
    return result


def read_analyses(connection, days=56, as_of=None):
    """Read a consistent fresh snapshot; the caller owns the connection.

    Analytics only issue SELECTs inside an explicitly read-only transaction.
    The window ends at the latest dated order unless an as-of date is supplied.
    All SQL values are bound parameters, not interpolated configuration.
    """
    window(date.today(), days)  # validate before opening a transaction
    try:
        with connection.cursor() as cursor:
            cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            cursor.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
            cursor.execute("SELECT MIN(order_date), MAX(order_date), COUNT(*), SUM(order_date IS NULL) FROM orders")
            earliest, latest, total_orders, undated_orders = cursor.fetchone()
            if latest is None:
                raise ValueError("No dated orders available for analytics")
            start, end = window(as_of if as_of is not None else latest, days)
            tables = {}
            for name, sql in QUERIES.items():
                cursor.execute(sql, (start, end))
                columns = [column[0] for column in cursor.description]
                tables[name] = enrich(pd.DataFrame(cursor.fetchall(), columns=columns))
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    metadata = {"window_start":str(start), "window_end_exclusive":str(end),
                "latest_order_date":str(latest), "earliest_order_date":str(earliest),
                "stored_orders":int(total_orders), "undated_orders_excluded":int(undated_orders or 0),
                "generated_utc":datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return tables, metadata


def findings(name, table):
    if table.empty:
        return "No dated orders fall inside this window. No rate or ranking is inferred."
    reliable = table.loc[~table.small_sample & table.fraud_rate_pct.notna()]
    coverage = table.labelled_orders.sum() / table.orders.sum() * 100
    prefix = f"Label coverage in this query is {coverage:.1f}%. "
    if reliable.empty:
        return prefix + "Every segment has fewer than 20 labelled orders; avoid ranking small samples as reliable risk estimates."
    if name == "payment_exposure":
        row = reliable.sort_values("fraud_order_value_sgd", ascending=False).iloc[0]
        return prefix + f"Among segments with at least 20 labels, {row.country_code} / {row.segment} has the largest observed fraud order-value exposure (SGD {row.fraud_order_value_sgd:,.2f}; {int(row.fraud_orders):,} fraud orders). Use volume and label coverage alongside rate to allocate review capacity."
    if name == "value_bands":
        row = reliable.sort_values("fraud_rate_pct", ascending=False).iloc[0]
        return prefix + f"The highest observed rate among adequately labelled bands is {row.country_code} / SGD {row.segment}: {row.fraud_rate_pct:.1f}% ({int(row.fraud_orders):,}/{int(row.labelled_orders):,}). A high rate alone does not establish enough volume or value to justify a blanket blocking rule."
    changes = []
    for country, rows in reliable.groupby("country_code"):
        rows = rows.assign(week=pd.to_datetime(rows.segment)).sort_values("week")
        if len(rows) >= 2:
            previous, current = rows.iloc[-2], rows.iloc[-1]
            if (current.week-previous.week).days == 7:
                changes.append((abs(current.fraud_rate_pct-previous.fraud_rate_pct), country, previous, current))
    detail = "No adjacent weeks with at least 20 labels each are available for a stable comparison. "
    if changes:
        _, country, previous, current = max(changes, key=lambda item:item[0])
        detail = (f"Among each country's latest adjacent adequately labelled weeks, {country} has the largest absolute observed change: "
                  f"{previous.fraud_rate_pct:.1f}% to {current.fraud_rate_pct:.1f}% "
                  f"({current.fraud_rate_pct-previous.fraud_rate_pct:+.1f} percentage points). ")
    return prefix + detail + "Compare trajectories and sample counts before changing review priorities. Boundary weeks may be partial, missing weeks are not zero fraud, and changing label coverage can mimic a change in fraud risk."


def render_report(tables, metadata, output_dir, source="Configured MySQL database"):
    """Write a self-contained HTML report and aggregate CSVs without raw IDs."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    sections = []
    for name, table in tables.items():
        fig, axis = plt.subplots(figsize=(11, 5))
        if table.empty:
            axis.text(.5, .5, "No data in this window", ha="center", va="center")
        elif name != "payment_exposure" and not table.fraud_rate_pct.notna().any():
            axis.text(.5, .5, "No labelled orders: fraud rate is unknown", ha="center", va="center")
        elif name == "payment_exposure":
            view = table.sort_values("fraud_order_value_sgd", ascending=False).head(12).copy()
            view["country / payment"] = view.country_code.astype(str) + " / " + view.segment.astype(str)
            sns.barplot(data=view, y="country / payment", x="fraud_order_value_sgd", ax=axis, color="#356da8", errorbar=None)
            axis.set_xlabel("Observed fraud order value (SGD); not net loss")
        elif name == "value_bands":
            sns.barplot(data=table, x="segment", y="fraud_rate_pct", hue="country_code", order=VALUE_BANDS, ax=axis, errorbar=None)
            axis.set(xlabel="Order value band (SGD)", ylabel="Fraud / labelled orders (%)")
        else:
            view = table.copy()
            # ISO strings preserve time order without Matplotlib's NumPy date-unit
            # conversion (which warns with the pinned NumPy 2.5 release).
            view["week_start"] = pd.to_datetime(view.segment).dt.strftime("%Y-%m-%d")
            sns.lineplot(data=view, x="week_start", y="fraud_rate_pct", hue="country_code", marker="o", ax=axis, errorbar=None)
            axis.tick_params(axis="x", rotation=35)
            axis.set(xlabel="Week beginning Monday (boundary weeks may be partial)", ylabel="Fraud / labelled orders (%)")
        axis.set_title(QUESTIONS[name], wrap=True)
        fig.tight_layout()
        chart = destination / f"{name}.png"
        fig.savefig(chart, dpi=150)
        plt.close(fig)
        table.to_csv(destination / f"{name}.csv", index=False)
        encoded = base64.b64encode(chart.read_bytes()).decode("ascii")
        sections.append(f"<section><h2>{escape(QUESTIONS[name])}</h2><p>{escape(findings(name,table))}</p>"
                        f'<img alt="{escape(name)}" src="data:image/png;base64,{encoded}">'
                        + table.to_html(index=False, escape=True, float_format=lambda value:f"{value:,.2f}") + "</section>")
    details = " ".join(f"{escape(str(key))}: {escape(str(value))}." for key,value in metadata.items())
    html = ("<!doctype html><html lang='en'><meta charset='utf-8'><title>Joshua — Trust &amp; Safety analytics</title>"
            "<style>body{font:16px system-ui;margin:32px;color:#183047}img{max-width:100%}table{border-collapse:collapse;font-size:12px}td,th{padding:5px;border:1px solid #ccd}section{margin:36px 0;overflow:auto}h1{color:#174c79}</style>"
            f"<h1>Trust &amp; Safety operational analytics</h1><p><strong>Source: {escape(source)}</strong></p><p>{details}</p>"
            "<p>Fraud rate = fraud-labelled orders / all labelled orders, including both fraud and non-fraud. Unlabelled orders are excluded from that denominator and reported through label coverage. Rates are descriptive associations, not causal effects or model predictions. Order value is SGD per the supplied specification; fraud order-value exposure is not realised financial loss. Groups with fewer than 20 labels are flagged; Wilson 95% intervals in the tables describe sampling uncertainty and do not correct selection bias. No customer-history fields are used.</p>"
            + "".join(sections) + "</html>")
    path = destination / "analytics_abacked.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


@task(name="refresh-joshua-rds-queries", cache_policy=NO_CACHE)
def refresh_queries(days=56, as_of=None):
    with db.connect() as connection:
        return read_analyses(connection, days, as_of)


@task(name="publish-joshua-analytics", cache_policy=NO_CACHE)
def publish(tables, metadata, output_dir):
    logger = get_run_logger()
    for name, table in tables.items():
        logger.info("%s\n%s", QUESTIONS[name], table.to_string(index=False))
        logger.info("%s", findings(name,table))
    return render_report(tables, metadata, output_dir)


@flow(name="abacked-business-analytics", log_prints=True)
def analytics_flow(days=56, as_of=None, output_dir="reports/generated/analytics-abacked"):
    started = time.perf_counter()
    tables, metadata = refresh_queries(days, as_of)
    report = publish(tables, metadata, output_dir)
    seconds = time.perf_counter()-started
    get_run_logger().info("Refreshed all three analyses in %.2fs; report: %s",seconds,report)
    return {"report":report, "seconds":round(seconds,2), "metadata":metadata}


def main():
    parser = argparse.ArgumentParser(description="Refresh Joshua's RDS insights and charts through Prefect")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--days", type=int, default=56)
    parser.add_argument("--as-of", help="Optional last included order date, YYYY-MM-DD")
    parser.add_argument("--output-dir", default="reports/generated/analytics-abacked")
    parser.add_argument("--serve", action="store_true", help="Serve the flow for local Prefect UI runs")
    args = parser.parse_args()
    db.load_dotenv(args.env_file)
    if args.serve:
        analytics_flow.serve(name="abacked-analytics", parameters={"days":args.days,"as_of":args.as_of,"output_dir":args.output_dir})
    else:
        print(analytics_flow(args.days,args.as_of,args.output_dir))


if __name__ == "__main__":
    main()
