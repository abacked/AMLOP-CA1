# Joshua's Trust & Safety analytics

Implementation: `src/amlop_ca1/analytics_abacked.py`. Issues: #44, #45, #46 and #47.
This component reads the current database every time it runs. It does not train
models, alter source data or use customer-history fields as predictors.

## Three operational questions

| Query | Measures and decision use | Important limits |
| --- | --- | --- |
| Payment exposure, within country | Orders, labelled orders, fraud orders, observed fraud order value (SGD), label coverage, fraud rate and its Wilson 95% interval. Rank absolute exposure as well as rate to allocate investigation capacity. | Payment method is associated with fraud; it is not demonstrated to cause it. Observed order value is not realised loss or refund-adjusted loss. |
| Order-value bands, within country | The same denominators across zero, 0–24.99, 25–49.99, 50–99.99, 100–249.99 and 250+ SGD. Compare likely review volume and risk before adopting a high-value rule. | All positive values below 25 belong in the first positive band; endpoints are half-open. A high-rate tiny group is not automatically the highest operational priority. |
| Weekly country trends | Monday-start weeks, rates, counts and label coverage. Watch for a country whose risk or workload changes across recent weeks. | First/last weeks may be partial. A missing week means no observations, not zero fraud. Label lag/coverage and source composition can create apparent drift. |

All joins use `(country_code, order_id)`, not bare IDs. The fraud denominator is
**labelled orders**, including both fraud and non-fraud. Unlabelled orders remain
in total order counts/coverage but never become assumed non-fraud. No customer
or order identifiers are exposed in reports. Counts below 20 labels are flagged;
confidence intervals do not remove label-selection bias or establish causality.
The assignment appendix specifies order value in SGD.

The default scope is the **latest 56 observed calendar days**, ending at the
maximum dated order in the current database, rather than the laptop's date.
`--as-of YYYY-MM-DD` optionally fixes the last included day for comparison.
The SQL interval is start-inclusive/end-exclusive. Undated orders are counted
and reported as excluded. Each execution uses one consistent, read-only MySQL
snapshot for all three queries; the report states both its generation time and
the latest source date so stale source data is visible.
With the supplied base batch, that latest date is in 2023: the charts describe
that historical window, not fraud risk in November 2026. Later loaded batches
advance the analysis window on the next execution.

## Run against the team's RDS

Install `requirements.txt` and configure the existing `DB_*` values privately in
the ignored `.env`, using the team's SELECT-only analytics user and RDS CA
bundle. Do not put passwords, signed URLs, access keys or connection strings in
GitHub, screenshots or reports. Use the existing database connection/TLS helper.
An unavailable database fails the flow; there is no silent CSV fallback.

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = 'src'
$env:PREFECT_SERVER_ANALYTICS_ENABLED = 'false'
python -m prefect server start --host 127.0.0.1 --port 4200
```

In a second terminal:

```powershell
$env:PYTHONPATH = 'src'
$env:PREFECT_API_URL = 'http://127.0.0.1:4200/api'
python -m amlop_ca1.analytics_abacked --days 56
```

The Prefect UI is `http://127.0.0.1:4200`. The flow logs all three aggregate result
tables and their interpretations. Open
`reports/generated/analytics-abacked/analytics_abacked.html` for the self-contained
report; three aggregate CSVs and three PNG charts are saved alongside it. HTML
embeds the charts so sharing the report does not break image references. Output
is ignored by Git, and a fresh run overwrites it with current results.

To make a local deployment selectable in Prefect's UI, run in the second terminal:

```powershell
python -m amlop_ca1.analytics_abacked --serve --days 56
```

Keep that process running, then trigger `abacked-analytics` from the UI. Linux
uses `export PYTHONPATH=src` and `export PREFECT_API_URL=...` with the same Python
commands. Do not enable the optional AWS Prefect deployment before the core
individual flow is verified.

## Validation and submission evidence

`tests/test_analytics_abacked.py` checks labelled-only denominators, missing labels,
uncertainty, small samples, date bounds, parameterized/composite-key query
contracts, empty reports and rollback. Its opt-in MySQL tests execute the actual
SQL on synthetic orders in an isolated loopback database and confirm a second
invocation sees a committed label change. They never use production `DB_*`
configuration or contact RDS. Enable them with the existing `MYSQL_TEST_*`
variables and a `test_amlop_*` database base name.

Final local validation: **15 analytics tests passed**, within the full **195-test** suite with warnings treated as errors,
including the two actual-MySQL checks on **MySQL 8.0.44**. This is not an RDS
verification. Any full-base preview is explicitly labelled **LOCAL BASE-DATA
PREVIEW**, with the actual source dates. Do not submit it as proof of RDS access.

Before closing #44–#47 or submitting:

1. Run the flow against the team's RDS SELECT-only connection with verified TLS.
2. Retain the actual Prefect run record, query tables, HTML and elapsed time;
   verify that it meets the three-minute interview target on the intended laptop.
3. Repeat after a permitted new batch; confirm the latest date and outputs change.
4. Review the three interpretations and their limitations before the interview.

No private RDS settings were available when this component was prepared. The
remaining live-access check is explicit; local synthetic results do not replace it.
