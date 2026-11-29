# Automated ETL and retraining pipeline — PBI-04 / PBI-08

One Prefect flow takes a new batch from files or URLs to the database, retrains every team model on old and new data, logs the runs to MLflow, registers the two best models and writes a report.

```
customers_XXX.csv ┐                     ┌─────────────┐   labelled orders   ┌──────────────────────┐
orders_XXX.csv    ├─ download/read ──►  │ cleaning.py │ ──► MySQL (RDS) ──► │ train_rz23 v1, v2    │──► MLflow runs
labels_XXX.csv    ┘   hash manifest     │  + etl.py   │   staging, checks   │ train_abacked v1, v2 │    tag etl_run
                                        └─────────────┘   rejected_rows     └──────────────────────┘
                                                                                      │
                                       reports/generated/<etl_run>.md  ◄── compare ──► registry @champion/@challenger
```

## Code

| Module | Responsibility |
| --- | --- |
| `src/amlop_ca1/db.py` | Connection settings from `.env`/environment, TLS enforcement, schema bootstrap, connection check CLI |
| `src/amlop_ca1/etl.py` | Fetch (local folder, URL prefix or three URLs), hash, clean, stage and load one batch; read labelled orders back for training |
| `src/amlop_ca1/pipeline.py` | Prefect flow `fraud-etl-retrain`: load → read → train all models → compare/register → report |
| `src/amlop_ca1/registry.py` | Rank runs, register top two, set `champion`/`challenger` aliases, manual promotion |
| `scripts/configure_env.py` | Creates `.env`, downloads the RDS CA bundle, hidden prompts for the endpoint and credentials |
| `scripts/make_rehearsal_batch.py` | Builds a synthetic batch from base data for rehearsing the demo |

No resource configuration is hard-coded. The database endpoint, port, user, password, CA path and MLflow URL all come from `.env` or environment variables (see `.env.example`).

## Running it

```bash
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/configure_env.py                          # once per machine
export PYTHONPATH=src                                     # Windows PowerShell: $env:PYTHONPATH="src"

python -m amlop_ca1.db --apply-schema                     # TLS check + create tables
python -m amlop_ca1.pipeline --batch base                 # first load of the base files (data/)

# at the demo: the tutor gives a folder URL and suffix, or three file URLs
python -m amlop_ca1.pipeline --batch <suffix> --url-prefix <https://.../>
python -m amlop_ca1.pipeline --batch <suffix> --customers-url <url> --orders-url <url> --labels-url <url>
```

Other entry points:

- `python -m amlop_ca1.etl --batch <suffix> [--url-prefix ...]` loads without retraining.
- `python -m amlop_ca1.registry --batch base` ranks the base runs and registers the top two; `--promote-run <run_id>` applies the team's choice at the scrum review.
- Every pipeline run moves `@champion` and `@challenger` to the top two runs of that ETL run. After the team promotes a different model with `registry --promote-run`, run later batches with `pipeline --no-promote` (the runs are still logged and ranked in the report) so the agreed champion stays in place until the next review.
- `python -m amlop_ca1.pipeline --serve` keeps a Prefect deployment running so a batch can be started from the Prefect UI with parameters. Start `prefect server start` in another terminal first and set `PREFECT_API_URL=http://127.0.0.1:4200/api`; without a server the flow runs on a temporary local Prefect API.

## How a batch is loaded

The batch protocol in [database.md](database.md) is implemented in `etl.run_etl`:

1. **Identity.** The SHA-256 of each raw file gives a manifest hash. A manifest that already succeeded is skipped, so re-running a command or retrying after a network error never duplicates data. A failed manifest is retried under the same `batch_id`, with `attempt_count` increased.
2. **Cleaning.** Each file goes through the same `clean_customers`, `clean_orders` and `clean_labels` used in the EDA notebook. Values the database would refuse (IDs over 128 characters or non-ASCII) are rejected, never truncated.
3. **Staging.** Cleaned rows go into temporary tables with the same column types and CHECK constraints as the real ones. With `ETL_LOAD_METHOD=auto` this uses `LOAD DATA LOCAL INFILE` when the server allows it and batched INSERTs otherwise. Both paths were checked to give identical tables (row counts and CRC32 checksums matched on the full base load).
4. **Comparison with stored data.**
   - Orders: new rows are inserted, identical rows are no-ops, rows that differ from a stored order are quarantined.
   - Customers: rows are "last 50 days" activity snapshots, so a newer snapshot replaces the stored values. The first `batch_id` is kept for lineage. This changes the earlier "quarantine customer changes" proposal; quarantining would have rejected the labels of every returning customer whose counts moved.
     Because the latest load always wins, load batches in date order. Re-loading an older batch with `--force-reload`, or loading batches out of order, replaces newer customer snapshots with older ones; if that happens, reload the newest batch afterwards with `--force-reload`.
   - Labels: inserted only if the order and customer exist (in this batch or an earlier one). Conflicting labels, labels whose order was quarantined in this batch and labels with no parent are rejected.
5. **Accounting.** Every rejected source row is stored in `rejected_rows` with its zero-based row number and reason. `batch_sources` records input, accepted and rejected counts per file (input = accepted + rejected).
6. **Transaction.** All data for one batch commits together. On any error the data is rolled back and the batch is marked `failed` with a short message. URLs and credentials are stripped from that message.

Orders without labels are still stored, so the tables can also hold orders that have not been labelled yet.

## Training on old + new data

`etl.read_training_frame` joins `labels` and `orders` in the database, so each retraining uses every labelled order loaded so far. Each module uses the same date split (70/15/15 by order date) and the same metric names, so runs can be compared directly. Run names are `etl-<suffix>-<UTC time>-<contributor>-<version>`, and the tag `etl_run` filters one pipeline run in the MLflow UI (`tags.etl_run = 'etl-...'`).

To add a model version, add `(module, version)` to `TEAM_MODELS` in `pipeline.py`. The module needs `CONTRIBUTOR` and a `train(df, version, run_name, batch, device)` that logs one MLflow run with the shared metric names.

## Outputs for the team

- **Database:** `customers`, `orders`, `labels`, plus `ingestion_batches`, `batch_sources` and `rejected_rows` for lineage.
- **MLflow:** one run per model per pipeline run, and the registered model `amlop-fraud-detector` with `@champion` and `@challenger` aliases.
- **Prefect UI:** task logs, including the model ranking table, and a `fraud-pipeline-report` Markdown artifact.
- **Files:** `reports/generated/<etl_run>.md` (git-ignored).

## Measured on 29 Nov 2026 (local MySQL 8.4.13 in Docker, 4 CPU cores)

| Step | Time |
| --- | --- |
| Base load, LOAD DATA path: 901,312 customers, 949,889 orders, 950,318 labels | 2 min 11 s |
| Base load, INSERT path | 6 min 17 s |
| Synthetic 50k-order rehearsal batch, served over HTTP: download, load, read 999,828 labelled orders, train 4 models, register, report | 51 s in the flow (62 s including start-up) |
| Same rehearsal batch again (already loaded, skipped) | 6 s |

Base load outcome: 949,888 orders, 901,312 customers and 949,871 labels stored. 1 order was rejected (missing value or item count) and 447 labels were rejected (445 reason records for no matching order and 14 for no matching customer; some labels have both). Times over the internet to RDS will be longer than this local run. The base load happens once before the demo; only the new batch is loaded during the demo.

## Tests

`tests/test_etl.py` covers the helpers and, against a disposable local MySQL, both load paths, reruns, quarantines, customer refresh, label parent checks, failure with rollback and retry, and a missing column. `tests/test_registry_pipeline.py` runs the whole Prefect flow on a synthetic batch with a temporary MLflow store. See [database.md](database.md#local-validation-and-remaining-live-checks) for the `MYSQL_TEST_*` variables; CI starts a MySQL 8.4 service and runs them on every push.
