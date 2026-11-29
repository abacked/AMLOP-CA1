# Interview demo runbook (group pipeline)

Goal: the tutor hands over URLs for `customers_XXX.csv`, `orders_XXX.csv` and `labels_XXX.csv`. The pipeline puts the new data into RDS and retrains all models, with results visible in MLflow, within 3 minutes. Never download or process the tutor's files before the interview slot.

## The day before

1. Start the AWS Academy Learner Lab. Start `amlop-team7-db` if it is stopped (it auto-starts after 7 days anyway) and check the Elastic Beanstalk MLflow environment is green.
   Open the MLflow URL from the demo laptop and confirm it loads. Port 80 only allows team IPs, so if the laptop's public IP has changed, update its rule in the EB security group first.
2. On the demo laptop, from the repository root:
   ```bash
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   export PYTHONPATH=src              # Windows PowerShell: $env:PYTHONPATH="src"
   python -m amlop_ca1.db             # TLS connection + row counts (no endpoint shown)
   python -m amlop_ca1.mlflow_smoke   # MLflow server end-to-end check
   ```
3. If the base data is not in RDS yet: `python -m amlop_ca1.pipeline --batch base`. The flow skips it if it is already loaded.
4. Rehearse with a synthetic batch (never the tutor's data) in a **separate database and experiment**, so synthetic rows never reach `fraud_detection` or the real model registry:
   ```sql
   CREATE DATABASE fraud_rehearsal CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin;  -- once, in Workbench
   ```
   ```bash
   python scripts/make_rehearsal_batch.py --suffix rehearsal1 --orders 50000 --out data/rehearsal
   export DB_NAME=fraud_rehearsal MLFLOW_EXPERIMENT_NAME=amlop-ca1-rehearsal MLFLOW_MODEL_NAME=amlop-fraud-rehearsal
   python -m amlop_ca1.pipeline --batch base                                # base into the rehearsal DB
   python -m amlop_ca1.pipeline --batch rehearsal1 --data-dir data/rehearsal
   unset DB_NAME MLFLOW_EXPERIMENT_NAME MLFLOW_MODEL_NAME                    # back to the real settings
   ```
   Shell variables override `.env`. Check the run in MLflow (filter `tags.etl_run = 'etl-rehearsal1-...'`) and the report in `reports/generated/`. Time the second command: that is the demo path.
5. Optional, for a nicer view: run `prefect server start` in a second terminal and `export PREFECT_API_URL=http://127.0.0.1:4200/api`, so flow runs and the report artifact show in the Prefect UI at http://127.0.0.1:4200.

## At the interview (target under 3 minutes)

Have open: a terminal at the repo root, the MLflow UI (experiment `amlop-ca1-fraud`, Models → `amlop-fraud-detector`) and MySQL Workbench connected to `fraud_detection`.

1. Paste the tutor's URLs:
   ```bash
   python -m amlop_ca1.pipeline --batch <XXX> --url-prefix <folder URL ending in />
   # or
   python -m amlop_ca1.pipeline --batch <XXX> --customers-url <url> --orders-url <url> --labels-url <url>
   ```
2. While it runs, point out the log lines: download, cleaning messages (rejected rows and why), staged load, inserted/quarantined counts, then each model's training time and run id.
3. **New data in the database** (Workbench):
   ```sql
   SELECT batch_suffix, status, attempt_count, started_at, completed_at FROM ingestion_batches ORDER BY created_at;
   SELECT b.batch_suffix, s.source_table, s.input_rows, s.accepted_rows, s.rejected_rows
     FROM batch_sources s JOIN ingestion_batches b USING (batch_id) ORDER BY b.created_at, s.source_table;
   SELECT source_table, reason, COUNT(*) FROM rejected_rows r JOIN ingestion_batches b USING (batch_id)
     WHERE b.batch_suffix = '<XXX>' GROUP BY 1, 2;
   SELECT COUNT(*) FROM orders o JOIN ingestion_batches b USING (batch_id) WHERE b.batch_suffix = '<XXX>';
   ```
4. **New experiments in MLflow**: refresh the experiment and filter `tags.etl_run = '<etl run printed at the end>'`. There are four runs (two per student) with run names starting with that ETL run. Compare them on `valid_pr_auc`. Under Models, `@champion` and `@challenger` point at this run's top two.
5. Show `reports/generated/<etl_run>.md` (or the Prefect artifact).

## If something goes wrong

| Symptom | Fix |
| --- | --- |
| `DB_SSL_CA file not found` | Run `python scripts/configure_env.py` again; it re-downloads the bundle |
| Timeout connecting to RDS | Learner Lab session expired or the DB is stopped; check the security group allows your current public IP on 3306 |
| `batch ... is already running` | A previous run was killed mid-load. Run the `UPDATE` printed in the message, then re-run |
| Download fails | The ETL retries 3 times. If the URL needs a browser, download the files into `data/` and use `--batch <XXX> --data-dir data` |
| MLflow `403` / connection refused | Check `MLFLOW_TRACKING_URI` in `.env`, the EB environment health, and that `ALLOWED_HOSTS` includes the EB CNAME (see [mlflow-server.md](mlflow-server.md)) |
| Need to retrain without new data | `python -m amlop_ca1.pipeline --batch <XXX> --retrain-if-unchanged` |

Each individual Prefect analytics flow is separate and owned by each student (PBI-10/11).
