# Deployment and troubleshooting runbook (#58)

How to set up, run and check the team services. For IT managers and both team members. The detailed guides are `docs/database.md` (RDS), `docs/mlflow-server.md` (MLflow on Elastic Beanstalk), `docs/etl-pipeline.md` (ETL and retraining) and `docs/demo-runbook.md` (interview steps). MLflow storage on RDS and S3 is in `docs/mlflow-architecture.md` and `docs/mlflow-durability.md` (PR #77). This page is the overview and the first place to look when something breaks.

## Services

| Service | Where | Owner task |
| --- | --- | --- |
| RDS MySQL `amlop-team7-db`, database `fraud_detection` | us-east-1. Only team IPs can connect, TLS required | #22, #23 |
| MLflow tracking server and model registry | Docker on Elastic Beanstalk (`amlop-team7-mlflow-env`, t3.medium). Port 80 only allows team IPs. Records in the RDS database `mlflow`, model files in a private S3 bucket | #26, #28, #42 |
| ETL and retraining | Prefect flow `fraud-etl-retrain` (`python -m amlop_ca1.pipeline`), run from a team laptop | #24, #25, #36 |
| Individual analytics | Each student's Prefect flow on their own laptop | #47, #52 |

## Configuration

All resource settings come from environment variables; nothing is hard-coded or committed. Copy `.env.example` to `.env` (ignored by Git) and fill it in privately, or run `python scripts/configure_env.py`, which also downloads the RDS CA bundle.

| Variable | Used by | Value |
| --- | --- | --- |
| `DB_HOST`, `DB_PORT` | ETL, analytics | The RDS endpoint, `3306` |
| `DB_NAME`, `DB_USER`, `DB_PASSWORD` | ETL, analytics | `fraud_detection`; the ETL user can write, the analytics users are read-only |
| `DB_SSL_CA` | ETL, analytics | Full path to the AWS RDS CA bundle (`global-bundle.pem`) |
| `DB_SSL_VERIFY_CERT`, `DB_SSL_VERIFY_IDENTITY` | ETL | `true`: check the certificate and the RDS hostname |
| `MLFLOW_TRACKING_URI` | Training, comparison, smoke test | The Elastic Beanstalk URL |
| `MLFLOW_EXPERIMENT_NAME` | Training, comparison | `amlop-ca1-fraud` |
| `MLFLOW_MODEL_NAME` | Registry | `amlop-fraud-detector` |

## Access from a new network

RDS (port 3306) and MLflow (port 80) only accept the team's public IPs. Before working from another Wi-Fi, mobile data or a VPN, and before the interview:

1. Check the current IP: `curl https://checkip.amazonaws.com`.
2. If it changed, the owner of the AWS account adds it as a `/32` rule to the RDS security group (3306) and the Elastic Beanstalk security group (80).

## RDS

Health check from the repo root (prints the TLS cipher and row counts, never the endpoint):

```bash
PYTHONPATH=src python -m amlop_ca1.db
```

Or in MySQL Workbench: SSL "Require and Verify Identity" with the CA bundle as the CA file, then

```sql
SELECT VERSION(), DATABASE(), CURRENT_USER();
SHOW SESSION STATUS LIKE 'Ssl_cipher';
SELECT batch_suffix, status, completed_at FROM ingestion_batches;
```

The tables are created from `infra/schema.sql` (safe to repeat; the ETL applies it before each load).

## MLflow on Elastic Beanstalk

Deployed with `infra/mlflow/deploy_eb.sh` (service role `LabRole`, instance profile `LabInstanceProfile`). Health check from a laptop:

```bash
PYTHONPATH=src python -m amlop_ca1.mlflow_smoke
```

It checks the server is reachable, logs a run, confirms the artifacts are stored on the server, reloads the model, registers it and loads it through the registry, then cleans up. To check persistence, run it with `--keep`, restart or redeploy the environment, then run it with `--check-kept`.

Storage (#41, #42): the runs, metrics and model registry are in a separate RDS database `mlflow`, and the model files are in a private, versioned, encrypted S3 bucket under `mlflow/`. Nothing is kept on the instance's disk, so runs and models survive a restart and a replacement of the instance (both checked on 30 Nov in #43). Evidence: `docs/mlflow-durability.md`.

The settings are private Elastic Beanstalk environment properties, never in the image or in Git. `infra/mlflow/durable.env.example` lists them with placeholders, and `deploy_eb.sh` passes them on:

- `MLFLOW_BACKEND_STORE_URI`: `mysql+pymysql://<user>:<password>@<rds-endpoint>:3306/mlflow?ssl_ca=<CA path>&ssl_check_hostname=true`
- `MLFLOW_ARTIFACTS_DESTINATION`: `s3://<bucket>/mlflow`
- `MLFLOW_REQUIRE_DURABLE_STORAGE=true`: the server refuses to start without RDS and S3, instead of quietly using its disk

The MLflow database user can only read and write `mlflow.*` and cannot reach `fraud_detection`. S3 access comes from `LabInstanceProfile`, so there are no AWS keys in the image. Check the settings before a deploy (offline, it does not connect to AWS):

```bash
python infra/mlflow/storage_preflight.py --deployment
```

## New data batch

When the tutor gives the three URLs:

```bash
PYTHONPATH=src python -m amlop_ca1.pipeline --batch <batch> --url-prefix <folder URL ending in />
# or one URL per file
PYTHONPATH=src python -m amlop_ca1.pipeline --batch <batch> --customers-url <url> --orders-url <url> --labels-url <url>
```

The flow downloads and hashes the files (a batch that already loaded is skipped), cleans them with `cleaning.py`, loads them into RDS in one transaction, retrains every team model on old plus new data, registers the top two as `@champion` and `@challenger`, and writes a report. Runs are named `etl-<batch>-<time>-<contributor>-<version>` and tagged `etl_run`. On the full base data it took 120 s on RDS and Elastic Beanstalk.

The automatic ranking is a recommendation. To compare runs or make a different run the champion after the team review (#35):

```bash
PYTHONPATH=src python -m amlop_ca1.compare_models --batch <batch> --out comparison.csv
PYTHONPATH=src python -m amlop_ca1.registry --promote-run <run_id>
```

## Where to find outputs

| Output | Location |
| --- | --- |
| Loaded data, batch history, rejected rows | RDS tables `customers`, `orders`, `labels`, `ingestion_batches`, `batch_sources`, `rejected_rows` |
| Cleaning log | `logs/cleaning_<batch>_<time>.log` |
| Pipeline report | `reports/generated/<etl_run>.md` and the Prefect artifact `fraud-pipeline-report` |
| Model runs and metrics | MLflow experiment `amlop-ca1-fraud`, filter `tags.etl_run = '<etl_run>'` |
| Top two models and champion | MLflow model registry, `amlop-fraud-detector` aliases `@champion` and `@challenger` |
| Individual analytics | Each student's Prefect UI (`http://127.0.0.1:4200`), flow logs and HTML report |

## Persistence limits and backups

- MLflow records are in RDS and model files in S3 (#42), so they survive a restart, a redeploy and a replacement of the instance (#43). Changing the backend URL does not copy existing runs: back up first and move them with `infra/mlflow/migrate_metadata.py` (see `docs/mlflow-architecture.md`). A new MLflow version can change the database schema; follow the migration steps in `docs/mlflow-durability.md`.
- Everything is in one AWS Academy Learner Lab account. If the account is shut down (over budget or limits) or expires, RDS, S3 and Elastic Beanstalk are deleted together. Keep a local copy before the interview: a `mysqldump` of `fraud_detection`.
- A stopped RDS instance restarts by itself after 7 days.

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| RDS or MLflow connection times out | Your public IP is not allowed, or the Learner Lab session ended | Check your IP and ask for it to be added; start the lab |
| `DB_SSL_CA file not found` | Wrong path in `.env` | Use the full path, or run `python scripts/configure_env.py` again |
| SSL error about the hostname | `DB_HOST` is not the RDS endpoint | Use the endpoint itself so the certificate matches |
| `Access denied` on insert | Using a read-only analytics user for the ETL | Use the ETL user |
| `batch ... is already running` | A previous run was killed mid-load | Run the `UPDATE` printed in the message, then re-run |
| Pipeline stops in `train-model` | One model failed. Nothing was registered, so the champion is unchanged, but the batch is already loaded | Fix the cause, then re-run with `--retrain-if-unchanged` (a plain re-run skips training) |
| Download fails | The URL needs a browser or is wrong | Download the three files into `data/` and use `--batch <batch> --data-dir data` |
| MLflow `403` | The Elastic Beanstalk host name is missing from `ALLOWED_HOSTS` | See `docs/mlflow-server.md` |
| Smoke test: `artifacts are not stored on the server` | Server not started with an artifact destination | Set `MLFLOW_ARTIFACTS_DESTINATION` to the S3 path and redeploy |
| MLflow container stops at startup with a storage error | RDS or S3 setting missing, still a placeholder, or without `ssl_ca` and `ssl_check_hostname=true` | Run `storage_preflight.py --deployment` with the same settings, fix, redeploy |
| Elastic Beanstalk health is Severe, `/health` times out | Instance too small or too many workers | Use t3.medium with `WORKERS=1` |
| Pipeline over 3 minutes | Slow network to us-east-1 | Load the base batch before the demo; it is skipped on re-runs |
