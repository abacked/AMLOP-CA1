# Handoff: status and setup on another machine (29–30 Nov 2026)

Use this page to pick the project up on a second laptop (for example a Windows PC) and finish the submission. Deadline: **30 Nov 2026, 9:00 am SGT** on Brightspace.

## Status

`main` is at the merge of PR #75 (`856c413`) or later. All feature PRs are merged (#13, #14, #66, #67, #69, #70, #71, #73, #74, #75); the full suite passes (**140 passed, 21 skipped** locally; the 21 MySQL tests run in CI against MySQL 8.4).

Verified on AWS on 29 Nov 2026:

| Area | Result |
| --- | --- |
| RDS (`amlop-team7-db`, MySQL 8.4.11) | TLS with certificate and hostname verification; schema applied |
| Base load into RDS | 949,888 orders, 901,312 customers, 949,871 labels in 5 min 52 s (`LOAD DATA`); 1 order and 447 labels rejected into `rejected_rows` with reasons; a rerun of the same files is skipped in 4.5 s |
| MLflow on Elastic Beanstalk | `amlop-team7-mlflow-env` (Docker, t3.medium, `WORKERS=1`), `mlflow_smoke` passes; port 80 limited to team IPs |
| Pipeline on RDS + EB | full base data in 120 s wall: all four models retrained and logged to experiment `amlop-ca1-fraud` |
| Registry `amlop-fraud-detector` | `@champion` = abacked-v2 (valid PR-AUC 0.4598), `@challenger` = r-z23-v2 (0.4545) |

Model ranking for that run (valid PR-AUC): abacked-v2 0.4598, r-z23-v2 0.4545, r-z23-v1 0.4507, abacked-v1 0.4171.

## Remaining before submission

- **More robust MLflow architecture (#41 → #42 → #43).** This part must be done in a web GenAI chatbot with fewer than 10 prompts; keep the conversation and write the summary of changes. The image already reads `BACKEND_STORE_URI` and `ARTIFACTS_DESTINATION`, so moving runs to an RDS database `mlflow` and artifacts to S3 is a configuration change plus `deploy_eb.sh` (see [mlflow-server.md](mlflow-server.md)).
- **Individual parts, each student on their own** (abacked #44–#48, r-z23 #49–#53): three business-insight queries on the RDS data, the local Prefect flow, and the optional Prefect-on-EB challenge.
- **Team:** the model-selection review record (#35), the contribution split, and slides plus a timed rehearsal (#59, #60; fill the TBDs in [presentation.md](presentation.md)).
- **Forms:** group submission template, individual submission template, integrity and AI-usage declaration, SPA survey.

[submission-checklist.md](submission-checklist.md) has the full list with evidence.

## Setting up on Windows (PowerShell)

Python 3.12 is the tested version.

```powershell
git clone https://github.com/abacked/AMLOP-CA1.git   # or: cd AMLOP-CA1; git pull
cd AMLOP-CA1
git lfs install; git lfs pull                         # base CSVs in data/ are Git LFS files
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

Configuration (never commit `.env`; it is git-ignored):

```powershell
Copy-Item .env.example .env
New-Item -ItemType Directory -Force certs | Out-Null
Invoke-WebRequest https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem -OutFile certs\global-bundle.pem
(Resolve-Path certs\global-bundle.pem).Path            # put this absolute path in DB_SSL_CA
notepad .env
```

In `.env`, fill in by hand: `DB_HOST`, `DB_USER`, `DB_PASSWORD`, `DB_SSL_CA` (the absolute Windows path printed above) and `MLFLOW_TRACKING_URI=http://amlop-team7-mlflow-env.us-east-1.elasticbeanstalk.com`. Leave the other values as in `.env.example`. `python scripts/configure_env.py` does the same with hidden password prompts.

The macOS-only note about `libomp` for xgboost does not apply on Windows.

## Network access

RDS (3306) and MLflow (80) only accept allow-listed public IPs. If the machine is on a different network from the one already allowed, its IP has to be added first (needs the Learner Lab AWS credentials):

```powershell
(Invoke-WebRequest https://checkip.amazonaws.com).Content.Trim()   # this machine's public IP
aws ec2 authorize-security-group-ingress --region us-east-1 --group-id <rds-sg-id> `
  --ip-permissions "IpProtocol=tcp,FromPort=3306,ToPort=3306,IpRanges=[{CidrIp=<your-ip>/32,Description=<name>}]"
aws ec2 authorize-security-group-ingress --region us-east-1 --group-id <mlflow-eb-sg-id> `
  --ip-permissions "IpProtocol=tcp,FromPort=80,ToPort=80,IpRanges=[{CidrIp=<your-ip>/32,Description=<name>}]"
```

The RDS group is `amlop-team7-rds-sg`; the MLflow group is the EB instance group `awseb-...-AWSEBSecurityGroup-...`. Never open either to `0.0.0.0/0`.

## Running it

```powershell
python -m amlop_ca1.db                 # TLS check, server version and row counts
python -m amlop_ca1.mlflow_smoke       # MLflow end-to-end check
python -m amlop_ca1.pipeline --batch <XXX> --url-prefix <url>   # new batch: load + retrain + promote
python -m pytest -q                    # tests (MySQL tests skip without MYSQL_TEST_*)
```

## AWS Learner Lab

- Start the lab before any AWS work and wait for the green dot. While the lab is stopped, MLflow does not respond.
- Each session issues new credentials: copy the AWS CLI block from **AWS Details** into `%UserProfile%\.aws\credentials` (macOS: `~/.aws/credentials`).
- Never terminate or rebuild the Elastic Beanstalk environment, and do not change its instance type: the MLflow runs and registry live on the instance disk until #42 is applied. If MLflow stays unhealthy after a lab restart, restart the app server instead (`aws elasticbeanstalk restart-app-server --environment-name amlop-team7-mlflow-env`).

## More detail

- [demo-runbook.md](demo-runbook.md): the day-before checks and the live demo steps
- [submission-checklist.md](submission-checklist.md): requirement-by-requirement status
- [etl-pipeline.md](etl-pipeline.md): how batches are loaded and models retrained
- [mlflow-server.md](mlflow-server.md): the MLflow service, deployment and limitations
- [runbook.md](runbook.md): operations and troubleshooting
