# Part 2 submission checklist (status 29 Nov 2026)

Setting up on another machine: [handoff.md](handoff.md).

Deadline: **30 Nov 2026, 9:00 am SGT** on Brightspace (Agile MLOps → Assessments → CA1). Group part: one submission per team. Individual part, SPA survey and integrity declaration: each student.

Legend: ✅ done and verified · 🟡 done in code, needs a live AWS check · ❌ not done

## A. Data exploration (10%)

| Requirement | Status | Evidence |
| --- | --- | --- |
| EDA notebook: data issues, distributions, outliers, imbalance | ✅ | `notebooks/eda.ipynb` (PR #13) |
| Reusable cleaning scripts | ✅ | `src/amlop_ca1/cleaning.py`, `tests/test_issues.py` |
| Transformations / feature engineering (skew, imbalance, outliers) | ✅ | `src/amlop_ca1/features.py` (PR #14); class weighting and tuned thresholds in the model modules |

## B. ETL pipeline (25%)

| Requirement | Status | Evidence |
| --- | --- | --- |
| AWS RDS MySQL database | ✅ | `amlop-team7-db` (MySQL 8.4.11): TLS connection with certificate and hostname verification, schema applied (29 Nov) |
| `.py` scripts clean, transform and load new files into RDS tables | ✅ | `etl.py`; base load into RDS: 949,888 orders, 901,312 customers, 949,871 labels in 5 min 52 s (`LOAD DATA`, 29 Nov) |
| Retrain all team models on old + new data, named runs per ETL run | ✅ | `pipeline.py` (`etl-<batch>-<time>-<contributor>-<version>`, tag `etl_run`) |
| Automatic logging to the team MLflow server | ✅ | pipeline run `etl-base-20261129T090626Z` logged all four runs to the EB server |
| New files from public URLs | ✅ | `--url-prefix` or `--*-url`; tested over HTTP |
| No hard-coded resource config | ✅ | `.env` / environment variables only (`.env.example`) |
| Runs without manual intervention, under 3 minutes | ✅ | RDS + EB, full base data: 120 s wall (112 s in the flow), all four models retrained; 50k-row rehearsal 62 s locally |
| Outputs easily accessible | ✅ | MLflow UI, Prefect UI artifact, `reports/generated/`, lineage tables |

## C. ML experiments (25%)

| Requirement | Status | Evidence |
| --- | --- | --- |
| MLflow on AWS Elastic Beanstalk with Docker | ✅ | `amlop-team7-mlflow-env` (t3.medium, `WORKERS=1`), `mlflow_smoke` passes; port 80 limited to team IPs |
| ≥ 2 model versions per student, logged with params/metrics/model | ✅ | `train_rz23.py` (PR #67), `train_abacked.py` |
| Diagnose and improve between versions | ✅ | `notebooks/model_rz23.ipynb`, `docs/models-abacked.md` |
| Compare, register top 2, promote champion | ✅ | on the EB server: `@champion` = abacked-v2 (valid PR-AUC 0.4598), `@challenger` = r-z23-v2 (0.4545); team review record (#35) still to write |
| More robust MLflow architecture with web GenAI (< 10 prompts), summary of changes | ❌ | Must be done by the team in a web chatbot (local coding agents are not allowed for this task). The image already accepts `BACKEND_STORE_URI` / `ARTIFACTS_DESTINATION` |

## D. Agile & Scrum (15%)

| Item | Status |
| --- | --- |
| Product backlog and estimates | ✅ (Part 1) |
| Sprint boards, task issues and PR reviews | ✅ board and issues updated 29 Nov; PRs #14, #66, #67, #69, #70, #71, #73, #74, #75 reviewed and merged |
| Contribution split for the presentation | ❌ team to agree |

## Individual (15%), each student on their own

| Item | abacked | r-z23 |
| --- | --- | --- |
| 3 business-insight queries on RDS data with pandas/matplotlib/seaborn (#44–46 / #49–51) | ❌ | owner to confirm |
| Local Prefect flow showing updated analysis on each run (#47 / #52) | ❌ | owner to confirm |
| Optional: Prefect server on Elastic Beanstalk (#48 / #53) | ❌ | owner to confirm |

## Forms and files

- [ ] `CA1_group_submission` template filled, with the files it asks for
- [ ] `CA2_individual_submission` template filled (each student)
- [ ] Integrity and AI usage declaration form (each student)
- [ ] SPA survey on my-sp.bluera.com (each student)
- [ ] Presentation (≤ 10 minutes) and demo rehearsal: plan in [presentation.md](presentation.md) (TBDs to fill), demo steps in [demo-runbook.md](demo-runbook.md)
