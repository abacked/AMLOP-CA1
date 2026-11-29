# Part 2 submission checklist (status 29 Nov 2026)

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
| AWS RDS MySQL database | 🟡 | `amlop-team7-db` provisioned; Python TLS connection and schema on RDS still to run (`python -m amlop_ca1.db --apply-schema`) |
| `.py` scripts clean, transform and load new files into RDS tables | ✅ local / 🟡 RDS | `etl.py`; full base load verified on MySQL 8.4 locally |
| Retrain all team models on old + new data, named runs per ETL run | ✅ | `pipeline.py` (`etl-<batch>-<time>-<contributor>-<version>`, tag `etl_run`) |
| Automatic logging to the team MLflow server | ✅ local / 🟡 EB | verified against the MLflow Docker image locally |
| New files from public URLs | ✅ | `--url-prefix` or `--*-url`; tested over HTTP |
| No hard-coded resource config | ✅ | `.env` / environment variables only (`.env.example`) |
| Runs without manual intervention, under 3 minutes | ✅ local | 50k-row rehearsal end to end in 62 s locally; re-time against RDS + EB |
| Outputs easily accessible | ✅ | MLflow UI, Prefect UI artifact, `reports/generated/`, lineage tables |

## C. ML experiments (25%)

| Requirement | Status | Evidence |
| --- | --- | --- |
| MLflow on AWS Elastic Beanstalk with Docker | 🟡 | `infra/mlflow/` + `deploy_eb.sh`; image and smoke test verified locally, not yet deployed |
| ≥ 2 model versions per student, logged with params/metrics/model | ✅ | `train_rz23.py` (PR #67), `train_abacked.py` |
| Diagnose and improve between versions | ✅ | `notebooks/model_rz23.ipynb`, `docs/models-abacked.md` |
| Compare, register top 2, promote champion | ✅ code / ❌ live | `compare_models.py` (PR #69), `registry.py`; run on the EB server and record the review (#35) |
| More robust MLflow architecture with web GenAI (< 10 prompts), summary of changes | ❌ | Must be done by the team in a web chatbot (local coding agents are not allowed for this task). The image already accepts `BACKEND_STORE_URI` / `ARTIFACTS_DESTINATION` |

## D. Agile & Scrum (15%)

| Item | Status |
| --- | --- |
| Product backlog and estimates | ✅ (Part 1) |
| Sprint boards, task issues and PR reviews | 🟡 update issues #24, #25, #26, #29, #30, #34, #36, #37 and the board; review and merge open PRs |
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
- [ ] Presentation (≤ 10 minutes) and demo rehearsal: [demo-runbook.md](demo-runbook.md), PR #71
