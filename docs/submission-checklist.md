# Part 2 submission checklist

Status: 30 November 2026, Singapore time. Deadline: **30 November 2026, 09:00 SGT**, Brightspace. One group submission; each student submits their individual work and personal forms.

## Verified implementation and evidence

| Area | Evidence | Remaining check |
| --- | --- | --- |
| Cleaning and feature engineering | Merged cleaning and seven order-time predictors; refunds, IDs, target and unverified history excluded. Training-only preprocessing. | Tutor's new batches at the interview. |
| Skew and imbalance | Chronological raw/log1p comparison: validation PR-AUC 0.417105 / 0.433954. Balanced weights and validation-selected thresholds in model modules. Valid outliers retained. | Log experiment is separate; production models unchanged. |
| Database and ETL | Existing RDS evidence records 949,888 orders, 901,312 customers and 949,871 labels. Batch hashes, rejection evidence and transactional loading implemented. | No fresh RDS connection was available for this final validation. |
| Four remote model runs | Production batch etl-base-20261129T174033Z contains four finished runs. Joshua v2 validation PR-AUC 0.459817; Ivin v2 0.454469. | Joint selection review and agreed contribution split remain team decisions. |
| Portable XGBoost artifacts | Historical Windows reload failure reproduced; new UBJSON-backed serialization round-trips the sklearn pipeline. Both new shared-server validation runs reload and predict 100 orders successfully. | Historical artifacts and registry aliases were not rewritten. |
| Full project tests | **195 passed, zero skips, 673.92 s**, warnings treated as errors, including actual isolated local MySQL 8.0.44 integration. Seven separate deployment preflight tests also passed. | Local integration is not a new RDS or EB durability test. |
| Joshua analytics | Three parameterized composite-key SQL analyses; labelled-only rates, coverage and uncertainty; aggregate HTML, CSV and PNG outputs. | Run this new component using private RDS SELECT-only settings and verified TLS. |
| Joshua Prefect flow | Full-base local run flying-sawfly completed: two tasks, 16.00 s measured (17 s rounded in UI), actual UI screenshot retained. | Repeat against RDS and a permitted new batch; local preview is clearly labelled. |
| MLflow durability | RDS/S3 architecture, strict TLS/storage preflight, safe source bundle and migration/rollback instructions prepared. Seven offline preflight checks passed. | AWS access/configuration unavailable: cutover, persistence, replacement and recovery tests **not performed**. |

Portable validation runs: v1 5f801c02c24f422a860c037b788bf786, v2 e67b00f401644f099ec9c2e032921068. They are tagged portability validation; no registry alias was changed.

## Reports and presentation

- Official Part 2 group and Joshua individual templates are populated in the local review package. Source templates remain unchanged.
- Ten-slide deck covers data quality, predictors, schema, model comparison, ETL, live MLflow demonstration and remaining infrastructure work. Local experiment figures are labelled separately from shared-server figures.
- The deployment ZIP is rebuilt from the current six-file allowlist. It is not represented as the exact original EB application-version ZIP.
- Keep source, instructions and aggregate evidence together. Exclude private configuration, credentials, database dumps, raw customer records and signed URLs.

## Items requiring the team or private access

1. RDS settings, permitted network route and CA bundle for a fresh TLS-verified run of Joshua's analytics.
2. AWS access for the prepared MLflow RDS/S3 migration and persistence verification; keep #42/#43 open until actual evidence exists.
3. Ivin's student ID, tutor GitHub username/access and mutually agreed contribution percentages. Do not infer agreement from code statistics.
4. Each student's own individual review, personal forms and submission. Ivin's individual work remains his to confirm.
5. Review the final source PR; the supplied source package can be inspected before merge.

Do not mark unverified live requirements, team reviews or personal submission tasks Done.
