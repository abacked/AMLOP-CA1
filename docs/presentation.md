# Ten-minute presentation and live demonstration

The prepared ten-slide deck distinguishes local model experiments from the shared-server batch and names remaining verification gaps. The presentation totals about nine minutes, leaving one minute for transitions. Rehearse personally before presenting.

| Slide | Topic | Target |
| --- | --- | --- |
| 1 | Fraud detection before shipment; Team 7 | 0:30 |
| 2 | Data quality, 949,871 labelled rows, rejected unmatched labels | 0:45 |
| 3 | Seven order-time predictors and leakage exclusions | 1:00 |
| 4 | Composite database keys, relationships and batch lineage | 0:45 |
| 5 | Four models on a chronological 70/15/15 split | 1:00 |
| 6 | Joshua's baseline versus nonlinear v2 and review workload | 1:00 |
| 7 | Live MLflow experiment, linked runs and model registry | 1:15 |
| 8 | New three-file batch: download, clean, load, retrain, compare | 1:00 |
| 9 | Existing SQLite deployment and proposed durable RDS/S3 architecture | 1:00 |
| 10 | Contributions, limitations and interview readiness | 0:45 |

Slide 5/6 numbers describe the recorded local base-data comparison and are labelled accordingly. The shared-server production batch has Joshua v2 validation PR-AUC 0.459817 and Ivin v2 0.454469. Do not combine metrics across different runs or choose settings using the final test set. Explain that class weighting and a validation-selected threshold trade false alarms against missed fraud.

Before the slot, verify the permitted RDS network route and private TLS configuration, shared MLflow access, and each student's local Prefect UI. The new Joshua flow has a 16-second local full-base validation; its live RDS check remains pending. See `analytics-abacked.md`.

For the group demo, use the tutor's three new URLs only when instructed. Follow `demo-runbook.md`; show lineage, accepted/rejected rows and all four freshly named runs. Successful repeated manifests skip the load; explicit reloads retain the running-batch guard. The previously recorded base retraining run took 120 seconds; that does not guarantee the timing of an unseen batch.

The current MLflow service retains SQLite and instance-local artifacts. The prepared RDS/S3 migration is not deployed or durability-verified. Historical XGBoost artifacts failed Windows reload; new portable validation artifacts passed. Registry aliases remain unchanged pending actual team review.

Agree the presenters and contribution percentages together. Do not infer agreement or rehearsal attendance from this plan. Each member must understand the full group pipeline and demonstrate their own individual analysis.
