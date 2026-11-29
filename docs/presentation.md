# Interview presentation and demonstration

The 12-slide deck preserves Ivin's original charts, tables and structure. It covers data cleaning, leakage-safe features, four model iterations, schema, automated retraining, durable MLflow, contributions and demonstration steps. Local diagnostic metrics are labelled separately from final shared-server results. The Likely questions slide is removed.

The final live Prefect flow attentive-potoo (88ff0eff-3a88-4c3f-a466-3ffd8e721b79) completed in 140.18 seconds wall time. Batch etl-base-20261129T202157Z reused the already-loaded base manifest, retrained all four models against RDS, logged to the RDS/S3 service and promoted Joshua v2 to champion version 5 and Ivin v2 to challenger version 6. This is an existing-base retraining measurement, not a guarantee for an unseen download batch.

The live MLflow service now uses verified-TLS RDS MySQL 8.4.11 for metadata and private, versioned, encrypted S3 for artifacts. All 70 metadata tables and 56 original artifact files were verified; eight historical runs and both original registry versions were retained. Reloads passed after an application restart and an actual managed EC2 instance replacement. The exact deployed six-file source ZIP is included; SHA-256 ab73ef67f7b842cbfe2c79db3934945f10932680f498cc5bd86612e9349982fb. See docs/mlflow-durability.md and validation/ for the observed evidence. Private rollback snapshots remain off-instance.

Joshua's individual live RDS analytics flow completed in 12.85 seconds with both certificate and hostname verification. The optional AWS-hosted Prefect challenge is not claimed.

Before the interview, agree presenter roles and contribution percentages together. Demonstrate the tutor-provided new batch only when instructed, following docs/demo-runbook.md. Show batch lineage, rejection evidence, four finished runs and reloaded champion/challenger predictions. Do not claim a joint review or disaster-recovery restore that has not occurred.
