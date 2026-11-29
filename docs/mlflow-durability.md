# MLflow storage deployment and verification

Observed on 30 November 2026 (Singapore time). The service keeps its existing public CNAME; resource credentials are configured privately and are not included here.

## Deployed changes

- RDS MySQL 8.4.11 database `mlflow` now stores tracking and registry metadata. `fraud_detection` remains the separate fraud data database.
- A dedicated runtime account has SELECT, INSERT, UPDATE and DELETE on `mlflow.*`; it has no DDL/grant privileges and its access to the fraud database was explicitly denied in validation.
- The server verifies the RDS certificate and hostname. The observed cipher is TLS_AES_256_GCM_SHA384. Required durable mode rejects a missing/insecure backend configuration.
- Artifacts are in a private, versioned, AES256-encrypted S3 bucket under a dedicated prefix. The existing instance profile supplies S3 access; no AWS keys are embedded in Docker or source.
- The application version `durable-20261129-195726` was deployed successfully and returned HTTP health 200 with Green environment health. The source ZIP SHA-256 is `ab73ef67f7b842cbfe2c79db3934945f10932680f498cc5bd86612e9349982fb`.

## Backup and history transfer

A consistent SQLite snapshot and complete artifact archive were uploaded off-instance before cutover. Their manifests remain in private storage. There were no actively running training jobs; an interrupted initial portability validation was correctly recorded Failed, with its successful replacement identified.

The pinned MLflow 3.18.0 schema was initialized in RDS. The transfer implementation is `infra/mlflow/migrate_metadata.py`. It refuses the fraud database and nonempty targets, opens the source read-only, preserves experiment ID zero, verifies every logical row by canonical hash and checks all foreign keys before committing. Only new schema seed rows are replaced; existing user history is never overwritten by this helper.

A rehearsal on an isolated local MySQL database passed. The RDS transfer then verified **70 metadata tables**, preserving all **8 historical runs**, **2 registered model versions**, aliases, IDs and artifact URIs. All **56 original artifact files** (4,866,775 bytes) were copied into equivalent S3 keys and downloaded again to verify their SHA-256 hashes. The frozen live SQLite store was checked against the rehearsed snapshot before the endpoint switched.

## MySQL 8.4 migration compatibility

The standard RDS parameter group disallowed creation of the immutability trigger required by MLflow's schema. A custom `mysql8.4` parameter group temporarily enabled `log_bin_trust_function_creators` for schema setup, with a controlled RDS restart. The interrupted empty-schema migration step was completed after verifying its six tables were empty. No source fraud data was changed.

The original trigger-creation restriction was restored to **0** after initialization and observed as **0** inside the deployed application. The runtime account cannot create triggers or alter the schema. Future schema upgrades need the same controlled migration process; do not casually enable this setting permanently.

## Persistence evidence

A clearly tagged synthetic storage probe was logged and registered after cutover. It is not a fraud model and is excluded from the team's fraud comparison.

- Probe run: `e24d2e38aed044c8844014ddd6226617`.
- Logged model: `m-33e44c4e95f44319b4f144aad0f7b484`.
- Registry URI: `models:/team7-storage-validation/1`.
- Initial run-model and registry-model reloads produced the expected predictions.
- An application restart was requested through Elastic Beanstalk. A fresh client then reloaded both probe URIs, verified predictions, retrieved all eight historical runs with matching status/experiment IDs, and checked both original registry aliases.
- A managed immutable deployment replaced EC2 instance i-0c2f0707ccaf8b803 with i-0db7dab733089c4a9. The same source ZIP was used for version durable-replacement-20261129-200805. A fresh client reloaded both probe model URIs with matching predictions, retrieved all eight historical runs and verified both original aliases after replacement. The final environment returned Green/HTTP 200. No replacement of the RDS instance or artifact bucket was needed.

## Recovery

Retain the private SQLite/artifact snapshots, original application version and private baseline environment configuration. For rollback, pause writers, preserve any new RDS/S3 records, restore SQLite and the artifact tree together onto the selected instance, then restore the previous application version and exact local-storage configuration. Do not merely switch the backend URL or delete the RDS/S3 copies. Verify historical models and aliases before resuming writes.

The source bundle excludes credentials, certificates, machine state and database/model data. Configuration preflight does not replace live verification. Source/test validation for the final work passed **201 project tests without skips**, plus **seven deployment preflight tests**.

## Registry artifact-location correction

Final alias loading exposed a pre-existing MLflow 3 mismatch: registration assumed `runs:/<id>/model`, while the models were actually stored under logged-model IDs. `registry.register_run` now resolves the named logged-model output and registers its real artifact location and model ID. Legacy run paths remain supported; ambiguous outputs are rejected. Tests now load the actual models through both aliases. Corrected new versions were registered and loaded while historical versions were retained. Subsequent pipeline registration uses the same corrected logic.

## Final live pipeline

The final live Prefect flow attentive-potoo (88ff0eff-3a88-4c3f-a466-3ffd8e721b79) completed in 140.18 seconds wall time. Batch etl-base-20261129T202157Z reused the already-loaded base manifest, retrained all four models against RDS, logged to the RDS/S3 service and promoted Joshua v2 to champion version 5 and Ivin v2 to challenger version 6. This is an existing-base retraining measurement, not a guarantee for an unseen download batch.

Both final aliases are subject to a separate fresh-client reload and inference check recorded in the package evidence.
