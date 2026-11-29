# Durable MLflow architecture and rollout — #41 / #42 / #43

## Status and investigation evidence

Prepared on 30 November 2026. This is a reviewed-code proposal and offline
configuration preflight, **not a deployed migration or persistence test**.
The current EB service responds and has four team model runs, but its documented
SQLite metadata and instance-local artifacts are vulnerable to instance replacement.
Keep #42/#43 open until actual migration/deployment and restart/replacement checks.

The investigation source is [Ivin's actual web GenAI conversation](https://claude.ai/share/cdb2a832-5c74-4d89-97b9-1430a7b5f24b),
reported in #40 as four prompts on Claude.ai. This document does not invent a new
conversation or claim the shared transcript was independently accessible here.
The recommendation is RDS MySQL metadata plus private S3 artifacts, using the
existing Learner Lab `LabRole` / `LabInstanceProfile` in `us-east-1`; do not create
new IAM roles. Actual lab permissions must be checked, not assumed from role names.

## Selected design

| Component | Configuration | Failure boundary |
| --- | --- | --- |
| Tracking/API | Existing single-instance Docker EB environment, one worker initially | API interruption during restart/replacement; no durable state on instance |
| Backend metadata | Dedicated `mlflow` database on RDS MySQL, independent of `fraud_detection` | DB credentials/network/backups required; avoid coupling MLflow migration to fraud ETL |
| Model artifacts | Private S3 bucket, dedicated `mlflow/` prefix, versioning and encryption | Artifact availability follows S3 permissions/lifecycle; do not expire active model objects |
| Artifact proxy | Keep `--serve-artifacts`; clients use server-mediated artifact URIs | Clients do not receive AWS keys; server role accesses only the chosen prefix |
| Access | Restrict tracking endpoint to team; retain allowed-host checks | Existing HTTP endpoint lacks user authentication/TLS; it is not suitable for public access |

For future production use, add HTTPS and authentication before widening access.
This task does not expose the endpoint or change security-group rules.

## Least privilege and verified RDS TLS

Use the existing instance profile, not static AWS keys inside Docker. Confirm
its permissions allow `s3:ListBucket` limited by prefix `mlflow/*` and object
`s3:GetObject` / `s3:PutObject` for `arn:aws:s3:::<bucket>/mlflow/*`.
Only add `s3:DeleteObject` if approved cleanup is required; it is not needed for
ordinary logging. Version recovery may require `GetObjectVersion` separately.
If the Learner Lab disallows changing role policies, record that access blocker;
do not work around it with administrator credentials or a public bucket.
Enable bucket public-access blocking, versioning, encryption and a retention
policy that protects referenced models. KMS would need explicit key access;
do not assume an unavailable KMS/IAM capability in the lab.

Create the separate `mlflow` database through an authorized database administrator.
Use a dedicated migration account scoped only to `mlflow.*` for schema changes;
use a runtime account scoped to required metadata reads/writes after migrations.
Do not reuse the fraud ETL administrator or grant global privileges. Establish
the least-privilege runtime grant set against the pinned MLflow schema before
deployment; schema changes may require temporary migration privileges.

Use the actual RDS endpoint hostname, not `127.0.0.1`, in the backend URL. The
image downloads AWS's public regional CA bundle at build time. The SQLAlchemy
URI options are **`ssl_ca=...&ssl_check_hostname=true`**. The pinned dialect maps
these to PyMySQL's SSL dictionary, with required certificate validation.
Do not mix driver-level `ssl_verify_*` URI arguments into this URL: they can
override the dialect's CA dictionary. Do not disable identity checks for a tunnel;
arrange routing that preserves the real server hostname.

`infra/mlflow/durable.env.example` has placeholders only. Fill settings privately,
URL-encode username/password and never paste the populated URI into chat/logs.
Environment properties are visible to authorized EB administrators; use an
approved secret-management mechanism if the lab supports one. No credentials
are written to the source bundle. Existing `deploy_eb.sh` prints setting names
only and suppresses raw `eb setenv` diagnostics.

The offline `storage_preflight.py` checks the actual SQLAlchemy/PyMySQL TLS
interpretation without connecting to AWS. Runtime mode also checks the CA file
and creates a certificate/hostname-verifying SSL context. Deployment mode checks
the container CA path syntactically because that file lives in the built image.
It cannot prove permissions, network access or live server identity.

```bash
# Set private MLFLOW_BACKEND_STORE_URI / MLFLOW_ARTIFACTS_DESTINATION first.
export MLFLOW_REQUIRE_DURABLE_STORAGE=true
python infra/mlflow/storage_preflight.py --deployment
```

## Backup and migration — do not lose historical runs

**Changing `BACKEND_STORE_URI` does not migrate SQLite rows. Changing
`ARTIFACTS_DESTINATION` does not rewrite existing experiment/run/model artifact
URIs or move their files. `mlflow db upgrade` upgrades a schema; it is not a
SQLite-to-MySQL data-transfer command.**

1. Pause writers and record the current MLflow version, experiment/run/model
   IDs, registry aliases and all artifact locations. Record a baseline count and
   download/reload at least one model per contributor/version. Keep that evidence
   outside Git; do not record private credentials.
2. Take a consistent SQLite backup with writers stopped (or SQLite's backup API),
   plus the complete artifact directory and any WAL/checkpoint requirements.
   Preserve permissions and a SHA-256 manifest. Store backups off the EB instance
   in controlled storage. A mounted directory on the same instance is not a backup.
3. Prepare an isolated staging backend with the **same pinned MLflow 3.18.0**.
   Initialize the empty target database using MLflow's schema, never the fraud
   detection schema.sql. Apply MLflow upgrades only after backing up and rehearsing
   the pinned version's migration requirements.
4. A pinned, rehearsed migration is now available in `infra/mlflow/migrate_metadata.py`; see `mlflow-durability.md`. Other versions and schemas require a fresh rehearsal. A full identity-preserving SQLite-to-MySQL transfer requires a
   separately tested migration covering every metadata/registry/dataset/model
   table, IDs, relationships, timestamps, constraints and aliases. A generic SQL
   dump or copying just `runs` is insufficient. Do not run an unreviewed transfer
   against the only copy of the live history.
5. The conservative cutover option is a **new durable store for new runs**, with
   the old SQLite/artifact service preserved as a restricted read-only archive
   at its original address. Historical IDs/URIs stay unchanged and continue to
   resolve through that archive. New runs/versions go to RDS/S3 and have their
   own IDs. Document this as an archive-and-cutover, not a completed data migration.
6. If old proxy-served artifacts are moved to S3, copy their complete directory
   hierarchy byte-for-byte under the equivalent prefix and verify the URI-to-key
   mapping. Retain the old endpoint/files until downloads for old runs and
   registered versions work. Absolute `file:` artifacts need their original path
   retained or an explicitly tested relocation procedure. Never blindly rewrite
   stored artifact URIs or assume a new destination fixes old model sources.
7. Only after staging parity checks, explicitly approve the selected migration
   or archive strategy, switch the team endpoint/settings and resume writers.
   Keep the old backups and a maintenance window; do not delete AWS resources.

## Verification and rollback

On the target service, verify RDS reports a nonempty TLS cipher with certificate
and hostname validation enabled. Check the runtime account cannot access unrelated
databases. Log/reload/register a synthetic model through the server and confirm
the artifact is in the intended private S3 prefix. Use `mlflow_smoke --keep`,
then `--check-kept` after a container restart **and an EB instance replacement**.
Check all retained historical model sources too. A health endpoint alone proves
neither storage durability nor model portability.

For rollback, pause writers first. Restore the prior EB application version and
the exact prior backend/artifact configuration from a private settings backup;
restore the SQLite snapshot and artifact tree together. Record any new durable
runs written since cutover and preserve them in the new store for reconciliation;
do not silently discard them or overwrite the backup. Restore aliases from the
baseline and recheck old model downloads before resuming. Do not assume database
schema migrations are reversible.

## Reproducible source bundle and offline checks

```bash
python -m unittest discover -s infra/mlflow -p test_preflight.py
bash -n infra/mlflow/deploy_eb.sh
sh -n infra/mlflow/entrypoint.sh
python infra/mlflow/build_bundle.py /private/submission/mlflow-eb-source.zip
```

The bundle builder uses a fixed six-file allowlist, LF normalization, fixed ZIP
timestamps and a SHA-256 digest. It excludes `.env`, populated settings, AWS keys,
`.elasticbeanstalk` machine state, tests and all database/model data. Build the
image and rerun smoke tests on the resulting archive before any live deployment.

## Deployment evidence

The RDS/S3 cutover and application-restart checks are completed. See [mlflow-durability.md](mlflow-durability.md) for the exact observed counts, source hash, runtime permissions, trigger-setting restoration and completed replacement validation. The earlier proposal is retained above to explain the migration decisions.

References: [MLflow backend stores](https://mlflow.org/docs/latest/tracking/backend-stores/),
[MLflow artifact stores](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/),
[AWS EB instance profiles](https://docs.aws.amazon.com/elasticbeanstalk/latest/dg/concepts-roles-instance.html),
[AWS RDS CA bundles](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/UsingWithRDS.SSL.html).
