# Part 2 submission checklist

Deadline: 30 November 2026, 09:00 SGT. One group submission; individual work and personal forms are separate.

## Verified

- Cleaning, composite database keys, seven order-time predictors and training-only preprocessing are implemented. Refunds, labels, identifiers and unverified customer history are excluded.
- 201 project tests passed without skips in 346.98 seconds, including isolated MySQL integration and real alias model loading; seven additional deployment preflight tests passed.
- The final live Prefect flow attentive-potoo (88ff0eff-3a88-4c3f-a466-3ffd8e721b79) completed in 140.18 seconds wall time. Batch etl-base-20261129T202157Z reused the already-loaded base manifest, retrained all four models against RDS, logged to the RDS/S3 service and promoted Joshua v2 to champion version 5 and Ivin v2 to challenger version 6. This is an existing-base retraining measurement, not a guarantee for an unseen download batch.
- The live MLflow service now uses verified-TLS RDS MySQL 8.4.11 for metadata and private, versioned, encrypted S3 for artifacts. All 70 metadata tables and 56 original artifact files were verified; eight historical runs and both original registry versions were retained. Reloads passed after an application restart and an actual managed EC2 instance replacement. The exact deployed six-file source ZIP is included; SHA-256 ab73ef67f7b842cbfe2c79db3934945f10932680f498cc5bd86612e9349982fb. See docs/mlflow-durability.md and validation/ for the observed evidence. Private rollback snapshots remain off-instance.
- Joshua analytics queried actual RDS over verified TLS in 12.85 seconds (Prefect flow frisky-ara).
- The official group template, 12-slide editable deck, source and exact deployment ZIP are packaged without private credentials.
- Joshua reports that his individual package and personal forms are already submitted; they are not rebuilt by this group refresh.

## Remaining human or interview checks

- Confirm tutor GitHub/Project access and hand over the database login privately. Tutor username is not known.
- Agree contribution percentages and perform the actual teammate review; no agreement or participation is inferred.
- Rehearse with tutor-provided new URLs when available. Existing-base timing does not guarantee a new download batch.
- Save the actual group submission receipt; preparation alone does not establish submission.
- The optional AWS-hosted Prefect challenge and a disaster-recovery restore are not claimed.
