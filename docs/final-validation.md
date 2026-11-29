# Final validation evidence

Executed 30 November 2026 (Singapore time), based on main 856c413962c5497de9c5548f93fdc670e57f9cd5 plus this branch.

## Automated checks

- `python -m pytest tests -q -p no:cacheprovider --tb=short -W error`: **201 passed, no skips, 346.98 seconds**, including the added metadata migration regressions.
- All MySQL integration checks used an isolated loopback **MySQL 8.0.44** database with the required `test_amlop_` prefix. No production credentials or database were used.
- `python -m unittest discover -s infra/mlflow -p test_preflight.py`: **7 passed**.
- Bash syntax checks passed for both deployment shell scripts. `git diff --check` passed.
- Runtime: Python 3.12, pinned requirements, with PyArrow 26 installed. No package pins were loosened for the checks.

## Shared MLflow artifact verification

The existing production batch `etl-base-20261129T174033Z` has four completed runs. Both Joshua artifacts downloaded, reloaded and predicted successfully. Both historical Ivin artifacts failed Windows reload with an XGBoost native-buffer error, despite matching package versions.

The corrected estimator serializes its booster using UBJSON while retaining the fitted sklearn pipeline and threshold wrapper. Both versions were retrained on the full cleaned base data and logged separately with portability-validation tags:

| Version | New shared-server run | Validation PR-AUC | Download, reload and predict |
| --- | --- | ---: | --- |
| Ivin v1 | 5f801c02c24f422a860c037b788bf786 | 0.4507200854 | Passed, 100 orders |
| Ivin v2 | e67b00f401644f099ec9c2e032921068 | 0.4544685366 | Passed, 100 orders |

These are validation runs, not a new team model-selection decision. Existing artifacts, versions and champion/challenger aliases were left unchanged. New models require this branch's source environment when reloaded.

## Joshua analytics and Prefect

Three actual SQL queries ran on the full base data in an isolated local MySQL database containing 949,888 orders. The report is explicitly labelled LOCAL BASE-DATA PREVIEW. This is not an RDS execution.

- Window: 17 March–11 May 2023; latest source order 11 May 2023; undated orders excluded: zero.
- Flow: `abacked-business-analytics`, run `flying-sawfly`, ID `6e806882-ebd4-409d-8129-8e1ca054a594`.
- Both refresh and publish tasks Completed. Measured flow time 16.00 seconds; UI rounded duration 17 seconds.
- Actual HTML, aggregate CSVs, charts and an uncropped Prefect UI screenshot are included in the local review package.
- Fifteen analytics tests include actual SQL, repeat execution after changed labels, unknown-label denominators, composite joins and report edge cases.

## Later live verification

After the initial local checks, live RDS analytics completed as flow frisky-ara (156071ab-9505-45b1-9e61-4c96a99367ad) in 12.85 seconds, using MySQL 8.4.11 with certificate and hostname verification. The RDS/S3 MLflow cutover and application-restart reloads also passed; exact evidence is in mlflow-durability.md. Managed instance-replacement reloads also passed; see the deployment evidence. The optional AWS Prefect challenge was not attempted. Interview-batch execution remains reserved for the tutor-provided URLs.

## Final live pipeline

The final live Prefect flow attentive-potoo (88ff0eff-3a88-4c3f-a466-3ffd8e721b79) completed in 140.18 seconds wall time. Batch etl-base-20261129T202157Z reused the already-loaded base manifest, retrained all four models against RDS, logged to the RDS/S3 service and promoted Joshua v2 to champion version 5 and Ivin v2 to challenger version 6. This is an existing-base retraining measurement, not a guarantee for an unseen download batch.

Both final aliases are subject to a separate fresh-client reload and inference check recorded in the package evidence.
