# abacked models v1 and v2 — PBI-06

Code: `src/amlop_ca1/train_abacked.py`. Tests: `tests/test_train_abacked.py`.

Both versions use the shared leakage-safe order features from `features.py`: order value, item count, value per item, weekday, country, collection type and payment method. They also use the same 70/15/15 date split and the same metric names as `train_rz23`, so `compare_models` and the registry rank all team runs together. Customer activity fields and refunds stay excluded, for the point-in-time reasons in [cleaning-contract.md](cleaning-contract.md).

## v1: logistic regression baseline

- Standardised numeric features, one-hot categories, `class_weight="balanced"`, threshold 0.5.
- Chosen as a simple, explainable baseline. Its coefficients show which order attributes push risk up.

## Diagnosis after v1

On the base data (run `localtest-abacked-v1`, validation window 2023-03-15 to 2023-04-14, 144,978 orders):

| metric | v1 |
| --- | ---: |
| PR-AUC | 0.4171 |
| ROC-AUC | 0.8121 |
| precision @0.5 | 0.3070 |
| recall @0.5 | 0.7922 |
| F1 | 0.4425 |
| false positives / true positives | 35,310 / 15,639 |

Balanced weighting finds most fraud, but about 2.3 legitimate orders are flagged for every fraud caught. That is the "flags loyal customers" problem the Trust & Safety team described, and their review time is limited. A linear model can only add per-feature effects. It cannot learn combinations such as a particular payment method together with a high value per item in one country. That points to two changes: a non-linear model that learns interactions, and a threshold chosen on validation data instead of 0.5.

## v2: histogram gradient boosting with a tuned threshold

- `HistGradientBoostingClassifier`: up to 400 iterations, learning rate 0.1, 31 leaves, at least 100 samples per leaf, L2 1.0, balanced class weights.
- Early stopping on 10% of the training rows. It stopped at 190 iterations on the base data.
- The threshold with the best validation F1 (0.6162 on base) is stored inside the saved model (`FixedThresholdClassifier`), so `predict()` matches the logged metrics.

| metric (validation) | v1 | v2 |
| --- | ---: | ---: |
| PR-AUC | 0.4171 | 0.4581 |
| ROC-AUC | 0.8121 | 0.8156 |
| precision | 0.3070 | 0.4232 |
| recall | 0.7922 | 0.6087 |
| F1 | 0.4425 | 0.4992 |
| false positives | 35,310 | 16,378 |
| test PR-AUC | 0.3472 | 0.3926 |

v2 roughly halves the false alarms (35,310 to 16,378), at the cost of lower recall, and raises PR-AUC by 0.041. Test PR-AUC is lower than validation for both versions. The test window is the latest month, which suggests some drift over time; this is worth watching as new batches arrive.

## Team comparison on the base data

Same split and rows for every run, ranked by validation PR-AUC as in `compare_models`:

| run | valid PR-AUC | valid F1 | precision | recall | test PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| abacked v2 | 0.4581 | 0.4992 | 0.4232 | 0.6087 | 0.3926 |
| r-z23 v2 | 0.4554 | 0.5034 | 0.4271 | 0.6127 | 0.3903 |
| r-z23 v1 | 0.4503 | 0.1269 | 0.6781 | 0.0700 | 0.3883 |
| abacked v1 | 0.4171 | 0.4425 | 0.3070 | 0.7922 | 0.3472 |

These numbers come from a local training run on 29 Nov 2026 (`batch=localtest`, local MLflow store), not from the team's Elastic Beanstalk server. Re-run `python -m amlop_ca1.pipeline --batch base` (or each `train_*` module) against the team server so the runs appear in the live MLflow UI before the review. The top two runs are close: abacked v2 leads on PR-AUC, r-z23 v2 on F1. The team should confirm the champion at the review and record it with `python -m amlop_ca1.registry --promote-run <run_id>` if it differs from the automatic ranking.

Training time on 4 CPU cores with the full base data: v1 about 7 to 11 s, v2 about 12 to 18 s, including MLflow logging.
