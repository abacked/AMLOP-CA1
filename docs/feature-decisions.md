# Eligible features, skew and outlier decisions

The production baseline uses seven order-time predictors. Refunds, targets,
identifiers and customer activity are excluded. Customer verification status and
account age also remain excluded until historical availability is established.
Order month is excluded because the supplied batch covers November–May and its
generalisation was not established. Weekday remains a repeated calendar signal.

## Training-only skew comparison

Run `python -m amlop_ca1.skew_experiment` with `PYTHONPATH=src` to reproduce the
raw/log comparison. It uses the same chronological split as the model modules,
balanced logistic regression, training-fitted median imputation, optional
`log1p` on order value, item count and value per item, then training-fitted
scaling and one-hot encoding. Weekday and missing indicators are not logged.
The raw and log candidates use the same rows and classification threshold.
The test partition is reserved and is not evaluated or used for this choice.

Executed on the supplied base data on 30 November 2026:

| Split | Rows |
| --- | ---: |
| Training, before 15 March 2023 | 660,772 |
| Validation, 15 March–13 April 2023 | 144,978 |
| Reserved test, 14 April onward | 144,121 |

| Logistic candidate | Validation PR-AUC | Precision at 0.5 | Recall at 0.5 |
| --- | ---: | ---: | ---: |
| Raw eligible measurements | 0.4171 | 0.3070 | 0.7922 |
| Log-transformed eligible measurements | 0.4340 | 0.2915 | 0.7887 |

The monotonic transform improves this linear model's ranking on validation, but
slightly reduces precision at the fixed threshold. It is a reproducible candidate,
not a replacement for the already-logged model versions. Current nonlinear v2
models remain unchanged; a new model version would need its own logged
validation and threshold review. The result JSON is written under
`reports/generated/`, outside source control.

## Outliers and imbalance

Nonfinite/negative measurements and fractional counts are invalid and handled
by cleaning. Valid high values are retained: unusual order sizes can be fraud
signals, and an IQR rule alone cannot establish that a value is erroneous.
There is no clipping boundary fitted on the complete dataset. The model
experiment above offers a magnitude-compression alternative that retains rows.
The feature safety ceiling protects numerical operations, not a business cap.

Class imbalance is addressed in training rather than by resampling the full
dataset. Joshua's models use balanced class weights; Ivin's v2 uses the training
fraud/non-fraud ratio. Threshold selection uses validation outcomes. Final test
outcomes are reported after choices, with precision, recall, F1 and PR-AUC.
Neither class weights nor imputation/encoding/scaling is fitted on held-out rows.

These choices preserve traceable source rows and avoid target/future-history
leakage. They do not establish generalisation beyond the observed time window;
new batches still require drift checks and re-evaluation.
