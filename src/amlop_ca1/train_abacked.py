"""Train abacked's fraud models and log them to MLflow.

Both versions use the same leakage-safe order features (features.py) and the
same date split and metrics as train_rz23, so all team runs can be compared
with compare_models:

- v1: logistic regression on scaled features with balanced class weights and a
  0.5 threshold. A simple, explainable linear baseline.
- v2: histogram gradient boosting with balanced class weights, early stopping
  on an internal split of the training rows, and the threshold with the best
  validation F1 stored inside the model so predict() matches the logged metrics.

Why v2 follows v1: a linear model can only add up per-feature effects, so it
cannot learn interactions such as "high value per item paid on delivery in one
country". Balanced weights already push recall up, so v1's diagnostics
(confusion matrix and the precision/recall at 0.5, logged as metrics) show where
precision is lost; v2 targets that with a non-linear model and a tuned threshold.

    PYTHONPATH=src python -m amlop_ca1.train_abacked --version v2

The ETL calls train() with the labelled orders read back from the database.
Set MLFLOW_TRACKING_URI to log to the team server, otherwise MLflow logs
locally. MLFLOW_EXPERIMENT_NAME picks the experiment.
"""

import argparse
import os

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from amlop_ca1 import cleaning
from amlop_ca1.features import REQUIRED_COLUMNS, make_feature_pipeline
from amlop_ca1.train_rz23 import best_threshold, scores, split_by_date


CONTRIBUTOR = "abacked"
TARGET = "is_fraud"
PARAMS = {
    "v1": {"C": 1.0, "class_weight": "balanced", "max_iter": 1000},
    "v2": {
        "learning_rate": 0.1, "max_iter": 400, "max_leaf_nodes": 31,
        "min_samples_leaf": 100, "l2_regularization": 1.0,
        "class_weight": "balanced", "early_stopping": True,
        "validation_fraction": 0.1, "n_iter_no_change": 20,
    },
}
MODEL_NAMES = {"v1": "LogisticRegression", "v2": "HistGradientBoostingClassifier"}


def experiment_name():
    return os.environ.get("MLFLOW_EXPERIMENT_NAME", "amlop-ca1-fraud")


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def build_model(version):
    if version == "v1":
        return Pipeline([
            ("features", make_feature_pipeline(scale_numeric=True)),
            ("model", LogisticRegression(**PARAMS["v1"], random_state=42)),
        ])
    return Pipeline([
        ("features", make_feature_pipeline()),
        # A handful of columns, so a dense array is small and HGB needs it.
        ("dense", FunctionTransformer(_dense, accept_sparse=True)),
        ("model", HistGradientBoostingClassifier(**PARAMS["v2"], random_state=42)),
    ])


def confusion(y, prob, threshold, prefix):
    tn, fp, fn, tp = confusion_matrix(y, (prob >= threshold).astype(int), labels=[0, 1]).ravel()
    return {f"{prefix}_tn": tn, f"{prefix}_fp": fp, f"{prefix}_fn": fn, f"{prefix}_tp": tp}


def train(df, version="v2", run_name=None, batch="base", device=None):
    """Fit on labelled orders, log one MLflow run and return its run id.

    device is accepted so the ETL can call every team module the same way; these
    scikit-learn models always run on the CPU.
    """
    df = df.dropna(subset=["order_date"])
    train_df, valid_df, test_df, train_end, valid_end = split_by_date(df)
    columns = list(REQUIRED_COLUMNS)

    model = build_model(version)
    model.fit(train_df[columns], train_df[TARGET])
    valid_prob = model.predict_proba(valid_df[columns])[:, 1]
    test_prob = model.predict_proba(test_df[columns])[:, 1]
    threshold = 0.5
    if version == "v2":
        threshold = best_threshold(valid_df[TARGET], valid_prob)
        model = FixedThresholdClassifier(FrozenEstimator(model), threshold=threshold)
        model.fit(valid_df[columns], valid_df[TARGET])

    params = {"model": MODEL_NAMES[version], **PARAMS[version]}
    if version == "v2":
        fitted = model.estimator.estimator["model"]
        params["n_iter_fitted"] = fitted.n_iter_

    mlflow.set_experiment(experiment_name())
    with mlflow.start_run(run_name=run_name or f"{batch}-{CONTRIBUTOR}-{version}") as run:
        mlflow.set_tags({"contributor": CONTRIBUTOR, "version": version, "batch": batch})
        mlflow.log_params(params)
        mlflow.log_params({
            "threshold": round(threshold, 4),
            "train_end": str(train_end.date()),
            "valid_end": str(valid_end.date()),
            "train_rows": len(train_df),
            "valid_rows": len(valid_df),
            "test_rows": len(test_df),
            "train_fraud_rate": round(float(train_df[TARGET].mean()), 4),
        })
        mlflow.log_metrics(scores(valid_df[TARGET], valid_prob, threshold, "valid"))
        mlflow.log_metrics(scores(test_df[TARGET], test_prob, threshold, "test"))
        mlflow.log_metrics(confusion(valid_df[TARGET], valid_prob, threshold, "valid"))
        mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle",
            input_example=train_df[columns].head(5),
        )
    return run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--batch", default="base")
    parser.add_argument("--version", default="v2", choices=list(PARAMS))
    args = parser.parse_args()

    customers, orders, labels = cleaning.load_batch(args.data_dir, args.batch)
    df = cleaning.clean_and_merge(customers, orders, labels)
    print("run id:", train(df, version=args.version, batch=args.batch))
