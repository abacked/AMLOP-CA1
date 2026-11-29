"""Run from the repo root: python -m pytest -q tests/test_train_abacked.py.

Trains abacked's v1/v2 on a small synthetic table logged to a temporary MLflow store.
"""

import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amlop_ca1 import train_abacked  # noqa: E402
from amlop_ca1.features import REQUIRED_COLUMNS  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning"),
    pytest.mark.filterwarnings("ignore::UserWarning"),
]


@pytest.fixture
def merged():
    rng = np.random.default_rng(1)
    n = 800
    df = pd.DataFrame({
        "country_code": rng.choice(["MY", "PH", "BD"], n),
        "order_id": [f"{i:010d}" for i in range(n)],
        "order_value": rng.uniform(5, 200, n),
        "num_items_ordered": rng.integers(1, 6, n).astype(float),
        "collect_type": rng.choice(["delivery", "pickup"], n),
        "payment_method": rng.choice(["credit card", "payment on delivery", "unknown"], n),
        "order_date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
        "refund_value": rng.uniform(0, 50, n),
    })
    df["is_fraud"] = (((df["payment_method"] == "payment on delivery") & (df["order_value"] > 100))
                      | (rng.random(n) < 0.05)).astype("int8")
    return df


@pytest.fixture(autouse=True)
def local_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-abacked")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield
    mlflow.set_tracking_uri(None)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_train_logs_comparable_run_and_model_reloads(merged, version):
    run_id = train_abacked.train(merged, version=version, batch="test")
    run = mlflow.get_run(run_id)
    assert run.info.run_name == f"test-abacked-{version}"
    assert run.data.tags["contributor"] == "abacked" and run.data.tags["batch"] == "test"
    # Same metric names as train_rz23, so compare_models can rank them together.
    for name in ["valid_precision", "valid_recall", "valid_f1", "valid_pr_auc", "valid_roc_auc", "test_pr_auc"]:
        assert 0 <= run.data.metrics[name] <= 1
    counts = sum(run.data.metrics[f"valid_{k}"] for k in ("tn", "fp", "fn", "tp"))
    assert counts == int(run.data.params["valid_rows"])
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    assert model.predict_proba(merged[list(REQUIRED_COLUMNS)].head(5)).shape == (5, 2)


def test_v2_learns_the_interaction_better_than_v1(merged):
    v1 = mlflow.get_run(train_abacked.train(merged, version="v1")).data.metrics
    v2 = mlflow.get_run(train_abacked.train(merged, version="v2")).data.metrics
    assert v2["valid_pr_auc"] > v1["valid_pr_auc"]


def test_v2_predict_uses_logged_threshold(merged):
    run_id = train_abacked.train(merged, version="v2")
    threshold = float(mlflow.get_run(run_id).data.params["threshold"])
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    rows = merged[list(REQUIRED_COLUMNS)]
    prob = model.predict_proba(rows)[:, 1]
    close = np.isclose(prob, threshold, atol=1e-4)
    assert (model.predict(rows)[~close] == (prob >= threshold).astype(int)[~close]).all()


def test_models_only_see_allowlisted_features(merged):
    for version in ("v1", "v2"):
        model = train_abacked.build_model(version)
        model.fit(merged[list(REQUIRED_COLUMNS)], merged["is_fraud"])
        names = model["features"].get_feature_names_out()
        assert not any("is_fraud" in n or "refund" in n or "customer" in n for n in names)
