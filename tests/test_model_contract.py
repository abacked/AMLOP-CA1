"""Run from the repo root: python -m pytest -q tests/test_model_contract.py.

Checks every team training module the same way, so the ETL can retrain all
models with one call and compare_models can rank them. To cover a module, add
it to TRAINERS with its versions. A module must provide CONTRIBUTOR and
train(df, version, batch=...), which fits on the cleaned, merged table from
cleaning.clean_and_merge, logs one MLflow run and returns its run id.

Trains on synthetic rows and logs to a temporary local MLflow store.
"""

import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amlop_ca1 import train_abacked, train_rz23  # noqa: E402
from amlop_ca1.features import REQUIRED_COLUMNS  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore:The ``noload`` loader strategy is deprecated"),
    pytest.mark.filterwarnings("ignore:Operation with range is deprecated"),
    pytest.mark.filterwarnings("ignore:Hint.*Inferred schema contains integer column"),
    pytest.mark.filterwarnings("ignore:codecs.open\\(\\) is deprecated"),
    pytest.mark.filterwarnings("ignore:.*Any type hint is inferred as AnyType"),
]

TRAINERS = [(train_rz23, ["v1", "v2"]), (train_abacked, ["v1", "v2"])]
CASES = [(module, version) for module, versions in TRAINERS for version in versions]
IDS = [f"{module.CONTRIBUTOR}-{version}" for module, version in CASES]
METRICS = [f"{split}_{name}" for split in ["valid", "test"]
           for name in ["precision", "recall", "f1", "pr_auc", "roc_auc"]]


def make_merged():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "country_code": rng.choice(["MY", "PH", "BD"], n),
        "order_id": [f"{i:010d}" for i in range(n)],
        "customer_id": [f"{i % 200:010d}" for i in range(n)],
        "order_value": rng.uniform(5, 200, n),
        "num_items_ordered": rng.integers(1, 6, n).astype(float),
        "collect_type": rng.choice(["delivery", "pickup"], n),
        "payment_method": rng.choice(["credit card", "cash", "unknown"], n),
        "order_date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
        "refund_value": rng.uniform(0, 50, n),
    })
    df["is_fraud"] = ((df["country_code"] == "BD") & (rng.random(n) < 0.6)).astype("int8")
    return df


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    # Train each version once and share the runs across the checks below.
    old_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path_factory.mktemp('mlflow') / 'mlflow.db'}")
    merged = make_merged()
    run_ids = {}
    for module, version in CASES:
        run_ids[(module.CONTRIBUTOR, version)] = module.train(merged, version, batch="contract")
    yield merged, run_ids
    mlflow.set_tracking_uri(old_uri)


@pytest.mark.parametrize("module, version", CASES, ids=IDS)
def test_run_is_named_and_tagged(runs, module, version):
    _, run_ids = runs
    run = mlflow.get_run(run_ids[(module.CONTRIBUTOR, version)])
    assert run.info.status == "FINISHED"
    assert run.info.run_name == f"contract-{module.CONTRIBUTOR}-{version}"
    assert run.data.tags["contributor"] == module.CONTRIBUTOR
    assert run.data.tags["version"] == version
    assert run.data.tags["batch"] == "contract"


@pytest.mark.parametrize("module, version", CASES, ids=IDS)
def test_common_metrics_logged(runs, module, version):
    _, run_ids = runs
    metrics = mlflow.get_run(run_ids[(module.CONTRIBUTOR, version)]).data.metrics
    for name in METRICS:
        assert 0 <= metrics[name] <= 1, name


@pytest.mark.parametrize("module, version", CASES, ids=IDS)
def test_saved_model_predicts_from_raw_columns(runs, module, version):
    merged, run_ids = runs
    model = mlflow.pyfunc.load_model(f"runs:/{run_ids[(module.CONTRIBUTOR, version)]}/model")
    pred = np.asarray(model.predict(merged[list(REQUIRED_COLUMNS)].head(20)))
    assert pred.shape == (20,)
    assert set(pred) <= {0, 1}


@pytest.mark.parametrize("module, version", CASES, ids=IDS)
def test_label_and_refund_do_not_change_predictions(runs, module, version):
    merged, run_ids = runs
    model = mlflow.pyfunc.load_model(f"runs:/{run_ids[(module.CONTRIBUTOR, version)]}/model")
    rows = merged[list(REQUIRED_COLUMNS)].head(100)
    before = model.predict(rows)
    changed = merged.head(100).copy()
    changed["is_fraud"] = 1 - changed["is_fraud"]
    changed["refund_value"] = changed["refund_value"] * 10
    after = model.predict(changed[list(REQUIRED_COLUMNS)])
    assert (np.asarray(before) == np.asarray(after)).all()


@pytest.mark.parametrize("module", [module for module, _ in TRAINERS],
                         ids=[module.CONTRIBUTOR for module, _ in TRAINERS])
def test_bad_input_fails_without_a_finished_run(runs, module):
    broken = make_merged().drop(columns=["order_value"])
    with pytest.raises(Exception):
        module.train(broken, "v1", batch="broken")
    finished = mlflow.search_runs(
        search_all_experiments=True,
        filter_string="tags.batch = 'broken' and attributes.status = 'FINISHED'",
    )
    assert finished.empty
