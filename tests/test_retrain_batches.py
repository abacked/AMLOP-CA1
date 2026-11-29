"""Run from the repo root: python -m pytest -q tests/test_retrain_batches.py.

Simulates a future batch from the base CSVs: a sample of orders is split by date
into an "old" and a "new" batch, each written as its own three files. Each batch
is cleaned on its own, as the ETL will, then both are combined to retrain. The
last two tests run the Prefect pipeline on that data without MySQL. Uses only
the supplied base data; skipped when the base CSVs are not available.
"""

import logging
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from amlop_ca1 import cleaning, train_rz23  # noqa: E402

DATA_DIR = Path(os.environ.get("SPBUY_DATA_DIR", REPO / "data"))
SAMPLE_LABELS = 30000
NEW_BATCH_START = "2023-04-01"

# Warnings raised inside MLflow itself, so tests still pass under pytest -W error.
pytestmark = [
    pytest.mark.filterwarnings("ignore:The ``noload`` loader strategy is deprecated"),
    pytest.mark.filterwarnings("ignore:Operation with range is deprecated"),
    pytest.mark.filterwarnings("ignore:Hint.*Inferred schema contains integer column"),
    pytest.mark.filterwarnings("ignore:codecs.open\\(\\) is deprecated"),
    pytest.mark.filterwarnings("ignore:.*Any type hint is inferred as AnyType"),
]


def is_lfs_pointer(path):
    with open(path, "rb") as handle:
        return handle.read(40).startswith(b"version https://git-lfs")


@pytest.fixture(scope="module")
def batch_dir(tmp_path_factory):
    labels_file = DATA_DIR / "labels_base.csv"
    if not labels_file.exists() or is_lfs_pointer(labels_file):
        pytest.skip(f"_base CSVs not found in {DATA_DIR} (or they are Git LFS pointers)")
    logging.getLogger("amlop_ca1").setLevel(logging.ERROR)
    customers, orders, labels = cleaning.load_batch(DATA_DIR, "base")
    labels = labels.sample(SAMPLE_LABELS, random_state=0)

    order_key = orders["country_code"].str.upper() + "|" + orders["order_id"]
    label_key = labels["country_code"].str.upper() + "|" + labels["order_id"]
    orders = orders[order_key.isin(label_key)]
    order_key = order_key[orders.index]
    dates = pd.to_datetime(orders["order_date"], format="mixed", errors="coerce")

    out = tmp_path_factory.mktemp("batches")
    for batch, in_batch in [("old", dates < NEW_BATCH_START), ("new", dates >= NEW_BATCH_START)]:
        batch_orders = orders[in_batch]
        batch_labels = labels[label_key.isin(order_key[in_batch])]
        customer_key = customers["country_code"].str.upper() + "|" + customers["customer_id"]
        wanted = batch_labels["country_code"].str.upper() + "|" + batch_labels["customer_id"]
        batch_orders.to_csv(out / f"orders_{batch}.csv", index=False)
        batch_labels.to_csv(out / f"labels_{batch}.csv", index=False)
        customers[customer_key.isin(wanted)].to_csv(out / f"customers_{batch}.csv", index=False)
    return out


@pytest.fixture(scope="module")
def cleaned(batch_dir):
    return {batch: cleaning.clean_and_merge(*cleaning.load_batch(batch_dir, batch)) for batch in ["old", "new"]}


@pytest.fixture(autouse=True)
def local_mlflow(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield
    mlflow.set_tracking_uri(None)


def test_batches_do_not_overlap(cleaned):
    old, new = cleaned["old"], cleaned["new"]
    assert len(old) > 0 and len(new) > 0
    assert old["order_date"].max() < new["order_date"].min()
    combined = pd.concat([old, new])
    assert not combined.duplicated(cleaning.ORDER_KEY).any()


def test_retraining_scores_on_the_new_batch(cleaned):
    combined = pd.concat([cleaned["old"], cleaned["new"]], ignore_index=True)
    train, valid, test, train_end, valid_end = train_rz23.split_by_date(combined)
    assert test["order_date"].min() >= cleaned["new"]["order_date"].min()

    old_only = train_rz23.split_by_date(cleaned["old"])
    assert valid_end > old_only[4]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_retrain_logs_named_run_for_new_batch(cleaned, version):
    combined = pd.concat([cleaned["old"], cleaned["new"]], ignore_index=True)
    run_id = train_rz23.train(combined, version=version, batch="new", device="cpu")

    run = mlflow.get_run(run_id)
    assert run.info.run_name == f"new-r-z23-{version}"
    assert run.data.tags["batch"] == "new"
    rows = int(run.data.params["train_rows"]) + int(run.data.params["valid_rows"]) + int(run.data.params["test_rows"])
    assert rows == len(combined)
    assert 0 < run.data.metrics["test_pr_auc"] <= 1


# The Prefect flow with the two database steps swapped out, so these run without MySQL.

@pytest.fixture(scope="module")
def prefect_server():
    pytest.importorskip("prefect")
    from prefect.testing.utilities import prefect_test_harness
    with prefect_test_harness():
        yield


@pytest.fixture
def flow_without_db(cleaned, prefect_server, monkeypatch, tmp_path):
    from prefect import task
    from prefect.cache_policies import NO_CACHE
    from amlop_ca1 import pipeline

    combined = pd.concat([cleaned["old"], cleaned["new"]], ignore_index=True)

    @task(cache_policy=NO_CACHE)
    def fake_load(batch, data_dir, url_prefix, urls, force_reload):
        return {"status": "loaded", "batch": batch}

    @task(cache_policy=NO_CACHE)
    def fake_read():
        return combined, {"orders": len(combined)}

    monkeypatch.setattr(pipeline, "extract_and_load", fake_load)
    monkeypatch.setattr(pipeline, "read_training_data", fake_read)
    monkeypatch.setattr(pipeline, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-fraud")
    monkeypatch.setattr(train_rz23, "EXPERIMENT", "test-fraud")
    return pipeline, combined


def test_pipeline_runs_are_linked_to_the_execution_and_all_data(flow_without_db):
    from amlop_ca1 import registry
    pipeline, combined = flow_without_db

    result = pipeline.fraud_pipeline(batch="new")
    runs = mlflow.search_runs(experiment_names=["test-fraud"],
                              filter_string=f"tags.etl_run = '{result['etl_run']}'")
    assert len(runs) == len(pipeline.TEAM_MODELS)
    for _, run in runs.iterrows():
        assert run["tags.batch"] == "new"
        assert run["tags.mlflow.runName"] == f"{result['etl_run']}-{run['tags.contributor']}-{run['tags.version']}"
        rows = int(run["params.train_rows"]) + int(run["params.valid_rows"]) + int(run["params.test_rows"])
        assert rows == len(combined)

    champion = mlflow.MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, "champion")
    assert champion.run_id in set(runs["run_id"])


def test_one_failed_model_leaves_the_champion_unchanged(flow_without_db, tmp_path, monkeypatch):
    from sklearn.dummy import DummyClassifier
    from amlop_ca1 import registry, train_abacked
    pipeline, combined = flow_without_db

    # An existing champion from an earlier run.
    mlflow.set_experiment("test-fraud")
    with mlflow.start_run(run_name="earlier") as run:
        mlflow.sklearn.log_model(DummyClassifier().fit([[0], [1]], [0, 1]), name="model")
    old_version = registry.register_run(run.info.run_id)
    registry.set_alias("champion", old_version)

    def broken_train(*args, **kwargs):
        raise RuntimeError("training failed")

    monkeypatch.setattr(train_abacked, "train", broken_train)
    with pytest.raises(RuntimeError, match="training failed"):
        pipeline.fraud_pipeline(batch="new")

    champion = mlflow.MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, "champion")
    assert champion.version == old_version
    assert not (tmp_path / "reports").exists()
