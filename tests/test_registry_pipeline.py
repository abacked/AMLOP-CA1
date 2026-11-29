"""Tests for registry.py (always run) and the Prefect pipeline (needs local MySQL).

Both use a temporary SQLite MLflow store, never the team server.
"""

import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from amlop_ca1 import cleaning, registry  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning"),
    pytest.mark.filterwarnings("ignore::UserWarning"),
]


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-fraud")
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(None)


def log_fake_run(name, contributor, version, pr_auc, f1, etl_run="etl-x"):
    mlflow.set_experiment("test-fraud")
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"contributor": contributor, "version": version, "batch": "b", "etl_run": etl_run})
        metrics = {"pr_auc": pr_auc, "f1": f1, "precision": 0.5, "recall": 0.5, "roc_auc": 0.8}
        mlflow.log_metrics({f"{split}_{k}": v for split in ("valid", "test") for k, v in metrics.items()})
        model = DummyClassifier().fit([[0], [1]], [0, 1])
        mlflow.sklearn.log_model(model, name="model")
    return run.info.run_id


def test_top_two_are_registered_with_aliases(tracking):
    log_fake_run("a-v1", "a", "v1", 0.30, 0.40)
    best = log_fake_run("a-v2", "a", "v2", 0.50, 0.45)
    second = log_fake_run("b-v1", "b", "v1", 0.45, 0.20)
    log_fake_run("other", "b", "v2", 0.99, 0.99, etl_run="etl-other")

    from amlop_ca1.compare_models import compare
    table = registry.latest_per_model(compare(registry.find_runs(etl_run="etl-x", experiment="test-fraud")))
    assert list(table["run_id"])[:2] == [best, second]

    promoted = registry.register_top_two(table, model_name="test-model")
    client = MlflowClient()
    champion = client.get_model_version_by_alias("test-model", "champion")
    challenger = client.get_model_version_by_alias("test-model", "challenger")
    assert champion.run_id == best and challenger.run_id == second
    assert [p["alias"] for p in promoted] == ["champion", "challenger"]
    assert champion.tags["contributor"] == "a"
    for alias in ("champion", "challenger"):
        restored = mlflow.sklearn.load_model(f"models:/test-model@{alias}")
        assert restored.predict([[0], [1]]).tolist() == [0, 0]


def test_register_legacy_run_keeps_run_artifact_path():
    from types import SimpleNamespace
    from unittest.mock import Mock

    client = Mock()
    client.get_run.return_value = SimpleNamespace(data=SimpleNamespace(tags={}), outputs=None)
    client.create_model_version.return_value = SimpleNamespace(version="1")
    assert registry.register_run("legacy-run", "legacy-model", client) == "1"
    assert client.create_model_version.call_args.kwargs["source"] == "runs:/legacy-run/model"


def test_register_ambiguous_logged_models_does_not_create_version():
    from types import SimpleNamespace
    from unittest.mock import Mock

    client = Mock()
    client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(tags={}), outputs=SimpleNamespace(model_outputs=[
            SimpleNamespace(model_id="one"), SimpleNamespace(model_id="two"),
        ]))
    client.get_logged_model.side_effect = [
        SimpleNamespace(name="model", model_id="one", artifact_location="file:///one"),
        SimpleNamespace(name="model", model_id="two", artifact_location="file:///two"),
    ]
    with pytest.raises(ValueError, match="multiple model outputs"):
        registry.register_run("ambiguous-run", "test-model", client)
    client.create_model_version.assert_not_called()


def test_team_can_promote_a_different_run(tracking):
    first = log_fake_run("a-v2", "a", "v2", 0.50, 0.45)
    other = log_fake_run("b-v2", "b", "v2", 0.48, 0.47)
    from amlop_ca1.compare_models import compare
    registry.register_top_two(compare(registry.find_runs(etl_run="etl-x", experiment="test-fraud")),
                              model_name="test-model")
    registry.promote_run(other, model_name="test-model")
    client = MlflowClient()
    assert client.get_model_version_by_alias("test-model", "champion").run_id == other
    assert client.get_model_version_by_alias("test-model", "challenger").run_id == first


def test_find_runs_needs_a_filter(tracking):
    with pytest.raises(ValueError):
        registry.find_runs()


# ------------------------------------------------------------ pipeline (MySQL)

def synthetic_batch(folder, suffix, n=1500, seed=0):
    """Random but learnable labelled orders spread over 90 days."""
    rng = np.random.default_rng(seed)
    countries = rng.choice(["MY", "PH", "TH"], n)
    payment = rng.choice(["credit card", "payment on delivery", "paypal"], n)
    value = rng.lognormal(3, 1, n)
    fraud = ((payment == "payment on delivery") & (value > 30)) | (rng.random(n) < 0.05)
    order_ids = [f"{suffix[:2]}{i:08d}" for i in range(n)]
    customer_ids = [f"c{i % 400:09d}" for i in range(n)]
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D")
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "country_code": countries, "order_id": order_ids, "collect_type": rng.choice(["delivery", "pickup"], n),
        "payment_method": payment, "order_value": value, "num_items_ordered": rng.integers(1, 6, n).astype(float),
        "refund_value": 0.0, "order_date": dates.strftime("%Y/%m/%d"),
    }).to_csv(folder / f"orders_{suffix}.csv", index=False)
    pd.DataFrame({"country_code": countries, "order_id": order_ids, "customer_id": customer_ids,
                  "is_fraud": fraud.astype(int)}).to_csv(folder / f"labels_{suffix}.csv", index=False)
    customers = pd.DataFrame({"country_code": countries, "customer_id": customer_ids}).drop_duplicates()
    customers = customers.assign(mobile_verified="True", num_orders_last_50days=1,
                                 num_cancelled_orders_last_50days=0, num_refund_orders_last_50days=0,
                                 total_payment_last_50days=10.0, num_associated_customers=1,
                                 first_order_datetime="2022-01-01 00:00:00")
    customers[cleaning.CUSTOMER_COLUMNS].to_csv(
        folder / f"customers_{suffix}.csv", index=False)
    return folder


def test_pipeline_loads_retrains_registers_and_reports(tracking, tmp_path, monkeypatch):
    pytest.importorskip("prefect")
    from test_etl import _admin_settings

    settings, name = _admin_settings()
    import pymysql
    admin = pymysql.connect(**settings, autocommit=True)
    with admin.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS `{name}`")
        cur.execute(f"CREATE DATABASE `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin")
    for key, value in {"DB_HOST": settings["host"], "DB_PORT": str(settings["port"]), "DB_NAME": name,
                       "DB_USER": settings["user"], "DB_PASSWORD": settings["password"],
                       "DB_SSL_CA": "", "DB_SSL_DISABLED": "true"}.items():
        monkeypatch.setenv(key, value)

    from prefect.testing.utilities import prefect_test_harness
    from amlop_ca1 import pipeline

    from amlop_ca1 import train_rz23
    monkeypatch.setattr(pipeline, "REPORT_DIR", tmp_path / "reports")
    # train_rz23 reads the experiment name at import; earlier tests may have imported it.
    monkeypatch.setattr(train_rz23, "EXPERIMENT", "test-fraud")
    folder = synthetic_batch(tmp_path / "data", "syn1")
    try:
        with prefect_test_harness():
            result = pipeline.fraud_pipeline(batch="syn1", data_dir=str(folder))
            assert result["etl"]["status"] == "loaded"
            assert len(result["trained"]) == len(pipeline.TEAM_MODELS)
            runs = mlflow.search_runs(experiment_names=["test-fraud"],
                                      filter_string=f"tags.etl_run = '{result['etl_run']}'")
            assert len(runs) == len(pipeline.TEAM_MODELS)
            assert all(name.startswith(result["etl_run"]) for name in runs["tags.mlflow.runName"])
            champion = MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, "champion")
            assert champion.run_id in set(runs["run_id"])
            assert Path(result["report"]).read_text().startswith("# Fraud pipeline run")

            # Same files again: nothing new, so no retraining.
            again = pipeline.fraud_pipeline(batch="syn1", data_dir=str(folder))
            assert again["etl"]["status"] == "already_loaded" and again["trained"] == []
    finally:
        with admin.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS `{name}`")
        admin.close()


@pytest.mark.parametrize("uri,expected", [
    ("https://user:password@example.com:8443/private-token?token=secret#fragment", "https://example.com:8443"),
    ("http://[::1]:5000/a?token=secret", "http://[::1]:5000"),
    ("sqlite:////private/location/tracking.db", "sqlite tracking store"),
    ("https://example.com:invalid", "tracking store (address hidden)"),
])
def test_tracking_description_does_not_publish_credentials_or_tokens(uri, expected):
    from amlop_ca1.pipeline import safe_tracking_uri
    assert safe_tracking_uri(uri) == expected


def test_published_report_redacts_tracking_credentials(tmp_path, monkeypatch):
    from amlop_ca1 import pipeline
    captured = {}
    monkeypatch.setattr(pipeline, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "create_markdown_artifact", lambda **kw: captured.update(kw))
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "http://example-user:example-password@example.com/private-token?token=example-secret")
    target = pipeline.publish_report.fn("safe-review", {}, {}, pd.DataFrame(), [], 1)
    report = Path(target).read_text()
    assert "http://example.com" in report
    for sensitive in ("example-user", "example-password", "private-token", "example-secret"):
        assert sensitive not in report
        assert sensitive not in captured["markdown"]
