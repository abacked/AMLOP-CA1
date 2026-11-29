"""Metadata portability regressions; integration uses only a fresh loopback DB."""
from decimal import Decimal
import ipaddress
import os
from pathlib import Path
import uuid

import pymysql
import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

from infra.mlflow import migrate_metadata as migration


def test_float_and_decimal_parity_keeps_full_precision():
    value = 0.12345678912345678
    assert migration._canonical(value) == migration._canonical(Decimal(str(value)))
    assert migration._canonical(value) != migration._canonical(round(value, 10))


def test_refuses_fraud_database_before_connecting(tmp_path):
    engine = create_engine("mysql+pymysql://root@127.0.0.1/fraud_detection")
    try:
        with pytest.raises(ValueError, match="dedicated mlflow database"):
            migration.copy_metadata(tmp_path / "unused.db", engine)
    finally:
        engine.dispose()


def test_requires_rehearsal_for_other_mlflow_versions(monkeypatch, tmp_path):
    monkeypatch.setattr(migration, "version", lambda package: "0.0.0")
    with pytest.raises(ValueError, match="Rehearse migrations"):
        migration.copy_metadata(tmp_path / "unused.db", None)


@pytest.mark.filterwarnings(
    "ignore:The ``noload`` loader strategy is deprecated.*:sqlalchemy.exc.SADeprecationWarning"
)
def test_mysql_migration_preserves_zero_ids_metrics_aliases_and_history(tmp_path):
    host = os.environ.get("MYSQL_TEST_HOST")
    if not host:
        pytest.skip("Set MYSQL_TEST_* for disposable local MySQL integration")
    if host != "localhost":
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            pytest.fail("Migration integration permits loopback MySQL only")
    from mlflow import MlflowClient

    source_uri = "sqlite:///" + (tmp_path / "source.db").as_posix()
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    source = MlflowClient(tracking_uri=source_uri, registry_uri=source_uri)
    experiment = source.create_experiment("migration-regression", artifacts.as_uri())
    run = source.create_run(experiment, tags={"purpose": "metadata migration regression"})
    score = 0.12345678912345678
    source.log_metric(run.info.run_id, "precision_regression", score)
    source.set_terminated(run.info.run_id)
    source.create_registered_model("migration-regression")
    model = source.create_model_version("migration-regression", artifacts.as_uri(), run.info.run_id)
    source.set_registered_model_alias("migration-regression", "champion", model.version)

    name = "test_amlop_metadata_migration_" + uuid.uuid4().hex[:12]
    credentials = dict(host=host, port=int(os.environ.get("MYSQL_TEST_PORT", "3306")),
                       user=os.environ.get("MYSQL_TEST_USER", "root"),
                       password=os.environ.get("MYSQL_TEST_PASSWORD", ""))
    connection = pymysql.connect(**credentials, autocommit=True)
    with connection.cursor() as cursor:
        cursor.execute(f"CREATE DATABASE {name} CHARACTER SET utf8mb4 COLLATE utf8mb4_bin")
    uri = URL.create("mysql+pymysql", database=name, username=credentials["user"],
                     password=credentials["password"], host=host, port=credentials["port"])
    engine = create_engine(uri, hide_parameters=True)
    try:
        evidence = migration.copy_metadata(tmp_path / "source.db", engine)
        assert evidence["row_hashes_match"] and evidence["foreign_keys_valid"]
        target = MlflowClient(tracking_uri=uri.render_as_string(hide_password=False),
                             registry_uri=uri.render_as_string(hide_password=False))
        assert target.get_experiment("0").name == "Default"
        assert target.get_run(run.info.run_id).data.metrics["precision_regression"] == score
        assert target.get_model_version_by_alias("migration-regression", "champion").run_id == run.info.run_id
        with pytest.raises(ValueError, match="refusing to overwrite history"):
            migration.copy_metadata(tmp_path / "source.db", engine)
        assert target.get_run(run.info.run_id).info.status == "FINISHED"
    finally:
        engine.dispose()
        # Only the fresh, locally generated test database above is removed.
        assert name.startswith("test_amlop_metadata_migration_") and name.replace("_", "").isalnum()
        with connection.cursor() as cursor:
            cursor.execute(f"DROP DATABASE {name}")
        connection.close()
