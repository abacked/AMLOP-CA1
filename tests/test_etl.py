"""Tests for db.py and etl.py.

The helper tests always run. The load tests need a disposable local MySQL and
use the same opt-in variables as test_schema.py (MYSQL_TEST_*). They create and
drop their own database, <MYSQL_TEST_DATABASE>_etl, so they never touch RDS or
the schema tests' tables.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amlop_ca1 import cleaning, db, etl  # noqa: E402


# ------------------------------------------------------------ small batch files

CUSTOMERS = [
    # country, id, mobile_verified, orders, cancelled, refunds, payment, associated, first_order
    ("MY", "c000000001", "True", 3, 0, 0, 30.5, 1, "2022-01-05 10:00:00"),
    ("MY", "c000000002", "False", 1, 0, 1, 12.25, 2, ""),
    ("PH", "c000000001", "True", 7, 1, 0, 99.0, 1, "2021-07-01 08:30:00"),
]
ORDERS = [
    # country, id, collect, payment, value, items, refund, date
    ("MY", "o000000001", "Delivery", "credit card", 20.0, 2.0, 0.0, "2023/01/10"),
    ("MY", "o000000002", "pickup", "", 5.5, 1.0, 5.5, "2023/01/11"),
    ("PH", "o000000001", "delivery", "payment on delivery", 7.25, 3.0, 0.0, "2023/01/12"),
    ("PH", "o000000009", "delivery", "credit card", -4.0, 1.0, 0.0, "2023/01/12"),  # rejected: bad value
    ("MY", "o000000001", "Delivery", "credit card", 20.0, 2.0, 0.0, "2023/01/10"),  # exact duplicate
]
LABELS = [
    ("MY", "o000000001", "c000000001", 0),
    ("MY", "o000000002", "c000000002", 1),
    ("PH", "o000000001", "c000000001", 0),
    ("PH", "o000000009", "c000000001", 1),  # order rejected, so label has no order
    ("MY", "o000000003", "c000000099", 2),  # rejected: label not 0/1
]


def write_batch(folder, suffix, customers=CUSTOMERS, orders=ORDERS, labels=LABELS):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(customers, columns=cleaning.CUSTOMER_COLUMNS).to_csv(folder / f"customers_{suffix}.csv", index=False)
    pd.DataFrame(orders, columns=cleaning.ORDER_COLUMNS).to_csv(folder / f"orders_{suffix}.csv", index=False)
    pd.DataFrame(labels, columns=cleaning.LABEL_COLUMNS).to_csv(folder / f"labels_{suffix}.csv", index=False)
    return folder


# ------------------------------------------------------------ helper tests

def test_sanitize_uri_drops_credentials_and_tokens():
    assert etl.sanitize_uri("https://user:pw@files.example.com:8443/a/orders_x.csv?sig=abc#f") == \
        "https://files.example.com:8443/a/orders_x.csv"
    assert etl.sanitize_uri("/home/me/data/orders_x.csv") == "orders_x.csv"


def test_manifest_uses_fixed_table_order():
    hashes = {"labels": "c" * 64, "customers": "a" * 64, "orders": "b" * 64}
    reordered = dict(reversed(list(hashes.items())))
    assert etl.manifest_sha256(hashes) == etl.manifest_sha256(reordered)
    assert len(etl.manifest_sha256(hashes)) == 64


@pytest.mark.parametrize("suffix", ["", "../x", "a b", "x" * 200, "new;drop"])
def test_bad_batch_suffix_is_refused(suffix):
    with pytest.raises(ValueError):
        etl.check_suffix(suffix)


def test_lfs_pointer_is_reported(tmp_path):
    for table in etl.TABLES:
        (tmp_path / f"{table}_base.csv").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        etl.resolve_sources("base", data_dir=tmp_path)


def test_url_prefix_builds_file_names(monkeypatch, tmp_path):
    seen = []

    def fake_download(url, dest, **_):
        seen.append(url)
        Path(dest).write_text("x")
        return Path(dest)

    monkeypatch.setattr(etl, "download", fake_download)
    sources = etl.resolve_sources("new1", data_dir=tmp_path, url_prefix="https://h.example/d")
    assert seen == [f"https://h.example/d/{t}_new1.csv" for t in etl.TABLES]
    assert sources["orders"][1] == "https://h.example/d/orders_new1.csv"


def test_validate_for_db_rejects_oversized_or_non_ascii_ids():
    frame = pd.DataFrame({"country_code": ["MY"] * 3,
                          "order_id": ["ok00000001", "x" * 129, "café000001"]},
                         index=[10, 11, 12])
    rejects = cleaning.RejectLog()
    kept = etl.validate_for_db("orders", frame, rejects)
    assert list(kept.index) == [10]
    assert sorted(rejects.to_frame()["source_row"].tolist()) == [11, 12]


def test_stage_file_escapes_text_and_marks_nulls():
    frame = pd.DataFrame({
        "country_code": pd.array(["MY"], dtype="string"),
        "order_id": pd.array(["o1"], dtype="string"),
        "collect_type": pd.array(["a\tb\\c"], dtype="string"),
        "payment_method": pd.array([pd.NA], dtype="string"),
        "order_value": [1.0], "num_items_ordered": [1.0], "refund_value": [np.nan],
        "order_date": [pd.Timestamp("2023-01-02")], "order_date_invalid": [0],
    }, index=[5])
    out = etl.stage_file_frame(frame, etl.ORDER_DB_COLUMNS, "b")
    assert out.loc[5, "collect_type"] == "a\\tb\\\\c"
    assert out.loc[5, "order_date"] == "2023-01-02"
    assert out.loc[5, "source_row"] == 5
    assert pd.isna(out.loc[5, "payment_method"]) and pd.isna(out.loc[5, "refund_value"])


def test_remote_database_requires_tls(monkeypatch):
    for key, value in {"DB_HOST": "db.example.com", "DB_USER": "u", "DB_SSL_CA": "",
                       "DB_SSL_DISABLED": "true"}.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match="DB_SSL_CA is required"):
        db.DbConfig.from_env().connect_kwargs()


def test_local_database_may_skip_tls(monkeypatch):
    for key, value in {"DB_HOST": "127.0.0.1", "DB_USER": "u", "DB_SSL_CA": "",
                       "DB_SSL_DISABLED": "true", "DB_PASSWORD": "secret"}.items():
        monkeypatch.setenv(key, value)
    config = db.DbConfig.from_env()
    assert "ssl_ca" not in config.connect_kwargs()
    assert "secret" not in config.describe()


def test_missing_ca_file_is_an_error(monkeypatch, tmp_path):
    for key, value in {"DB_HOST": "db.example.com", "DB_USER": "u",
                       "DB_SSL_CA": str(tmp_path / "missing.pem")}.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match="not found"):
        db.DbConfig.from_env().connect_kwargs()


def test_load_dotenv_does_not_override_existing(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nAMLOP_A=from_file\nexport AMLOP_B='quoted value'\nAMLOP_C=x=y\n")
    monkeypatch.setenv("AMLOP_A", "from_shell")
    monkeypatch.delenv("AMLOP_B", raising=False)
    monkeypatch.delenv("AMLOP_C", raising=False)
    db.load_dotenv(env)
    assert os.environ["AMLOP_A"] == "from_shell"
    assert os.environ["AMLOP_B"] == "quoted value"
    assert os.environ["AMLOP_C"] == "x=y"


def test_load_dotenv_strips_trailing_comments(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("AMLOP_D=etl  # local user\nAMLOP_E=pa#ss\nAMLOP_F='keep # this'\n")
    for key in ("AMLOP_D", "AMLOP_E", "AMLOP_F"):
        monkeypatch.delenv(key, raising=False)
    db.load_dotenv(env)
    assert os.environ["AMLOP_D"] == "etl"
    assert os.environ["AMLOP_E"] == "pa#ss"
    assert os.environ["AMLOP_F"] == "keep # this"


def test_schema_statements_cover_all_tables():
    text = " ".join(db.schema_statements()).lower()
    for table in ("ingestion_batches", "batch_sources", "customers", "orders", "labels", "rejected_rows"):
        assert f"create table if not exists {table}" in text


@pytest.mark.parametrize("value,expected", [("true", True), (" YES ", True), ("1", True),
                                           ("false", False), ("OFF", False), ("0", False)])
def test_security_flags_accept_explicit_boolean_values(monkeypatch, value, expected):
    monkeypatch.setenv("DB_SSL_VERIFY_CERT", value)
    assert db._flag("DB_SSL_VERIFY_CERT", True) is expected


@pytest.mark.parametrize("name", ["DB_SSL_VERIFY_CERT", "DB_SSL_VERIFY_IDENTITY", "DB_SSL_DISABLED"])
def test_invalid_security_flags_fail_without_echoing_values(monkeypatch, name):
    value = "invalid-sensitive-value"
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name) as error:
        db._flag(name, True)
    assert value not in str(error.value)


# ------------------------------------------------------------ MySQL load tests

def _admin_settings():
    name = os.environ.get("MYSQL_TEST_DATABASE")
    if not name:
        pytest.skip("Set MYSQL_TEST_DATABASE for disposable local MySQL validation")
    if not name.startswith("test_amlop_") or not name.replace("_", "").isalnum():
        pytest.fail("MYSQL_TEST_DATABASE must be named test_amlop_*")
    host = os.environ.get("MYSQL_TEST_HOST", "127.0.0.1")
    if host not in ("127.0.0.1", "localhost", "::1"):
        pytest.fail("ETL tests only connect to a disposable loopback server")
    return dict(host=host, port=int(os.environ.get("MYSQL_TEST_PORT", "3306")),
                user=os.environ["MYSQL_TEST_USER"], password=os.environ.get("MYSQL_TEST_PASSWORD", "")), name + "_etl"


@pytest.fixture
def mysql_db():
    """A fresh empty database for one test, dropped afterwards."""
    import pymysql

    settings, name = _admin_settings()
    admin = pymysql.connect(**settings, autocommit=True)
    with admin.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS `{name}`")
        cur.execute(f"CREATE DATABASE `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin")
    config = db.DbConfig(host=settings["host"], port=settings["port"], database=name,
                         user=settings["user"], password=settings["password"], ssl_ca=None,
                         verify_cert=True, verify_identity=True, ssl_disabled=True)
    try:
        yield config
    finally:
        with admin.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS `{name}`")
        admin.close()


def query(config, sql, args=None):
    with db.connect(config) as conn, conn.cursor() as cur:
        cur.execute(sql, args)
        return cur.fetchall()


def run(config, suffix, folder, **kwargs):
    with db.connect(config) as conn:
        return etl.run_etl(suffix, data_dir=folder, conn=conn, **kwargs)


@pytest.mark.parametrize("method", ["insert", "load_data"])
def test_first_batch_loads_and_counts_every_row(mysql_db, tmp_path, method):
    folder = write_batch(tmp_path, "b1")
    summary = run(mysql_db, "b1", folder, load_method=method)
    assert summary["status"] == "loaded" and summary["load_method"] == method
    assert summary["orders_inserted"] == 3 and summary["customers_inserted"] == 3
    assert summary["labels_inserted"] == 3

    sources = {row[0]: row[1:] for row in query(mysql_db,
        "SELECT source_table, input_rows, accepted_rows, rejected_rows FROM batch_sources")}
    assert sources == {"customers": (3, 3, 0), "orders": (5, 3, 2), "labels": (5, 3, 2)}
    reasons = {(t, r) for t, r in query(mysql_db, "SELECT source_table, reason FROM rejected_rows")}
    assert ("orders", "exact duplicate") in reasons
    assert ("labels", "is_fraud not 0 or 1") in reasons
    assert ("labels", "no matching order") in reasons
    # Cleaned values arrive intact: canonical categories, filled payment, nulls kept.
    rows = query(mysql_db, "SELECT collect_type, payment_method, refund_value, order_date FROM orders "
                           "WHERE country_code='MY' AND order_id='o000000002'")
    assert rows[0][0] == "pickup" and rows[0][1] == "unknown" and str(rows[0][3]) == "2023-01-11"
    customer = query(mysql_db, "SELECT mobile_verified, first_order_datetime, first_order_missing "
                               "FROM customers WHERE country_code='MY' AND customer_id='c000000002'")
    assert customer[0] == (0, None, 1)
    assert query(mysql_db, "SELECT status, attempt_count FROM ingestion_batches")[0] == ("succeeded", 1)


def test_rerunning_the_same_files_is_a_no_op(mysql_db, tmp_path):
    folder = write_batch(tmp_path, "b1")
    run(mysql_db, "b1", folder)
    again = run(mysql_db, "b1", folder)
    assert again["status"] == "already_loaded"
    assert query(mysql_db, "SELECT COUNT(*) FROM orders")[0][0] == 3
    assert query(mysql_db, "SELECT COUNT(*) FROM ingestion_batches")[0][0] == 1


def test_later_batch_quarantines_conflicts_and_refreshes_customers(mysql_db, tmp_path):
    run(mysql_db, "b1", write_batch(tmp_path / "one", "b1"))
    customers = [
        ("MY", "c000000001", "True", 9, 0, 0, 80.0, 1, "2022-01-05 10:00:00"),  # newer snapshot
        ("BD", "c000000005", "True", 1, 0, 0, 3.0, 1, "2023-02-01 00:00:00"),   # new customer
    ]
    orders = [
        ("MY", "o000000001", "Delivery", "credit card", 999.0, 2.0, 0.0, "2023/01/10"),  # conflicts
        ("BD", "o000000010", "delivery", "credit card", 15.0, 1.0, 0.0, "2023/02/03"),  # new
        ("BD", "o000000011", "delivery", "credit card", 16.0, 1.0, 0.0, "2023/02/04"),  # new, no label
        ("PH", "o000000001", "delivery", "payment on delivery", 7.25, 3.0, 0.0, "2023/01/12"),  # identical
    ]
    labels = [
        ("MY", "o000000001", "c000000001", 1),  # its order is quarantined (and label conflicts)
        ("BD", "o000000010", "c000000005", 1),  # new
        ("BD", "o000000012", "c000000005", 0),  # no order anywhere
        ("PH", "o000000001", "c000000001", 0),  # identical to stored
        ("MY", "o000000002", "c000000077", 1),  # customer unknown (and conflicts)
    ]
    summary = run(mysql_db, "b2", write_batch(tmp_path / "two", "b2", customers, orders, labels))
    assert summary["orders_inserted"] == 2
    assert summary["labels_inserted"] == 1
    assert summary["customers_updated"] == 1
    assert query(mysql_db, "SELECT order_value FROM orders WHERE country_code='MY' AND order_id='o000000001'")[0][0] == 20.0
    refreshed = query(mysql_db, "SELECT c.num_orders_last_50days, b.batch_suffix FROM customers c "
                                "JOIN ingestion_batches b USING (batch_id) "
                                "WHERE country_code='MY' AND customer_id='c000000001'")
    assert refreshed[0] == (9.0, "b1")  # values refreshed, first batch kept
    reasons = {(t, r) for t, r in query(mysql_db,
        "SELECT r.source_table, r.reason FROM rejected_rows r JOIN ingestion_batches b USING (batch_id) "
        "WHERE b.batch_suffix='b2'")}
    assert reasons == {
        ("orders", "conflicts with stored order"),
        ("labels", "conflicts with stored label"),
        ("labels", "order quarantined in this batch"),
        ("labels", "no matching order"),
        ("labels", "no matching customer"),
    }
    sources = {row[0]: row[1:] for row in query(mysql_db,
        "SELECT s.source_table, input_rows, accepted_rows, rejected_rows FROM batch_sources s "
        "JOIN ingestion_batches b USING (batch_id) WHERE b.batch_suffix='b2'")}
    assert sources == {"customers": (2, 2, 0), "orders": (4, 3, 1), "labels": (5, 2, 3)}

    with db.connect(mysql_db) as conn:
        frame = etl.read_training_frame(conn)
    assert len(frame) == 4
    assert str(frame["order_date"].dtype).startswith("datetime64")
    assert set(frame.columns) >= {"order_value", "num_items_ordered", "country_code", "collect_type",
                                  "payment_method", "order_date", "is_fraud"}


def test_failed_batch_is_marked_and_rolled_back(mysql_db, tmp_path, monkeypatch):
    folder = write_batch(tmp_path, "b1")

    def boom(*args, **kwargs):
        raise RuntimeError("simulated failure mysql://user:pw@host/db")

    monkeypatch.setattr(etl, "_stage_with_insert", boom)
    monkeypatch.setattr(etl, "_stage_with_load_data", boom)
    with pytest.raises(RuntimeError):
        run(mysql_db, "b1", folder)
    status, summary = query(mysql_db, "SELECT status, error_summary FROM ingestion_batches")[0]
    assert status == "failed" and "pw@" not in summary
    assert query(mysql_db, "SELECT COUNT(*) FROM batch_sources")[0][0] == 0

    monkeypatch.undo()
    retry = run(mysql_db, "b1", folder)
    assert retry["status"] == "loaded"
    assert query(mysql_db, "SELECT status, attempt_count FROM ingestion_batches")[0] == ("succeeded", 2)


def test_missing_column_fails_the_batch(mysql_db, tmp_path):
    folder = write_batch(tmp_path, "b1")
    labels = pd.read_csv(folder / "labels_b1.csv").drop(columns=["is_fraud"])
    labels.to_csv(folder / "labels_b1.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        run(mysql_db, "b1", folder)
    assert query(mysql_db, "SELECT status FROM ingestion_batches")[0][0] == "failed"
    assert query(mysql_db, "SELECT COUNT(*) FROM orders")[0][0] == 0


def test_force_reload_claims_running_and_counts_only_new_customers(mysql_db, tmp_path, monkeypatch):
    folder = write_batch(tmp_path, "b1")
    first = run(mysql_db, "b1", folder, load_method="insert")
    original = etl.load_cleaned

    def checked_reload(conn, batch_id, *args, **kwargs):
        with conn.cursor() as cur:
            cur.execute("SELECT status,attempt_count,completed_at FROM ingestion_batches WHERE batch_id=%s", (batch_id,))
            assert cur.fetchone() == ("running", 2, None)
        return original(conn, batch_id, *args, **kwargs)

    monkeypatch.setattr(etl, "load_cleaned", checked_reload)
    reloaded = run(mysql_db, "b1", folder, force_reload=True, load_method="insert")
    assert reloaded["batch_id"] == first["batch_id"]
    assert reloaded["customers_inserted"] == reloaded["customers_updated"] == 0
    assert reloaded["orders_inserted"] == reloaded["labels_inserted"] == 0
    assert query(mysql_db, "SELECT status,attempt_count FROM ingestion_batches") == (("succeeded", 2),)
    assert query(mysql_db, "SELECT COUNT(*) FROM customers")[0][0] == 3


def test_failed_forced_reload_keeps_existing_data_and_retries(mysql_db, tmp_path, monkeypatch):
    folder = write_batch(tmp_path, "b1")
    first = run(mysql_db, "b1", folder, load_method="insert")
    original = etl.load_cleaned

    def failing_reload(conn, batch_id, *args, **kwargs):
        with conn.cursor() as cur:
            cur.execute("SELECT status,attempt_count FROM ingestion_batches WHERE batch_id=%s", (batch_id,))
            assert cur.fetchone() == ("running", 2)
            cur.execute("DELETE FROM labels")
        raise OSError("synthetic reload failure")

    monkeypatch.setattr(etl, "load_cleaned", failing_reload)
    with pytest.raises(OSError, match="synthetic reload failure"):
        run(mysql_db, "b1", folder, force_reload=True, load_method="insert")
    assert query(mysql_db, "SELECT status,attempt_count FROM ingestion_batches") == (("failed", 2),)
    assert query(mysql_db, "SELECT COUNT(*) FROM labels")[0][0] == 3
    monkeypatch.setattr(etl, "load_cleaned", original)
    retried = run(mysql_db, "b1", folder, load_method="insert")
    assert retried["batch_id"] == first["batch_id"]
    assert retried["customers_inserted"] == 0
    assert query(mysql_db, "SELECT status,attempt_count FROM ingestion_batches") == (("succeeded", 3),)
