"""Extract, clean and load one batch of SP-buy files into the MySQL database.

A batch is three files with the same suffix: customers_<suffix>.csv,
orders_<suffix>.csv and labels_<suffix>.csv. They can come from a local
folder or from URLs (the tutor hands out public URLs at the demo):

    # base files already in data/
    PYTHONPATH=src python -m amlop_ca1.etl --batch base --data-dir data

    # new files from a URL prefix, e.g. https://example.com/files/
    PYTHONPATH=src python -m amlop_ca1.etl --batch new1 --url-prefix https://example.com/files/

The load follows the batch protocol in docs/database.md:

1. Hash the raw bytes of the three files; the manifest hash identifies the batch.
   A batch that already succeeded is skipped, so re-running is safe.
2. Clean each file with cleaning.py (same code as the EDA notebook). Rows the
   cleaner drops are written to rejected_rows with their source row and reason.
3. Stage the cleaned rows in temporary tables and compare them with what is
   already stored. New rows are inserted. Identical rows are no-ops. Orders or
   labels that disagree with a stored row are quarantined (rejected), never
   overwritten. Customer rows are activity snapshots ("last 50 days"), so a
   newer snapshot replaces the stored one; the original batch_id is kept.
4. Labels are loaded only when their order and customer exist (in this batch
   or an earlier one). Orders without labels are still stored.
5. Everything for one batch happens in one transaction. On failure the data is
   rolled back and the batch is marked failed with a short error message.
"""

import argparse
import csv
import hashlib
import logging
import re
import os
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from amlop_ca1 import cleaning, db


logger = logging.getLogger("amlop_ca1.etl")

TABLES = ("customers", "orders", "labels")
MAX_ID_LENGTH = 128
MAX_TEXT_LENGTH = 128
SUFFIX_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
INSERT_CHUNK = 5000

CUSTOMER_DB_COLUMNS = [
    "country_code", "customer_id", "mobile_verified", "num_orders_last_50days",
    "num_cancelled_orders_last_50days", "num_refund_orders_last_50days",
    "total_payment_last_50days", "num_associated_customers", "first_order_datetime",
    "first_order_missing", "first_order_invalid",
]
ORDER_DB_COLUMNS = [
    "country_code", "order_id", "collect_type", "payment_method", "order_value",
    "num_items_ordered", "refund_value", "order_date", "order_date_invalid",
]
LABEL_DB_COLUMNS = ["country_code", "order_id", "customer_id", "is_fraud"]
DB_COLUMNS = {"customers": CUSTOMER_DB_COLUMNS, "orders": ORDER_DB_COLUMNS, "labels": LABEL_DB_COLUMNS}
KEYS = {
    "customers": ["country_code", "customer_id"],
    "orders": ["country_code", "order_id"],
    "labels": ["country_code", "order_id"],
}


# ---------------------------------------------------------------- extract

def check_suffix(batch):
    if not SUFFIX_PATTERN.match(batch or ""):
        raise ValueError(f"batch suffix {batch!r} must be letters, digits, '-', '_' or '.'")
    return batch


def sanitize_uri(uri):
    """Drop credentials, query strings and fragments before storing a location."""
    parts = urllib.parse.urlsplit(str(uri))
    if parts.scheme in ("http", "https"):
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))
    return str(Path(uri).name) if parts.scheme == "" else urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc.split("@")[-1], parts.path, "", ""))


def download(url, dest, retries=3, timeout=60):
    """Stream a URL to dest, retrying transient failures with backoff."""
    dest = Path(dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "amlop-ca1-etl"})
            with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp, "wb") as out:
                shutil.copyfileobj(response, out, length=1 << 20)
            tmp.replace(dest)
            return dest
        except Exception as error:  # noqa: BLE001 - retried, then re-raised
            logger.warning("download failed (%s/%s) for %s: %s",
                           attempt, retries, sanitize_uri(url), type(error).__name__)
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)
    return dest


def resolve_sources(batch, data_dir="data", url_prefix=None, urls=None, download_dir=None):
    """Return {table: (local_path, sanitized_source)} for the three batch files.

    urls: optional {table: url}. url_prefix: base URL the three file names are
    appended to. Otherwise files are read from data_dir.
    """
    check_suffix(batch)
    names = {table: f"{table}_{batch}.csv" for table in TABLES}
    sources = {}
    if urls or url_prefix:
        download_dir = Path(download_dir or Path(data_dir) / "incoming")
        download_dir.mkdir(parents=True, exist_ok=True)
        for table in TABLES:
            url = (urls or {}).get(table)
            if url is None:
                if not url_prefix:
                    raise ValueError(f"no URL for {table}")
                prefix = url_prefix if url_prefix.endswith("/") else url_prefix + "/"
                url = urllib.parse.urljoin(prefix, names[table])
            path = download(url, download_dir / names[table])
            sources[table] = (path, sanitize_uri(url))
            logger.info("downloaded %s (%d bytes)", sanitize_uri(url), path.stat().st_size)
    else:
        for table in TABLES:
            path = Path(data_dir) / names[table]
            if not path.is_file():
                raise FileNotFoundError(path)
            with open(path, "rb") as handle:
                head = handle.read(64)
            if head.startswith(b"version https://git-lfs"):
                raise RuntimeError(f"{path} is a Git LFS pointer; run 'git lfs pull' first")
            sources[table] = (path, sanitize_uri(path))
    return sources


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_sha256(file_hashes):
    text = "".join(f"{table}:{file_hashes[table]}\n" for table in TABLES)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- transform

def _too_long_or_not_ascii(values, limit):
    text = values.astype("string")
    bad = text.str.len().gt(limit).fillna(False)
    bad |= ~text.fillna("").map(str.isascii).astype(bool)
    return bad.to_numpy()


def validate_for_db(table, frame, rejects):
    """Reject values the database would refuse instead of truncating them."""
    bad = np.zeros(len(frame), dtype=bool)
    for column in ("order_id", "customer_id"):
        if column in frame:
            bad |= _too_long_or_not_ascii(frame[column], MAX_ID_LENGTH)
    for column in ("collect_type", "payment_method"):
        if column in frame:
            bad |= frame[column].astype("string").str.len().gt(MAX_TEXT_LENGTH).fillna(False).to_numpy()
    if bad.any():
        cleaning.reject(rejects, table, frame[bad], "value too long or not ASCII for database")
    return frame[~bad]


def clean_batch(raw):
    """Clean the three raw tables. Returns ({table: cleaned}, RejectLog)."""
    rejects = cleaning.RejectLog()
    cleaned = {
        "customers": cleaning.clean_customers(raw["customers"], rejects),
        "orders": cleaning.clean_orders(raw["orders"], rejects),
        "labels": cleaning.clean_labels(raw["labels"], rejects),
    }
    for table in TABLES:
        cleaned[table] = validate_for_db(table, cleaned[table], rejects)
    return cleaned, rejects


def _python_values(series, kind=None):
    """Column values as Python objects with None for every kind of missing."""
    if kind == "date":
        values = pd.to_datetime(series, errors="coerce")
        return [None if pd.isna(v) else v.date() for v in values]
    if kind == "datetime":
        values = pd.to_datetime(series, errors="coerce")
        return [None if pd.isna(v) else v.to_pydatetime() for v in values]
    out = series.astype(object).tolist()
    result = []
    for value in out:
        if value is None or value is pd.NA or value is pd.NaT:
            result.append(None)
        elif isinstance(value, float) and not np.isfinite(value):
            result.append(None)
        elif isinstance(value, np.generic):
            result.append(value.item())
        else:
            result.append(value)
    return result


COLUMN_KINDS = {"order_date": "date", "first_order_datetime": "datetime"}
# Backslash first, so the escapes added afterwards are not escaped again.
LOAD_DATA_ESCAPES = (("\\", "\\\\"), ("\t", "\\t"), ("\n", "\\n"), ("\r", "\\r"), ("\0", "\\0"))


def rows_for(frame, columns, batch_id):
    """Tuples for executemany: the columns, then batch_id, then source_row."""
    data = [_python_values(frame[column], COLUMN_KINDS.get(column)) for column in columns]
    data.append([batch_id] * len(frame))
    data.append([int(i) for i in frame.index])
    return list(zip(*data))


# ---------------------------------------------------------------- load

def claim_batch(conn, manifest, suffix, force_reload=False):
    """Atomically claim a batch, including succeeded batches on explicit reload.

    Running batches are never reclaimed. Returns (batch_id, previous_status).
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT batch_id, status FROM ingestion_batches WHERE manifest_sha256 = %s FOR UPDATE",
            (manifest,),
        )
        row = cur.fetchone()
        if row and row[1] == "succeeded" and not force_reload:
            conn.commit()
            return row[0], "succeeded"
        if row and row[1] == "running":
            conn.rollback()
            raise RuntimeError(
                f"batch {row[0]} is already running. If that run crashed, mark it failed: "
                f"UPDATE ingestion_batches SET status='failed', completed_at=NOW(6) WHERE batch_id='{row[0]}'"
            )
        if row:
            batch_id, previous = row
            cur.execute(
                "UPDATE ingestion_batches SET status='running', attempt_count=attempt_count+1, "
                "started_at=UTC_TIMESTAMP(6), completed_at=NULL, error_summary=NULL, batch_suffix=%s "
                "WHERE batch_id=%s",
                (suffix, batch_id),
            )
        else:
            batch_id, previous = str(uuid.uuid4()), None
            cur.execute(
                "INSERT INTO ingestion_batches (batch_id, manifest_sha256, batch_suffix, status, "
                "attempt_count, started_at) VALUES (%s, %s, %s, 'running', 1, UTC_TIMESTAMP(6))",
                (batch_id, manifest, suffix),
            )
    conn.commit()
    return batch_id, previous


def mark_failed(conn, batch_id, error):
    summary = f"{type(error).__name__}: {error}"
    summary = re.sub(r"\S+://\S+", "<uri>", summary)[:500]
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE ingestion_batches SET status='failed', completed_at=UTC_TIMESTAMP(6), "
            "error_summary=%s WHERE batch_id=%s",
            (summary, batch_id),
        )
    conn.commit()


def _create_stage_tables(cur):
    for table in TABLES:
        cur.execute(f"DROP TEMPORARY TABLE IF EXISTS stage_{table}")
        cur.execute(f"CREATE TEMPORARY TABLE stage_{table} LIKE `{table}`")
        cur.execute(f"ALTER TABLE stage_{table} ADD COLUMN source_row BIGINT UNSIGNED NOT NULL, "
                    f"ADD INDEX ix_stage_source_row (source_row)")


def _execute(cur, sql, args=None):
    started = time.perf_counter()
    cur.execute(sql, args)
    logger.debug("%.1fs %s", time.perf_counter() - started, " ".join(sql.split())[:90])


def _insert_many(cur, sql, rows, chunk=INSERT_CHUNK):
    started = time.perf_counter()
    for start in range(0, len(rows), chunk):
        cur.executemany(sql, rows[start:start + chunk])
    logger.debug("%.1fs x%d %s", time.perf_counter() - started, len(rows), " ".join(sql.split())[:90])


def stage_file_frame(frame, columns, batch_id):
    """The staged columns formatted for LOAD DATA (tab separated, \\N for NULL)."""
    out = pd.DataFrame(index=frame.index)
    for column in columns:
        values = frame[column]
        kind = COLUMN_KINDS.get(column)
        if kind == "date":
            values = pd.to_datetime(values, errors="coerce").dt.strftime("%Y-%m-%d")
        elif kind == "datetime":
            values = pd.to_datetime(values, errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S.%f")
        elif column == "mobile_verified":
            values = values.astype("boolean").astype("Int8")
        elif pd.api.types.is_float_dtype(values):
            values = values.astype("float64").where(np.isfinite(values.astype("float64")))
        elif pd.api.types.is_string_dtype(values) or values.dtype == object:
            values = values.astype("string")
            for char, escaped in LOAD_DATA_ESCAPES:
                values = values.str.replace(char, escaped, regex=False)
        out[column] = values
    out["batch_id"] = batch_id
    out["source_row"] = frame.index.to_numpy()
    return out


def _stage_with_load_data(cur, table, frame, batch_id):
    columns = DB_COLUMNS[table]
    out = stage_file_frame(frame, columns, batch_id)
    with tempfile.NamedTemporaryFile("w", suffix=f"_{table}.tsv", delete=False,
                                     encoding="utf-8", newline="") as handle:
        path = handle.name
    try:
        # float_format=None writes repr(), which reads back as the same double.
        out.to_csv(path, sep="\t", header=False, index=False, na_rep="\\N",
                   quoting=csv.QUOTE_NONE, lineterminator="\n")
        names = ", ".join(columns + ["batch_id", "source_row"])
        _execute(cur,
            f"LOAD DATA LOCAL INFILE %s INTO TABLE stage_{table} CHARACTER SET utf8mb4 "
            f"FIELDS TERMINATED BY '\\t' ESCAPED BY '\\\\' LINES TERMINATED BY '\\n' ({names})",
            (path,))
        cur.execute("SHOW WARNINGS LIMIT 3")
        warnings = cur.fetchall()
        if warnings:
            raise RuntimeError(f"LOAD DATA into stage_{table} raised warnings, e.g. {warnings}")
    finally:
        os.unlink(path)


def _stage_with_insert(cur, table, frame, batch_id):
    columns = DB_COLUMNS[table]
    names = ", ".join(columns + ["batch_id", "source_row"])
    marks = ", ".join(["%s"] * (len(columns) + 2))
    _insert_many(cur, f"INSERT INTO stage_{table} ({names}) VALUES ({marks})",
                 rows_for(frame, columns, batch_id))


def local_infile_enabled(cur):
    cur.execute("SELECT @@GLOBAL.local_infile")
    return bool(cur.fetchone()[0])


def _stage(cur, table, frame, batch_id, method):
    if method == "load_data":
        _stage_with_load_data(cur, table, frame, batch_id)
    else:
        _stage_with_insert(cur, table, frame, batch_id)


def _join(table, alias_a="s", alias_b="t"):
    return " AND ".join(f"{alias_a}.{key} = {alias_b}.{key}" for key in KEYS[table])


def _differs(table, alias_a="s", alias_b="t"):
    values = [c for c in DB_COLUMNS[table] if c not in KEYS[table]]
    return "NOT (" + " AND ".join(f"{alias_a}.{c} <=> {alias_b}.{c}" for c in values) + ")"


def _fetch_rejects(cur, sql, table, reason):
    _execute(cur, sql)
    return [(table, int(row[0]), reason, row[1], row[2], row[3]) for row in cur.fetchall()]


def load_cleaned(conn, batch_id, cleaned, cleaner_rejects, input_rows, sources, file_hashes,
                 load_method="auto"):
    """Load cleaned tables for one claimed batch inside one transaction."""
    stats = {}
    with conn.cursor() as cur:
        _create_stage_tables(cur)  # temporary-table DDL before any data writes
        _execute(cur, "DELETE FROM rejected_rows WHERE batch_id=%s", (batch_id,))
        _execute(cur, "DELETE FROM batch_sources WHERE batch_id=%s", (batch_id,))
        _insert_many(cur,
            "INSERT INTO batch_sources (batch_id, source_table, source_uri, content_sha256) "
            "VALUES (%s, %s, %s, %s)",
            [(batch_id, t, sources[t][1], file_hashes[t]) for t in TABLES])

        method = load_method
        if method == "auto":
            method = "load_data" if local_infile_enabled(cur) else "insert"
        stats["load_method"] = method
        for table in TABLES:
            _stage(cur, table, cleaned[table], batch_id, method)

        quarantined = []
        # Orders that disagree with a stored order are quarantined.
        quarantined += _fetch_rejects(cur,
            f"SELECT s.source_row, s.country_code, s.order_id, NULL FROM stage_orders s "
            f"JOIN orders t ON {_join('orders')} WHERE {_differs('orders')}",
            "orders", "conflicts with stored order")
        _execute(cur, 
            f"INSERT INTO orders ({', '.join(ORDER_DB_COLUMNS)}, batch_id) "
            f"SELECT {', '.join('s.' + c for c in ORDER_DB_COLUMNS)}, s.batch_id FROM stage_orders s "
            f"LEFT JOIN orders t ON {_join('orders')} WHERE t.order_id IS NULL")
        stats["orders_inserted"] = cur.rowcount

        # Customers: a newer activity snapshot replaces the stored values.
        _execute(cur, 
            f"SELECT COUNT(*) FROM stage_customers s JOIN customers t ON {_join('customers')} "
            f"WHERE {_differs('customers')}")
        stats["customers_updated"] = cur.fetchone()[0]
        _execute(cur, f"SELECT COUNT(*) FROM stage_customers s LEFT JOIN customers t ON "
                    f"{_join('customers')} WHERE t.customer_id IS NULL")
        stats["customers_inserted"] = cur.fetchone()[0]
        update_cols = [c for c in CUSTOMER_DB_COLUMNS if c not in KEYS["customers"]]
        _execute(cur, 
            f"INSERT INTO customers ({', '.join(CUSTOMER_DB_COLUMNS)}, batch_id) "
            f"SELECT {', '.join('s.' + c for c in CUSTOMER_DB_COLUMNS)}, s.batch_id FROM stage_customers s "
            f"ON DUPLICATE KEY UPDATE " + ", ".join(f"{c} = s.{c}" for c in update_cols))

        # Labels: reject conflicts, labels of quarantined orders and missing parents.
        label_checks = [
            (f"JOIN labels t ON {_join('labels')} WHERE {_differs('labels')}",
             "conflicts with stored label"),
            ("WHERE EXISTS (SELECT 1 FROM stage_orders q JOIN orders t ON "
             f"{_join('orders', 'q', 't')} WHERE q.country_code = s.country_code AND q.order_id = s.order_id "
             f"AND {_differs('orders', 'q', 't')})", "order quarantined in this batch"),
            ("WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.country_code = s.country_code "
             "AND o.order_id = s.order_id)", "no matching order"),
            ("WHERE NOT EXISTS (SELECT 1 FROM customers c WHERE c.country_code = s.country_code "
             "AND c.customer_id = s.customer_id)", "no matching customer"),
        ]
        label_rejects = []
        for condition, reason in label_checks:
            label_rejects += _fetch_rejects(cur,
                f"SELECT s.source_row, s.country_code, s.order_id, s.customer_id FROM stage_labels s {condition}",
                "labels", reason)
        bad_rows = sorted({row[1] for row in label_rejects})
        if bad_rows:
            _insert_many(cur, "DELETE FROM stage_labels WHERE source_row = %s", [(r,) for r in bad_rows])
        _execute(cur, 
            f"INSERT INTO labels ({', '.join(LABEL_DB_COLUMNS)}, batch_id) "
            f"SELECT {', '.join('s.' + c for c in LABEL_DB_COLUMNS)}, s.batch_id FROM stage_labels s "
            f"LEFT JOIN labels t ON {_join('labels')} WHERE t.order_id IS NULL")
        stats["labels_inserted"] = cur.rowcount
        quarantined += label_rejects

        # Reject records: cleaner rejects plus quarantines, every reason kept.
        frame = cleaner_rejects.to_frame()
        reject_rows = [
            (batch_id, r.table, int(r.source_row), str(r.reason)[:512],
             None if pd.isna(r.country_code) else str(r.country_code)[:128],
             None if pd.isna(r.order_id) else str(r.order_id)[:128],
             None if pd.isna(r.customer_id) else str(r.customer_id)[:128])
            for r in frame.itertuples(index=False)
        ]
        reject_rows += [(batch_id, t, row, reason, cc, oid, cid)
                        for t, row, reason, cc, oid, cid in quarantined]
        _insert_many(cur,
            "INSERT INTO rejected_rows (batch_id, source_table, source_row, reason, country_code, "
            "order_id, customer_id) VALUES (%s, %s, %s, %s, %s, %s, %s)", reject_rows)

        for table in TABLES:
            rejected = len({row[2] for row in reject_rows if row[1] == table})
            accepted = input_rows[table] - rejected
            if accepted < 0:
                raise RuntimeError(f"{table}: more rejected rows than input rows")
            stats[f"{table}_input"] = input_rows[table]
            stats[f"{table}_rejected"] = rejected
            _execute(cur, 
                "UPDATE batch_sources SET input_rows=%s, accepted_rows=%s, rejected_rows=%s "
                "WHERE batch_id=%s AND source_table=%s",
                (input_rows[table], accepted, rejected, batch_id, table))
        _execute(cur, 
            "UPDATE ingestion_batches SET status='succeeded', completed_at=UTC_TIMESTAMP(6) "
            "WHERE batch_id=%s", (batch_id,))
        for table in TABLES:
            _execute(cur, f"DROP TEMPORARY TABLE IF EXISTS stage_{table}")
    conn.commit()
    return stats


def run_etl(batch, data_dir="data", url_prefix=None, urls=None, conn=None, force_reload=False,
            load_method=None):
    """Fetch, clean and load one batch. Returns a summary dict."""
    started = time.perf_counter()
    load_method = load_method or os.environ.get("ETL_LOAD_METHOD", "auto")
    if load_method not in ("auto", "load_data", "insert"):
        raise ValueError("ETL_LOAD_METHOD must be auto, load_data or insert")
    sources = resolve_sources(batch, data_dir=data_dir, url_prefix=url_prefix, urls=urls)
    file_hashes = {table: sha256_file(sources[table][0]) for table in TABLES}
    manifest = manifest_sha256(file_hashes)
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        db.apply_schema(conn)
        batch_id, previous = claim_batch(conn, manifest, batch, force_reload=force_reload)
        summary = {"batch": batch, "batch_id": batch_id, "manifest_sha256": manifest}
        if previous == "succeeded" and not force_reload:
            logger.info("batch %s (%s) already loaded; skipping load", batch, batch_id)
            summary.update(status="already_loaded", seconds=round(time.perf_counter() - started, 1))
            return summary
        try:
            raw = {table: cleaning.load_csv(sources[table][0]) for table in TABLES}
            input_rows = {table: len(raw[table]) for table in TABLES}
            cleaned, rejects = clean_batch(raw)
            stats = load_cleaned(conn, batch_id, cleaned, rejects, input_rows, sources, file_hashes,
                                 load_method=load_method)
        except Exception as error:
            conn.rollback()
            mark_failed(conn, batch_id, error)
            raise
        summary.update(status="loaded", **stats, seconds=round(time.perf_counter() - started, 1))
        logger.info("batch %s loaded: %s", batch, summary)
        return summary
    finally:
        if own_conn:
            conn.close()


# ---------------------------------------------------------------- read back

TRAINING_QUERY = """
SELECT l.country_code, l.order_id, l.customer_id, l.is_fraud,
       o.collect_type, o.payment_method, o.order_value, o.num_items_ordered,
       o.refund_value, o.order_date, o.order_date_invalid
FROM labels l
JOIN orders o ON o.country_code = l.country_code AND o.order_id = l.order_id
"""


def read_training_frame(conn):
    """All labelled orders currently in the database (old and new batches).

    Columns and types match cleaning.clean_and_merge for the fields the
    training modules use.
    """
    with conn.cursor() as cur:
        cur.execute(TRAINING_QUERY)
        columns = [d[0] for d in cur.description]
        rows = cur.fetchall()
    conn.commit()
    frame = pd.DataFrame.from_records(rows, columns=columns)
    for column in ("country_code", "order_id", "customer_id", "collect_type", "payment_method"):
        frame[column] = frame[column].astype("string")
    for column in ("order_value", "num_items_ordered", "refund_value"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    frame["is_fraud"] = frame["is_fraud"].astype("int8")
    frame["order_date_invalid"] = frame["order_date_invalid"].astype("int8")
    frame["order_date"] = pd.to_datetime(frame["order_date"], errors="coerce")
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", required=True, help="file suffix, e.g. base or new1")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--url-prefix", help="base URL that holds the three CSV files")
    parser.add_argument("--customers-url")
    parser.add_argument("--orders-url")
    parser.add_argument("--labels-url")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--force-reload", action="store_true",
                        help="re-run the load even if this exact batch already succeeded")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=cleaning.LOG_FORMAT)
    db.load_dotenv(args.env_file)
    urls = {t: getattr(args, f"{t}_url") for t in TABLES if getattr(args, f"{t}_url")}
    summary = run_etl(args.batch, data_dir=args.data_dir, url_prefix=args.url_prefix,
                      urls=urls or None, force_reload=args.force_reload)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
