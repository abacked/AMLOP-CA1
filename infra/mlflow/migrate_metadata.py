"""Copy a backed-up MLflow 3.18 SQLite store into an empty MySQL metadata DB.

Run only with writers paused, an off-instance artifact backup, and a rehearsed
rollback. Artifact files must be copied separately without changing their URIs.
The target schema is initialized using the pinned MLflow migrations. Existing
target data is rejected. Only seed rows created by the new schema initialization
are replaced with their original source rows inside the copy transaction.
"""
import base64
from datetime import date, datetime
from decimal import Decimal
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3

from sqlalchemy import Float, MetaData, create_engine, inspect, select, text


def _canonical(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"bytes": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, Decimal):
        return {"number": str(value.normalize())}
    if isinstance(value, float):
        return {"number": str(Decimal(str(value)).normalize())}
    return value


def _signature(connection, table):
    rows = [json.dumps({key: _canonical(value) for key, value in row.items()},
                       sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            for row in connection.execute(select(table)).mappings()]
    digest = hashlib.sha256("\n".join(sorted(rows)).encode("utf-8")).hexdigest()
    return {"rows": len(rows), "sha256": digest}


def copy_metadata(snapshot, target_engine):
    """Preserve every table row, identifier and relationship; verify row hashes.

    Only the dedicated ``mlflow`` database or an isolated ``test_amlop_*`` DB is
    accepted. The source is opened read-only. Schema DDL is performed only on an
    empty target; data copying and replacement of fresh migration seeds occur in
    one transaction. No pre-existing user history is deleted or updated.
    """
    if version("mlflow") != "3.18.0":
        raise ValueError("Rehearse migrations again before changing MLflow version")
    database = target_engine.url.database or ""
    if target_engine.dialect.name != "mysql" or not (
        database == "mlflow" or database.startswith("test_amlop_")
    ):
        raise ValueError("Use the dedicated mlflow database or an isolated test DB")
    snapshot = Path(snapshot).resolve(strict=True)
    source_engine = create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True),
    )
    try:
        with target_engine.connect() as connection:
            for name in inspect(connection).get_table_names():
                if name == "alembic_version":
                    continue
                quoted = connection.dialect.identifier_preparer.quote(name)
                if connection.execute(text(f"SELECT COUNT(*) FROM {quoted}")).scalar():
                    raise ValueError("Target contains data; refusing to overwrite history")
        # The pinned MLflow helper is the same initialization used by its DB CLI.
        from mlflow.store.db.utils import _initialize_tables, _is_empty_database, _upgrade_db
        if _is_empty_database(target_engine):
            _initialize_tables(target_engine)
        else:
            _upgrade_db(target_engine)
        source_meta, target_meta = MetaData(), MetaData()
        source_meta.reflect(source_engine)
        target_meta.reflect(target_engine)
        # MySQL reflection defaults DOUBLE to Decimal with a limited return
        # scale. Preserve the actual stored binary floats for parity checking.
        for metadata in (source_meta, target_meta):
            for table in metadata.tables.values():
                for column in table.columns:
                    if isinstance(column.type, Float):
                        column.type.asdecimal = False
        if set(source_meta.tables) != set(target_meta.tables):
            raise ValueError("Source/target table sets differ; migration review required")
        evidence = {}
        with source_engine.connect() as source, target_engine.begin() as target:
            source_revision = source.execute(text("SELECT version_num FROM alembic_version")).scalar()
            target_revision = target.execute(text("SELECT version_num FROM alembic_version")).scalar()
            if source_revision != target_revision:
                raise ValueError("Source/target schema revisions differ")
            for name in source_meta.tables:
                if set(source_meta.tables[name].columns.keys()) != set(target_meta.tables[name].columns.keys()):
                    raise ValueError("Source/target columns differ; migration review required")
            # Disable FK enforcement only on this dedicated target connection.
            # Every relationship is checked explicitly before committing.
            previous_mode = target.execute(text("SELECT @@SESSION.sql_mode")).scalar()
            modes = set(previous_mode.split(",")) | {"NO_AUTO_VALUE_ON_ZERO"}
            target.execute(text("SET SESSION sql_mode=:mode"), {"mode": ",".join(sorted(modes))})
            target.execute(text("SET FOREIGN_KEY_CHECKS=0"))
            try:
                # The target was proven empty before initialization. MLflow's
                # migrations may seed a default workspace with a new timestamp;
                # replace those fresh seeds so the historical values survive.
                for name, destination in target_meta.tables.items():
                    if name != "alembic_version":
                        target.execute(destination.delete())
                for name, source_table in source_meta.tables.items():
                    if name == "alembic_version":
                        continue
                    destination = target_meta.tables[name]
                    rows = source.execute(select(source_table)).mappings().all()
                    for start in range(0, len(rows), 500):
                        target.execute(destination.insert(), [dict(row) for row in rows[start:start + 500]])
                    before = _signature(source, source_table)
                    after = _signature(target, destination)
                    if before != after:
                        raise ValueError(f"Row parity failed for {name}; transaction rolled back")
                    evidence[name] = before
                quote = target.dialect.identifier_preparer.quote
                for table_name in target_meta.tables:
                    for fk in inspect(target).get_foreign_keys(table_name):
                        child, parent = fk["constrained_columns"], fk["referred_columns"]
                        match = " AND ".join(f"c.{quote(a)}=p.{quote(b)}" for a, b in zip(child, parent))
                        nonnull = " AND ".join(f"c.{quote(a)} IS NOT NULL" for a in child)
                        query = (f"SELECT COUNT(*) FROM {quote(table_name)} c WHERE {nonnull} "
                                 f"AND NOT EXISTS (SELECT 1 FROM {quote(fk['referred_table'])} p WHERE {match})")
                        if target.execute(text(query)).scalar():
                            raise ValueError("Foreign-key parity failed; transaction rolled back")
            finally:
                target.execute(text("SET FOREIGN_KEY_CHECKS=1"))
                target.execute(text("SET SESSION sql_mode=:mode"), {"mode": previous_mode})
        return {"schema_revision": source_revision, "tables": evidence,
                "row_hashes_match": True, "foreign_keys_valid": True}
    finally:
        source_engine.dispose()
