"""MySQL connection settings and helpers for the ETL and training pipeline.

Connection details come from environment variables (or a local ``.env`` file),
never from source code, so IT can change the RDS endpoint or credentials
without a code change:

    DB_HOST, DB_PORT (default 3306), DB_NAME (default fraud_detection),
    DB_USER, DB_PASSWORD,
    DB_SSL_CA                 path to the RDS CA bundle (global-bundle.pem)
    DB_SSL_VERIFY_CERT        default true
    DB_SSL_VERIFY_IDENTITY    default true

TLS is required whenever DB_SSL_CA is set. For a disposable local MySQL
container only, set DB_SSL_DISABLED=true and leave DB_SSL_CA empty; the
connection then refuses any host that is not loopback, so an RDS connection
can never silently fall back to plain text.
"""

import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path

import pymysql


SCHEMA_FILE = Path(__file__).resolve().parents[2] / "infra" / "schema.sql"
TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}
LOOPBACK_NAMES = {"localhost"}


def load_dotenv(path=".env", override=False):
    """Read KEY=VALUE lines from a local .env file into os.environ.

    Lines starting with # and blank lines are ignored, as is a trailing
    " # comment" after an unquoted value. Existing environment
    variables win unless override is true. Missing files are ignored.
    """
    path = Path(path)
    if not path.is_file():
        return {}
    loaded = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        else:
            # Unquoted values may carry a trailing comment: KEY=value  # note
            # A "#" with no space before it stays part of the value.
            for marker in (" #", "\t#"):
                if marker in value:
                    value = value.split(marker, 1)[0].rstrip()
        if override or key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def _flag(name, default):
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be true/false, yes/no, on/off or 1/0")


def _is_loopback(host):
    if host in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class DbConfig:
    host: str
    port: int
    database: str
    user: str
    password: str
    ssl_ca: str | None
    verify_cert: bool
    verify_identity: bool
    ssl_disabled: bool

    @classmethod
    def from_env(cls):
        missing = [name for name in ("DB_HOST", "DB_USER") if not os.environ.get(name)]
        if missing:
            raise RuntimeError(f"Set {', '.join(missing)} (see .env.example)")
        ssl_ca = os.environ.get("DB_SSL_CA") or None
        if ssl_ca and ssl_ca.startswith("PATH_TO"):
            ssl_ca = None
        return cls(
            host=os.environ["DB_HOST"],
            port=int(os.environ.get("DB_PORT") or 3306),
            database=os.environ.get("DB_NAME") or "fraud_detection",
            user=os.environ["DB_USER"],
            password=os.environ.get("DB_PASSWORD", ""),
            ssl_ca=ssl_ca,
            verify_cert=_flag("DB_SSL_VERIFY_CERT", True),
            verify_identity=_flag("DB_SSL_VERIFY_IDENTITY", True),
            ssl_disabled=_flag("DB_SSL_DISABLED", False),
        )

    def describe(self):
        """Safe one-line description for logs (no password)."""
        tls = "tls" if self.ssl_ca else "no-tls(local)"
        host = self.host if _is_loopback(self.host) else "<DB_HOST hidden>"
        return f"mysql://{host}:{self.port}/{self.database} [{tls}]"

    def connect_kwargs(self):
        kwargs = dict(
            host=self.host, port=self.port, user=self.user, password=self.password,
            database=self.database, charset="utf8mb4", autocommit=False,
            connect_timeout=15, read_timeout=600, write_timeout=600, local_infile=True,
        )
        if self.ssl_ca:
            if not Path(self.ssl_ca).is_file():
                raise RuntimeError(f"DB_SSL_CA file not found: {self.ssl_ca}")
            kwargs.update(
                ssl_ca=self.ssl_ca,
                ssl_verify_cert=self.verify_cert,
                ssl_verify_identity=self.verify_identity,
            )
        elif not (self.ssl_disabled and _is_loopback(self.host)):
            raise RuntimeError(
                "DB_SSL_CA is required for remote databases. DB_SSL_DISABLED=true is "
                "only accepted for a local loopback MySQL server."
            )
        return kwargs


def connect(config=None):
    config = config or DbConfig.from_env()
    conn = pymysql.connect(**config.connect_kwargs())
    with conn.cursor() as cur:
        # Same strict behaviour on every server, whatever its defaults.
        cur.execute(
            "SET SESSION sql_mode = 'STRICT_ALL_TABLES,NO_ZERO_IN_DATE,NO_ZERO_DATE,"
            "ERROR_FOR_DIVISION_BY_ZERO,NO_ENGINE_SUBSTITUTION'"
        )
        cur.execute("SET SESSION time_zone = '+00:00'")
    return conn


def schema_statements(path=SCHEMA_FILE):
    """Split schema.sql into statements (it has no procedures or semicolons in strings)."""
    text = "\n".join(
        line for line in Path(path).read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("--")
    )
    return [statement.strip() for statement in text.split(";") if statement.strip()]


def apply_schema(conn, path=SCHEMA_FILE):
    """Create any missing tables. Safe to repeat (CREATE TABLE IF NOT EXISTS)."""
    with conn.cursor() as cur:
        for statement in schema_statements(path):
            cur.execute(statement)
    conn.commit()


def table_counts(conn, tables=("customers", "orders", "labels", "rejected_rows", "ingestion_batches")):
    counts = {}
    with conn.cursor() as cur:
        for table in tables:
            cur.execute(f"SELECT COUNT(*) FROM `{table}`")
            counts[table] = cur.fetchone()[0]
    return counts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check the database connection and create the schema.")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--apply-schema", action="store_true")
    args = parser.parse_args()
    load_dotenv(args.env_file)
    config = DbConfig.from_env()
    print("connecting to", config.describe())
    with connect(config) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT VERSION(), DATABASE(), CURRENT_USER()")
            print("server:", cur.fetchone())
            cur.execute("SHOW SESSION STATUS LIKE 'Ssl_cipher'")
            print("tls cipher:", cur.fetchone()[1] or "(none)")
        if args.apply_schema:
            apply_schema(conn)
            print("schema applied")
        print("row counts:", table_counts(conn))
