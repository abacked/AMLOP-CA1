"""Offline storage-configuration checks. Never connects to AWS or prints URIs."""
import argparse
import os
from pathlib import Path
import ssl
from urllib.parse import parse_qs, urlsplit


def validate(backend, artifacts, require_durable=False, check_ca=True):
    """Require verified RDS TLS and an S3 prefix for a durable configuration."""
    try:
        target = urlsplit(backend)
        destination = urlsplit(artifacts)
    except ValueError:
        raise ValueError("Malformed storage configuration (values hidden)") from None
    remote = target.scheme == "mysql+pymysql"
    if not remote:
        if require_durable or destination.scheme == "s3":
            raise ValueError("Durable mode requires an RDS mysql+pymysql backend and S3 artifacts")
        if target.scheme != "sqlite":
            raise ValueError("Only SQLite local mode or verified MySQL durable mode is supported")
        return "local"
    if not target.hostname or not target.username or not target.password or target.path != "/mlflow":
        raise ValueError("Set the MLflow database host/user/password and dedicated /mlflow database")
    if target.hostname.startswith("YOUR_") or target.username == "MLFLOW_USER" or target.password == "URL_ENCODED_PASSWORD":
        raise ValueError("Replace private backend placeholders before deployment")
    if destination.scheme != "s3" or not destination.hostname or not destination.path.strip("/"):
        raise ValueError("Durable mode requires an s3://bucket/prefix artifact destination")
    if destination.username or destination.password or destination.query or destination.fragment:
        raise ValueError("S3 artifacts must use instance-role credentials, never credentials in the URI")
    query = parse_qs(target.query)
    if any(name.startswith("ssl_verify_") for name in query):
        raise ValueError("Use SQLAlchemy ssl_ca and ssl_check_hostname=true URI options, not ssl_verify_* options")
    if query.get("ssl_check_hostname") != ["true"] or len(query.get("ssl_ca", [])) != 1:
        raise ValueError("The backend URI must set ssl_ca and ssl_check_hostname=true")
    if set(query) - {"ssl_ca", "ssl_check_hostname", "charset"}:
        raise ValueError("Unsupported backend URI options; use the documented verified-TLS settings")
    if check_ca and not Path(query["ssl_ca"][0]).is_file():
        raise ValueError("Backend CA bundle is unavailable in the container")
    # Validate the actual pinned SQLAlchemy/PyMySQL interpretation without opening
    # a connection. Some driver-level URI flags override the dialect's CA dict.
    from sqlalchemy import create_engine
    import pymysql

    try:
        engine = create_engine(backend)
        try:
            args, kwargs = engine.dialect.create_connect_args(engine.url)
            ssl_options = kwargs.get("ssl", {})
            if ssl_options.get("ca") != query["ssl_ca"][0] or ssl_options.get("check_hostname") is not True:
                raise ValueError("Dialect did not preserve verified-TLS configuration")
            if check_ca:
                connection = pymysql.Connection(*args, defer_connect=True, **kwargs)
                context = connection.ctx
                if context.verify_mode != ssl.CERT_REQUIRED or not context.check_hostname:
                    raise ValueError("Backend TLS must verify the certificate and hostname")
        finally:
            engine.dispose()
    except Exception:
        raise ValueError("Backend TLS configuration failed verification (details hidden)") from None
    return "durable-configured"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", action="store_true", help="read the deploy script's MLFLOW_* variables")
    args = parser.parse_args()
    prefix = "MLFLOW_" if args.deployment else ""
    backend = os.environ.get(prefix + "BACKEND_STORE_URI", "sqlite:////mlflow/mlflow.db")
    artifacts = os.environ.get(prefix + "ARTIFACTS_DESTINATION", "/mlflow/artifacts")
    required = os.environ.get(prefix + "REQUIRE_DURABLE_STORAGE", "false").strip().lower()
    if required not in ("true", "false"):
        raise SystemExit("REQUIRE_DURABLE_STORAGE must be true or false")
    try:
        mode = validate(backend, artifacts, required == "true", check_ca=not args.deployment)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(f"Storage preflight passed: {mode}. AWS access/migration/persistence are not verified.")


if __name__ == "__main__":
    main()
