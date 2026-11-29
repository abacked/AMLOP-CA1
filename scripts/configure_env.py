"""Create or update the local .env for RDS and MLflow (macOS, Linux and Windows).

    python scripts/configure_env.py

What it does:

1. Copies .env.example to .env if .env does not exist yet.
2. Downloads the AWS RDS global CA bundle (global-bundle.pem) into certs/ and
   sets DB_SSL_CA to its absolute path. certs/ and *.pem are git-ignored.
3. Asks for the RDS endpoint, database user and password with hidden input and
   writes them into .env. Nothing typed is printed or logged.
4. Optionally sets MLFLOW_TRACKING_URI (the Elastic Beanstalk URL).
5. Restricts .env to the current user (chmod 600 where supported).

Run ``PYTHONPATH=src python -m amlop_ca1.db --apply-schema`` afterwards to test
the TLS connection and create the tables.
"""

import getpass
import os
import stat
import sys
import urllib.request
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
ENV_FILE = REPO / ".env"
EXAMPLE = REPO / ".env.example"
CERT_URL = "https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem"
CERT_PATH = REPO / "certs" / "global-bundle.pem"


def read_env(path):
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def set_values(lines, values):
    """Replace KEY=... lines in place; append keys that are missing."""
    remaining = dict(values)
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in remaining:
            out.append(f"{key}={remaining.pop(key)}")
        else:
            out.append(line)
    out += [f"{key}={value}" for key, value in remaining.items()]
    return out


def download_cert():
    CERT_PATH.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(CERT_URL, timeout=30) as response:
        data = response.read()
    if b"-----BEGIN CERTIFICATE-----" not in data:
        raise RuntimeError("downloaded file is not a PEM certificate bundle")
    CERT_PATH.write_bytes(data)
    print(f"saved RDS CA bundle: {CERT_PATH} ({data.count(b'BEGIN CERTIFICATE')} certificates)")


def ask(prompt, secret=True, current=None):
    hint = " (press Enter to keep the current value)" if current else ""
    value = (getpass.getpass if secret else input)(f"{prompt}{hint}: ").strip()
    return value or current


def main():
    lines = read_env(ENV_FILE)
    if not lines:
        lines = read_env(EXAMPLE)
        print("created .env from .env.example")
    current = {}
    for line in lines:
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            current[key.strip()] = value.strip()

    if "--skip-cert" not in sys.argv:
        download_cert()

    def keep(key, placeholder_prefixes=("YOUR_", "PATH_TO", "https://YOUR")):
        value = current.get(key, "")
        return None if not value or value.startswith(placeholder_prefixes) else value

    values = {
        "DB_HOST": ask("RDS endpoint (hidden)", current=keep("DB_HOST")),
        "DB_PORT": keep("DB_PORT") or "3306",
        "DB_NAME": keep("DB_NAME") or "fraud_detection",
        "DB_USER": ask("Database user (hidden)", current=keep("DB_USER")),
        "DB_PASSWORD": ask("Database password (hidden)", current=keep("DB_PASSWORD")),
        "DB_SSL_CA": str(CERT_PATH),
        "DB_SSL_VERIFY_CERT": "true",
        "DB_SSL_VERIFY_IDENTITY": "true",
    }
    tracking = ask("MLflow tracking URL, e.g. http://<env>.elasticbeanstalk.com (Enter to skip)",
                   secret=False, current=keep("MLFLOW_TRACKING_URI"))
    if tracking:
        values["MLFLOW_TRACKING_URI"] = tracking
    missing = [key for key in ("DB_HOST", "DB_USER", "DB_PASSWORD") if not values[key]]
    if missing:
        sys.exit(f"not saved: {', '.join(missing)} left empty")
    # The cleartext URL style is not used by our code; blank it so a stale placeholder never leaks.
    values["DATABASE_URL"] = ""

    ENV_FILE.write_text("\n".join(set_values(lines, values)) + "\n", encoding="utf-8")
    try:
        os.chmod(ENV_FILE, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    print(f"updated {ENV_FILE} (values not shown). Next: PYTHONPATH=src python -m amlop_ca1.db --apply-schema")


if __name__ == "__main__":
    main()
