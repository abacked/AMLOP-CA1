#!/bin/sh
# Starts the MLflow tracking server. All settings come from environment
# variables so nothing has to be edited in the image to change them.
#
#   PORT                  port inside the container (default 5000; keep it in
#                         line with EXPOSE / Dockerrun.aws.json on Elastic Beanstalk)
#   BACKEND_STORE_URI     default sqlite:////mlflow/mlflow.db
#                         e.g. mysql+pymysql://user:pass@rds-host:3306/mlflow
#   ARTIFACTS_DESTINATION default /mlflow/artifacts, e.g. s3://bucket/mlflow
#   ALLOWED_HOSTS         comma-separated Host headers the server accepts
#                         (MLflow default: localhost and private IPs only).
#                         On Elastic Beanstalk this must include the env CNAME.
#   CORS_ALLOWED_ORIGINS  comma-separated browser origins (optional)
#   WORKERS               server worker processes (default 2)
set -eu

PORT="${PORT:-5000}"
BACKEND_STORE_URI="${BACKEND_STORE_URI:-sqlite:////mlflow/mlflow.db}"
ARTIFACTS_DESTINATION="${ARTIFACTS_DESTINATION:-/mlflow/artifacts}"
WORKERS="${WORKERS:-2}"

# No network writes: reject insecure/incomplete durable configuration before startup.
python /usr/local/bin/storage_preflight.py

set -- mlflow server \
    --host 0.0.0.0 \
    --port "$PORT" \
    --workers "$WORKERS" \
    --backend-store-uri "$BACKEND_STORE_URI" \
    --artifacts-destination "$ARTIFACTS_DESTINATION" \
    --serve-artifacts

if [ -n "${ALLOWED_HOSTS:-}" ]; then
    set -- "$@" --allowed-hosts "$ALLOWED_HOSTS"
fi
if [ -n "${CORS_ALLOWED_ORIGINS:-}" ]; then
    set -- "$@" --cors-allowed-origins "$CORS_ALLOWED_ORIGINS"
fi

echo "mlflow: port=$PORT workers=$WORKERS; storage values hidden"

# When started as root (e.g. /mlflow is a fresh host directory on Elastic
# Beanstalk), fix ownership of the data folder and drop to the mlflow user.
if [ "$(id -u)" = "0" ]; then
    mkdir -p /mlflow/artifacts
    if [ "$(stat -c %U /mlflow)" != "mlflow" ]; then
        chown -R mlflow:mlflow /mlflow
    fi
    exec setpriv --reuid=mlflow --regid=mlflow --init-groups "$@"
fi
exec "$@"
