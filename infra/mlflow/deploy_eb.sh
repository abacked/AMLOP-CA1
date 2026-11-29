#!/usr/bin/env bash
# Deploy the team MLflow tracking server to AWS Elastic Beanstalk (Docker).
#
# Creates the EB application and a single-instance environment the first time,
# and redeploys the current folder on later runs. Everything is read from
# environment variables; nothing here contains credentials. AWS credentials
# come from the normal AWS CLI chain (~/.aws/credentials or AWS_* variables).
#
# Usage (from anywhere):
#   bash infra/mlflow/deploy_eb.sh
#
# Settings (defaults in brackets):
#   AWS_REGION          [us-east-1]
#   EB_APP_NAME         [amlop-team7-mlflow]
#   EB_ENV_NAME         [amlop-team7-mlflow-env]
#   EB_CNAME_PREFIX     [$EB_ENV_NAME]   -> http://<prefix>.<region>.elasticbeanstalk.com
#   EB_INSTANCE_TYPE    [t3.medium]   (t3.small hung under MLflow 3)
#   EB_SERVICE_ROLE     [LabRole]               (AWS Academy Learner Lab)
#   EB_INSTANCE_PROFILE [LabInstanceProfile]    (AWS Academy Learner Lab)
#   EB_PLATFORM         [docker]
#   MLFLOW_WORKERS      [1]
#   MLFLOW_ALLOWED_HOSTS [<env CNAME>,localhost,127.0.0.1]
# Optional, passed to the container only when set:
#   MLFLOW_BACKEND_STORE_URI, MLFLOW_ARTIFACTS_DESTINATION,
#   MLFLOW_CORS_ALLOWED_ORIGINS
set -euo pipefail

AWS_REGION="${AWS_REGION:-us-east-1}"
EB_APP_NAME="${EB_APP_NAME:-amlop-team7-mlflow}"
EB_ENV_NAME="${EB_ENV_NAME:-amlop-team7-mlflow-env}"
EB_CNAME_PREFIX="${EB_CNAME_PREFIX:-$EB_ENV_NAME}"
EB_INSTANCE_TYPE="${EB_INSTANCE_TYPE:-t3.medium}"
EB_SERVICE_ROLE="${EB_SERVICE_ROLE:-LabRole}"
EB_INSTANCE_PROFILE="${EB_INSTANCE_PROFILE:-LabInstanceProfile}"
EB_PLATFORM="${EB_PLATFORM:-docker}"
MLFLOW_WORKERS="${MLFLOW_WORKERS:-1}"

die() { echo "error: $*" >&2; exit 1; }

command -v eb >/dev/null 2>&1 || die "EB CLI not found. Install it with: pip install awsebcli"
command -v aws >/dev/null 2>&1 && {
    aws sts get-caller-identity --region "$AWS_REGION" >/dev/null 2>&1 \
        || die "AWS credentials are missing or expired. Start the lab and update ~/.aws/credentials."
}

# eb works on the current folder, so run from the folder holding the Dockerfile.
cd "$(dirname "$0")"

# This validates configuration, not credentials or an AWS migration. Never logs URIs.
python storage_preflight.py --deployment

echo "==> eb init $EB_APP_NAME ($EB_PLATFORM, $AWS_REGION)"
eb init "$EB_APP_NAME" --platform "$EB_PLATFORM" --region "$AWS_REGION"

if eb status "$EB_ENV_NAME" >/dev/null 2>&1; then
    echo "==> environment $EB_ENV_NAME exists, deploying current version"
    eb use "$EB_ENV_NAME"
    eb deploy "$EB_ENV_NAME" --timeout 30
else
    echo "==> creating environment $EB_ENV_NAME ($EB_INSTANCE_TYPE, single instance)"
    eb create "$EB_ENV_NAME" \
        --single \
        --instance_type "$EB_INSTANCE_TYPE" \
        --service-role "$EB_SERVICE_ROLE" \
        --instance_profile "$EB_INSTANCE_PROFILE" \
        --cname "$EB_CNAME_PREFIX" \
        --envvars "WORKERS=$MLFLOW_WORKERS" \
        --timeout 30
fi

CNAME="$(eb status "$EB_ENV_NAME" | awk '/CNAME:/ {print $2}')"
[ -n "$CNAME" ] || die "could not read the environment CNAME from 'eb status'"

# MLflow 3 rejects requests whose Host header is not allowed, so the public
# CNAME must be listed. eb setenv takes space-separated KEY=VALUE pairs, so
# values may contain commas.
settings=(
    "WORKERS=$MLFLOW_WORKERS"
    "ALLOWED_HOSTS=${MLFLOW_ALLOWED_HOSTS:-$CNAME,localhost,127.0.0.1}"
)
[ -n "${MLFLOW_BACKEND_STORE_URI:-}" ] && settings+=("BACKEND_STORE_URI=$MLFLOW_BACKEND_STORE_URI")
[ -n "${MLFLOW_ARTIFACTS_DESTINATION:-}" ] && settings+=("ARTIFACTS_DESTINATION=$MLFLOW_ARTIFACTS_DESTINATION")
[ -n "${MLFLOW_CORS_ALLOWED_ORIGINS:-}" ] && settings+=("CORS_ALLOWED_ORIGINS=$MLFLOW_CORS_ALLOWED_ORIGINS")
[ -n "${MLFLOW_REQUIRE_DURABLE_STORAGE:-}" ] && settings+=("REQUIRE_DURABLE_STORAGE=$MLFLOW_REQUIRE_DURABLE_STORAGE")

setting_names=()
for setting in "${settings[@]}"; do setting_names+=("${setting%%=*}"); done
echo "==> setting environment property names only: ${setting_names[*]}"
# EB CLI output may echo settings on failure; retain no raw credential diagnostics.
if ! eb setenv -e "$EB_ENV_NAME" "${settings[@]}" --timeout 30 >/dev/null 2>&1; then
    die "eb setenv failed (output hidden to protect secrets); inspect AWS status privately"
fi

echo "==> checking http://$CNAME/health"
for _ in $(seq 1 20); do
    if curl -fsS "http://$CNAME/health" >/dev/null 2>&1; then
        echo "MLflow is up. Add this to your .env:"
        echo "MLFLOW_TRACKING_URI=http://$CNAME"
        exit 0
    fi
    sleep 15
done
die "http://$CNAME/health did not respond; check 'eb health' and 'eb logs'"
