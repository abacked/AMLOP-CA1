# Team MLflow tracking server.
# Defaults: SQLite backend store and artifacts in /mlflow inside the container,
# served through the tracking server (clients get mlflow-artifacts: URIs).
# Every setting can be overridden with an environment variable, see entrypoint.sh.
# Elastic Beanstalk pulls the FROM image itself and does not expand build
# args, so the base image is written out here.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# pymysql: lets BACKEND_STORE_URI point at an RDS MySQL database later.
# boto3:   lets ARTIFACTS_DESTINATION point at an S3 bucket later.
RUN pip install mlflow==3.18.0 pymysql==1.1.2 boto3==1.44.13

# Public trust roots, not credentials. Download over verified HTTPS at build time.
RUN mkdir -p /opt/aws && python -c "import urllib.request,ssl; p='/opt/aws/rds-us-east-1-bundle.pem'; urllib.request.urlretrieve('https://truststore.pki.rds.amazonaws.com/us-east-1/us-east-1-bundle.pem',p); ssl.create_default_context(cafile=p)"

RUN useradd --system --create-home --uid 1000 mlflow \
    && mkdir -p /mlflow/artifacts \
    && chown -R mlflow:mlflow /mlflow

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY storage_preflight.py /usr/local/bin/storage_preflight.py
RUN chmod 755 /usr/local/bin/entrypoint.sh

VOLUME ["/mlflow"]
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '5000'), timeout=4)" || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
