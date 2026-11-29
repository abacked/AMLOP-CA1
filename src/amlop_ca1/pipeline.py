"""Prefect flow: load a new batch into MySQL, retrain every team model, log to MLflow.

One command handles a new batch end to end:

1. extract_and_load: download (or read) customers/orders/labels_<batch>.csv,
   clean them with cleaning.py and load them into the database (etl.py).
2. read_training_data: read all labelled orders from the database, so models
   are retrained on old and new data together.
3. train_model: run every team member's training module (TEAM_MODELS). Run names
   are ``etl-<batch>-<UTC time>-<contributor>-<version>`` and every run carries
   the tag ``etl_run`` so one pipeline run is easy to filter in MLflow.
4. compare_and_register: rank the runs of this pipeline run by validation
   PR-AUC, register the top two and point @champion/@challenger at them.
5. publish_report: write a Markdown summary to reports/generated/ and to the
   Prefect UI as an artifact.

Examples (configuration comes from .env or environment variables):

    # tutor gives a URL folder and a suffix
    PYTHONPATH=src python -m amlop_ca1.pipeline --batch new1 --url-prefix https://host/path/

    # or three separate URLs
    PYTHONPATH=src python -m amlop_ca1.pipeline --batch new1 \\
        --customers-url URL --orders-url URL --labels-url URL

    # files already in data/
    PYTHONPATH=src python -m amlop_ca1.pipeline --batch base

    # long-running deployment, triggered from the Prefect UI with parameters
    PYTHONPATH=src python -m amlop_ca1.pipeline --serve
"""

import os

# Keep the local ephemeral Prefect server quiet and avoid its telemetry write race.
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")

import argparse  # noqa: E402
import importlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from prefect import flow, get_run_logger, task  # noqa: E402
from prefect.artifacts import create_markdown_artifact
from prefect.cache_policies import NO_CACHE

from amlop_ca1 import db, etl


# (module, version) for every model the team maintains. Add new versions here.
TEAM_MODELS = [
    ("amlop_ca1.train_rz23", "v1"),
    ("amlop_ca1.train_rz23", "v2"),
    ("amlop_ca1.train_abacked", "v1"),
    ("amlop_ca1.train_abacked", "v2"),
]
REPORT_DIR = Path("reports/generated")


@task(name="extract-and-load", retries=1, retry_delay_seconds=10, cache_policy=NO_CACHE)
def extract_and_load(batch, data_dir, url_prefix, urls, force_reload):
    logger = get_run_logger()
    summary = etl.run_etl(batch, data_dir=data_dir, url_prefix=url_prefix, urls=urls,
                          force_reload=force_reload)
    logger.info("ETL summary: %s", summary)
    return summary


@task(name="read-training-data", cache_policy=NO_CACHE)
def read_training_data():
    logger = get_run_logger()
    started = time.perf_counter()
    with db.connect() as conn:
        frame = etl.read_training_frame(conn)
        counts = db.table_counts(conn)
    logger.info("read %d labelled orders (fraud rate %.2f%%) in %.1fs; table counts %s",
                len(frame), 100 * frame["is_fraud"].mean(), time.perf_counter() - started, counts)
    return frame, counts


@task(name="train-model", cache_policy=NO_CACHE)
def train_model(module_name, version, frame, batch, etl_run):
    logger = get_run_logger()
    module = importlib.import_module(module_name)
    run_name = f"{etl_run}-{module.CONTRIBUTOR}-{version}"
    started = time.perf_counter()
    run_id = module.train(frame, version=version, run_name=run_name, batch=batch, device="cpu")
    import mlflow
    mlflow.MlflowClient().set_tag(run_id, "etl_run", etl_run)
    logger.info("%s finished in %.1fs (run id %s)", run_name, time.perf_counter() - started, run_id)
    return {"run_name": run_name, "run_id": run_id}


@task(name="compare-and-register", cache_policy=NO_CACHE)
def compare_and_register(etl_run, promote):
    from amlop_ca1 import registry
    from amlop_ca1.compare_models import compare

    logger = get_run_logger()
    table = registry.latest_per_model(compare(registry.find_runs(etl_run=etl_run)))
    logger.info("model ranking for %s:\n%s", etl_run, table[[
        "run_name", "valid_pr_auc", "valid_f1", "valid_precision", "valid_recall", "test_pr_auc",
    ]].round(4).to_string(index=False))
    promoted = registry.register_top_two(table) if promote else []
    for item in promoted:
        logger.info("@%s -> %s v%s (%s)", item["alias"], registry.MODEL_NAME, item["version"], item["run_name"])
    return table, promoted


def safe_tracking_uri(uri):
    """Describe a tracking endpoint without publishing credentials or URL tokens."""
    try:
        parts = urlsplit(str(uri))
        if parts.scheme in ("http", "https") and parts.hostname:
            host = parts.hostname
            if ":" in host:
                host = f"[{host}]"
            port = f":{parts.port}" if parts.port is not None else ""
            return f"{parts.scheme}://{host}{port}"
        return f"{parts.scheme or 'local'} tracking store"
    except ValueError:
        return "tracking store (address hidden)"


@task(name="publish-report", cache_policy=NO_CACHE)
def publish_report(etl_run, summary, counts, table, promoted, seconds):
    import mlflow

    lines = [
        f"# Fraud pipeline run `{etl_run}`",
        "",
        f"- Finished: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}, total {seconds:.0f}s",
        f"- MLflow: {safe_tracking_uri(mlflow.get_tracking_uri())} (filter `tags.etl_run = '{etl_run}'`)",
        "",
        "## Data load",
        "",
        "| item | value |",
        "| --- | --- |",
    ]
    lines += [f"| {key} | {value} |" for key, value in summary.items()]
    lines += ["", "## Database row counts", "", "| table | rows |", "| --- | ---: |"]
    lines += [f"| {key} | {value:,} |" for key, value in counts.items()]
    lines += ["", "## Models (ranked by validation PR-AUC)", "",
              "| run | valid PR-AUC | valid F1 | precision | recall | test PR-AUC |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in table.itertuples(index=False):
        lines.append(f"| {row.run_name} | {row.valid_pr_auc:.4f} | {row.valid_f1:.4f} | "
                     f"{row.valid_precision:.4f} | {row.valid_recall:.4f} | {row.test_pr_auc:.4f} |")
    if promoted:
        lines += ["", "## Model registry", ""]
        lines += [f"- @{p['alias']}: version {p['version']} from `{p['run_name']}`" for p in promoted]
    markdown = "\n".join(lines) + "\n"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{etl_run}.md"
    path.write_text(markdown, encoding="utf-8")
    create_markdown_artifact(markdown=markdown, key="fraud-pipeline-report",
                             description=f"Pipeline run {etl_run}")
    return str(path)


@flow(name="fraud-etl-retrain", log_prints=True)
def fraud_pipeline(batch: str, data_dir: str = "data", url_prefix: str | None = None,
                   customers_url: str | None = None, orders_url: str | None = None,
                   labels_url: str | None = None, retrain: bool = True,
                   retrain_if_unchanged: bool = False, promote: bool = True,
                   force_reload: bool = False):
    """Load one batch, retrain all team models on all labelled data and register the best two."""
    logger = get_run_logger()
    started = time.perf_counter()
    etl.check_suffix(batch)
    etl_run = f"etl-{batch}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    urls = {name: url for name, url in
            (("customers", customers_url), ("orders", orders_url), ("labels", labels_url)) if url}
    summary = extract_and_load(batch, data_dir, url_prefix, urls or None, force_reload)

    if not retrain or (summary["status"] == "already_loaded" and not retrain_if_unchanged):
        logger.info("no new data loaded (or retrain disabled); skipping training")
        return {"etl_run": etl_run, "etl": summary, "trained": []}

    frame, counts = read_training_data()
    trained = [train_model(module, version, frame, batch, etl_run) for module, version in TEAM_MODELS]
    table, promoted = compare_and_register(etl_run, promote)
    seconds = time.perf_counter() - started
    report = publish_report(etl_run, summary, counts, table, promoted, seconds)
    logger.info("pipeline %s finished in %.1fs; report %s", etl_run, seconds, report)
    return {"etl_run": etl_run, "etl": summary, "trained": trained, "promoted": promoted,
            "report": report, "seconds": round(seconds, 1)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the fraud ETL + retraining flow.")
    parser.add_argument("--batch", help="file suffix, e.g. base or new1")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--url-prefix")
    parser.add_argument("--customers-url")
    parser.add_argument("--orders-url")
    parser.add_argument("--labels-url")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--no-retrain", action="store_true")
    parser.add_argument("--retrain-if-unchanged", action="store_true",
                        help="retrain even when this batch was already loaded")
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument("--force-reload", action="store_true")
    parser.add_argument("--serve", action="store_true",
                        help="serve the flow as a Prefect deployment instead of running once")
    args = parser.parse_args(argv)

    db.load_dotenv(args.env_file)
    logging.basicConfig(level=logging.INFO)
    if args.serve:
        fraud_pipeline.serve(name="fraud-etl-retrain",
                             parameters={"data_dir": args.data_dir} if args.data_dir else None)
        return
    if not args.batch:
        parser.error("--batch is required unless --serve is used")
    result = fraud_pipeline(
        batch=args.batch, data_dir=args.data_dir, url_prefix=args.url_prefix,
        customers_url=args.customers_url, orders_url=args.orders_url, labels_url=args.labels_url,
        retrain=not args.no_retrain, retrain_if_unchanged=args.retrain_if_unchanged,
        promote=not args.no_promote, force_reload=args.force_reload,
    )
    print(result)


if __name__ == "__main__":
    main()
