"""Register the best team models in the MLflow Model Registry and promote a champion.

The team reviews the comparison table (compare_models) at the scrum review.
This module then puts the top two runs into the registered model and points
the aliases at them:

- ``champion``: the model the Trust & Safety team should use.
- ``challenger``: the runner-up, kept ready for the next comparison.

Runs are picked from one batch (tag ``batch``) or one pipeline run (tag
``etl_run``) so every compared model was trained and scored on the same rows.

    # rank and register the top two runs trained on the base files
    PYTHONPATH=src python -m amlop_ca1.registry --batch base

    # the team picked a different champion at the review
    PYTHONPATH=src python -m amlop_ca1.registry --promote-run <run_id>

Load the champion anywhere with
``mlflow.sklearn.load_model("models:/amlop-fraud-detector@champion")``.
"""

import argparse
import os

import mlflow
from mlflow import MlflowClient

from amlop_ca1 import db
from amlop_ca1.compare_models import compare


MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "amlop-fraud-detector")
ALIASES = ("champion", "challenger")


def experiment_name():
    return os.environ.get("MLFLOW_EXPERIMENT_NAME", "amlop-ca1-fraud")


def find_runs(batch=None, etl_run=None, experiment=None):
    if not batch and not etl_run:
        raise ValueError("pass batch or etl_run")
    filters = ["attributes.status = 'FINISHED'"]
    if batch:
        filters.append(f"tags.batch = '{batch}'")
    if etl_run:
        filters.append(f"tags.etl_run = '{etl_run}'")
    runs = mlflow.search_runs(
        experiment_names=[experiment or experiment_name()], filter_string=" and ".join(filters),
    )
    if runs.empty:
        raise RuntimeError(f"no finished runs for {' and '.join(filters[1:])}")
    return runs


def latest_per_model(table):
    """Keep the best-ranked run of each contributor/version (the table is already ranked)."""
    return table.drop_duplicates(subset=["contributor", "version"], keep="first").reset_index(drop=True)


def register_run(run_id, model_name=MODEL_NAME, client=None):
    client = client or MlflowClient()
    try:
        client.get_registered_model(model_name)
    except mlflow.exceptions.MlflowException:
        client.create_registered_model(
            model_name, description="SP-buy order fraud detector (Team 7). Use the champion alias.",
        )
    run = client.get_run(run_id)
    # MLflow 3 stores log_model(name="model") under a logged-model ID, not
    # necessarily under runs/<run_id>/artifacts/model. Resolve that actual
    # location before creating a registry version; keep legacy runs supported.
    outputs = getattr(getattr(run, "outputs", None), "model_outputs", None) or []
    candidates = [client.get_logged_model(output.model_id) for output in outputs]
    candidates = [model for model in candidates if model.name == "model"]
    if len(candidates) > 1:
        raise ValueError("Run has multiple model outputs named model; choose one explicitly")
    source = candidates[0].artifact_location if candidates else f"runs:/{run_id}/model"
    model_options = {"model_id": candidates[0].model_id} if candidates else {}
    version = client.create_model_version(
        model_name, source=source, run_id=run_id, **model_options,
        tags={key: run.data.tags.get(key, "") for key in ("contributor", "version", "batch", "etl_run")},
    )
    return version.version


def set_alias(alias, version, model_name=MODEL_NAME, client=None):
    client = client or MlflowClient()
    client.set_registered_model_alias(model_name, alias, version)


def register_top_two(table, model_name=MODEL_NAME):
    """Register the two best-ranked runs and point champion/challenger at them."""
    client = MlflowClient()
    chosen = latest_per_model(table).head(len(ALIASES))
    result = []
    for alias, row in zip(ALIASES, chosen.itertuples(index=False)):
        version = register_run(row.run_id, model_name, client)
        set_alias(alias, version, model_name, client)
        client.set_model_version_tag(model_name, version, "valid_pr_auc", f"{row.valid_pr_auc:.4f}")
        result.append({
            "alias": alias, "version": version, "run_name": row.run_name,
            "contributor": row.contributor, "model_version": row.version,
            "valid_pr_auc": row.valid_pr_auc, "valid_f1": row.valid_f1,
        })
    return result


def promote_run(run_id, model_name=MODEL_NAME):
    """Make an existing run the champion (registering it if needed); old champion becomes challenger."""
    client = MlflowClient()
    try:
        old = client.get_model_version_by_alias(model_name, "champion").version
    except mlflow.exceptions.MlflowException:
        old = None
    existing = [
        v.version for v in client.search_model_versions(f"name = '{model_name}' and run_id = '{run_id}'")
    ]
    version = existing[0] if existing else register_run(run_id, model_name, client)
    set_alias("champion", version, model_name, client)
    if old and old != version:
        set_alias("challenger", old, model_name, client)
    return version


def main(argv=None):
    parser = argparse.ArgumentParser(description="Register top-2 team models and promote the champion.")
    parser.add_argument("--batch", help="compare runs with this batch tag")
    parser.add_argument("--etl-run", help="compare runs from one pipeline run (tag etl_run)")
    parser.add_argument("--promote-run", help="make this run id the champion instead")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--dry-run", action="store_true", help="only print the ranking")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args(argv)
    db.load_dotenv(args.env_file)

    if args.promote_run:
        version = promote_run(args.promote_run, args.model_name)
        print(f"{args.model_name} version {version} is now @champion")
        return
    table = latest_per_model(compare(find_runs(args.batch, args.etl_run)))
    columns = ["run_name", "contributor", "version", "valid_pr_auc", "valid_f1", "valid_precision", "valid_recall"]
    print(table[columns].round(4).to_string(index=False))
    if args.dry_run:
        return
    for item in register_top_two(table, args.model_name):
        print(f"@{item['alias']}: {args.model_name} v{item['version']} <- {item['run_name']} "
              f"(valid PR-AUC {item['valid_pr_auc']:.4f})")


if __name__ == "__main__":
    main()
