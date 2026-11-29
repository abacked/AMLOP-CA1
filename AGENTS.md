# Project development

Use Python 3.12. For Linux/Cloud installation run `bash scripts/cloud/setup.sh`;
run tests with `bash scripts/cloud/test.sh`. The setup installs a pinned superset
of cleaning, feature, model and schema dependencies but does not merge PRs.
Rerun setup after changing branches/dependencies in a cached environment.

The base CSVs use Git LFS. Run `scripts/cloud/check_data.py` before tests; do not
treat pointer files, missing data or skipped database tests as full validation.
`SPBUY_DATA_DIR` is supported by some existing tests; the default is `data/`.

Never print environment variables, connection URLs, tokens or passwords. Never
commit `.env`, SSH keys, credentials or generated model/MLflow data. Do not copy
secrets into published environment files or write logs. Tests default to local
MLflow; live AWS checks require separately authorized access and configuration.

Do not change assignment deadlines, invent meeting/attendance/submission
evidence or mark incomplete tasks Done. Keep unverified customer history,
refunds, labels and identifiers outside model predictors. Fit preprocessing on
training rows only. Do not merge PRs or change cloud infrastructure unless asked.

Before committing, check `git var GIT_AUTHOR_IDENT` privately and confirm the
configured identity is the user's. Do not claim GitHub attribution proves sole
authorship or remove valid contributor/assistance disclosures.
