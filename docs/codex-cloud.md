# Codex Cloud setup

This setup branch starts from main; it does not merge the approved feature or
schema PRs or the model PR. Only tests present in the selected branch run.

## Published environment

Create a private Codex Cloud environment for `abacked/AMLOP-CA1`, using this
setup branch initially. Select Python 3.12 and use the installation command:

```bash
bash scripts/cloud/setup.sh
```

Use `bash scripts/cloud/test.sh` to run tests. The commands locate the repository
themselves and do not rely on exports persisting between setup/task shells.
PyArrow is installed intentionally, so nullable-string compatibility is tested.
GPU access is unnecessary: the model tests use CPU. Cloud dependencies include
the pending model/schema tools, even when main does not yet contain those files.
These are direct dependency pins, not a complete transitive lockfile.

Setup needs GitHub/Git LFS access plus Python package downloads. Use the normal
connected GitHub account; do not embed a token in a clone URL or script. Allow
the required package/Git LFS destinations in the environment's setup network
policy. Use the same installation command when refreshing cached dependencies.
No AWS credentials, DB connection or remote MLflow server are needed for the
normal cleaning/feature/model test suites.

The local tests are not a hosted Linux validation. A Cloud setup must finish,
run the tests and be published before it is ready for reuse. The available
environment listing currently only exposes a generic default environment with
no associated repositories; no project-specific environment has been published
by this setup. Browser access currently requires ChatGPT sign-in.

Validation on 29 November 2026: dependencies installed with both requirement
files and `pip check` passed. All three base files passed the data preflight.
The setup branch (main's cleaning code) passed 37 tests; the existing feature
branch passed 80 tests with the same dependency environment. Both runs used
warnings as errors. Bash scripts passed syntax checks using Git Bash. These
were Windows runs; the Linux bootstrap and hosted publication remain untested.

## Optional live integrations

Actual RDS and shared MLflow validation remain separate. Supply required private
values through the environment's personal-value controls, never this repository.
For RDS: endpoint/database/user/password/port, CA bundle and an authorized route
to the private database (bastion or supported private networking). A local
Workbench connection or laptop SSH tunnel is not available inside Cloud.
Retain certificate and server-identity verification; do not turn off identity
checks just to make a localhost tunnel work. Arrange endpoint-name verification
with the tunnel/VPN configuration before using it.

The schema tests in PR #66 deliberately permit disposable loopback databases
only. A generic Cloud environment will skip them unless an isolated local
MySQL service/test database is separately configured. Never bypass their guard
to point them at RDS. State skipped tests explicitly in test reports.

For shared MLflow, provide the deployed tracking URL and any required service
authentication/network access. Otherwise tests use their temporary local stores.
No cloud service is deployed by these scripts.

## GitHub attribution

Setup configures the checkout's Git author as `abacked` with the account's
ID-based GitHub noreply address. Verify author and committer before publishing;
Cloud/provider overrides may still affect the result. The PR's author is the
GitHub account actually creating it, separate from Git commit attribution.
Local GitHub CLI currently authenticates as `abacked`. Codex-generated metadata,
co-author information and required coursework assistance declarations are
separate; this setup does not conceal them or assert sole human authorship.
