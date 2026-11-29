# Team MLflow tracking server (PBI-05)

We run one MLflow tracking server for the whole team on AWS Elastic Beanstalk
(Docker platform). Everyone logs runs and registers models against it by
setting `MLFLOW_TRACKING_URI`.

Everything the server needs is in `infra/mlflow/`:

| File | Purpose |
| --- | --- |
| `Dockerfile` | `python:3.12-slim` with `mlflow==3.18.0`, plus `pymysql` and `boto3` so the same image can later use RDS MySQL or S3 |
| `entrypoint.sh` | Builds the `mlflow server` command from environment variables |
| `Dockerrun.aws.json` | Tells EB the container port (5000) and mounts `/var/app/mlflow-data` on the instance at `/mlflow` |
| `.platform/nginx/conf.d/mlflow.conf` | Raises the EB nginx upload limit to 200 MB so model artifacts can be uploaded |
| `.ebextensions/01-mlflow.config` | EB health check on `/health`, enhanced health reporting |
| `.ebignore` | Only uploads the files above to EB |
| `deploy_eb.sh` | Creates or updates the EB environment with the EB CLI |

## How the server is set up

By default the container uses:

- a SQLite backend store at `/mlflow/mlflow.db`
- local artifact storage at `/mlflow/artifacts`
- `--serve-artifacts`, so clients upload and download artifacts through the
  server. Runs get `mlflow-artifacts:/...` artifact URIs and team members do
  not need any AWS credentials to log models.

Nothing is hard-coded. The entrypoint reads these environment variables:

| Variable | Default | Notes |
| --- | --- | --- |
| `PORT` | `5000` | Keep at 5000 on EB, it must match `Dockerrun.aws.json` |
| `BACKEND_STORE_URI` | `sqlite:////mlflow/mlflow.db` | e.g. `mysql+pymysql://user:pass@host:3306/mlflow` |
| `ARTIFACTS_DESTINATION` | `/mlflow/artifacts` | e.g. `s3://bucket/mlflow` |
| `ALLOWED_HOSTS` | MLflow default (localhost and private IPs) | Comma-separated. Must include the EB CNAME, see below |
| `CORS_ALLOWED_ORIGINS` | MLflow default (localhost) | Only needed if another web app calls the API from a browser |
| `WORKERS` | `2` (EB: `1`) | Server worker processes; `deploy_eb.sh` sets 1 on EB |

MLflow 3 has a security middleware that rejects any request whose `Host`
header is not on the allowed list (HTTP 403). The defaults only cover
localhost and private IPs, so on EB the public CNAME
(`<env>.<region>.elasticbeanstalk.com`) has to be in `ALLOWED_HOSTS`.
`deploy_eb.sh` sets this for us. `/health` is exempt from the check, so the
EB health check works either way.

## Run it locally

From the repository root:

```bash
docker build -t amlop-mlflow infra/mlflow
docker volume create amlop-mlflow-data
docker run -d --name mlflow-local -p 127.0.0.1:5000:5000 \
  -v amlop-mlflow-data:/mlflow amlop-mlflow
curl http://127.0.0.1:5000/health        # prints OK
```

The UI is then at http://127.0.0.1:5000. The named volume keeps the database
and artifacts when the container is restarted or recreated.

## Deploy to Elastic Beanstalk (AWS Academy Learner Lab)

1. Start the lab in AWS Academy and wait for the dot to turn green.
2. Open **AWS Details**, click **Show** next to AWS CLI, and copy the block
   into `~/.aws/credentials` yourself (on Windows
   `C:\Users\<you>\.aws\credentials`). These credentials expire when the lab
   session ends, so repeat this step each session. Never commit them.
3. Install the tools once:

   ```bash
   python -m pip install awsebcli awscli
   eb --version
   ```

4. Deploy from the repository root (Git Bash or WSL on Windows):

   ```bash
   bash infra/mlflow/deploy_eb.sh
   ```

   The first run does `eb init` (Docker platform, `us-east-1`) and
   `eb create` with a single `t3.medium` instance using the Learner Lab
   `LabRole` service role and `LabInstanceProfile` instance profile. Later
   runs do `eb deploy` on the existing environment. After that the script
   sets the environment properties with `eb setenv` (`WORKERS=1` and
   `ALLOWED_HOSTS`), waits for `/health` and prints the tracking URI.
   Creating the environment takes around 5 to 10 minutes.

   Names and sizes can be changed without editing the script, for example:

   ```bash
   AWS_REGION=us-east-1 EB_APP_NAME=amlop-team7-mlflow \
   EB_ENV_NAME=amlop-team7-mlflow-env EB_INSTANCE_TYPE=t3.medium \
   bash infra/mlflow/deploy_eb.sh
   ```

   All settings and their defaults are listed at the top of `deploy_eb.sh`.

   **Why t3.medium and one worker.** Our first deployment on 29 Nov 2026 used
   `t3.small` with two workers. The instance sat at 85-100% CPU, `/health`
   timed out and EB configuration updates hung for 20 minutes before rolling
   back. Moving to `t3.medium` with `WORKERS=1` fixed it: `/health` answers
   steadily and `mlflow_smoke` passes against
   `http://amlop-team7-mlflow-env.us-east-1.elasticbeanstalk.com`.

   **Restrict port 80.** MLflow has no login, so do not leave the EB security
   group open to `0.0.0.0/0`. After the environment is created, replace the
   default port 80 rule on the instance security group
   (`awseb-...-AWSEBSecurityGroup-...`) with one `/32` rule per team member's
   current public IP. When someone's IP changes, update their rule.

5. Useful EB commands (run inside `infra/mlflow/`): `eb status`, `eb health`,
   `eb logs`, `eb open`, `eb terminate amlop-team7-mlflow-env` (deletes the
   environment and its data).

## Point the team at the server

Put the printed URL in your local `.env` (not committed):

```
MLFLOW_TRACKING_URI=http://amlop-team7-mlflow-env.us-east-1.elasticbeanstalk.com
MLFLOW_EXPERIMENT_NAME=amlop-ca1-fraud
```

Then check the server end to end from your machine:

```bash
export MLFLOW_TRACKING_URI=http://amlop-team7-mlflow-env.us-east-1.elasticbeanstalk.com
PYTHONPATH=src python -m amlop_ca1.mlflow_smoke
```

It logs a run with a tiny model, checks the artifact URI is on the server
(`mlflow-artifacts:`), reloads the model, registers it, loads it from the
registry and cleans up. To check data survives a restart or redeploy:

```bash
PYTHONPATH=src python -m amlop_ca1.mlflow_smoke --keep
# restart / redeploy, e.g. eb deploy or docker restart mlflow-local
PYTHONPATH=src python -m amlop_ca1.mlflow_smoke --check-kept
```

## Local test results

We tested the image locally with Docker (MLflow 3.18.0 client and server):

```
$ MLFLOW_TRACKING_URI=http://127.0.0.1:5000 PYTHONPATH=src python -m amlop_ca1.mlflow_smoke
tracking uri: http://127.0.0.1:5000
ok   server reachable
ok   run logged: 97876c2109b847729f9c9adbdab44218
ok   artifacts on server: mlflow-artifacts:/1/97876c2109b847729f9c9adbdab44218/artifacts
ok   model reloaded from run
ok   model registered and loaded: version 1
ok   cleaned up
```

`--keep`, then `docker restart mlflow-local`, then `--check-kept` passed
(`ok   kept run still listed: 1`, `ok   kept model still loads: version 1`).
The same passed after removing the container and starting a new one on the
same volume. With `ALLOWED_HOSTS=demo.us-east-1.elasticbeanstalk.com,localhost`
a request with that Host header got 200, a request with another Host header got
403, and `/health` returned 200.

## Limitations of this setup

- SQLite and the artifacts live on the EB instance's disk
  (`/var/app/mlflow-data`). They survive `eb deploy` and container restarts,
  but are lost if EB replaces or terminates the instance, or when the
  environment is terminated: `eb terminate` deletes every stored run and
  registered model. Changing the instance type also replaces the instance. When a Learner Lab session ends, AWS Academy
  stops running instances; if EB replaces the instance after the lab is
  started again, the data is gone. Run `mlflow_smoke --check-kept` after a lab
  restart if this matters for a demo.
- SQLite is a single file, so it suits one small instance and a small team
  but not scaling out to several instances.
- The server has no login and uses plain HTTP on the EB CNAME, so port 80 is
  limited to team IPs in the security group.

The image already accepts `BACKEND_STORE_URI` and `ARTIFACTS_DESTINATION`, so
the backend and artifact stores can be moved off the instance later by setting
`MLFLOW_BACKEND_STORE_URI` / `MLFLOW_ARTIFACTS_DESTINATION` before running
`deploy_eb.sh`, without rebuilding anything. Our evaluation of a more robust
architecture is written up separately (PBI-09).
