"""Build a reproducible EB source zip from an explicit non-secret allowlist."""
import argparse
import hashlib
from pathlib import Path
import zipfile

FILES = (
    "Dockerfile", "Dockerrun.aws.json", "entrypoint.sh", "storage_preflight.py",
    ".ebextensions/01-mlflow.config", ".platform/nginx/conf.d/mlflow.conf",
)


def build(output):
    source = Path(__file__).resolve().parent
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(FILES):
            content = (source / name).read_bytes().replace(b"\r\n", b"\n")
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o755 if name.endswith(".sh") else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == set(FILES)
        assert archive.testzip() is None
    return hashlib.sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="Output zip outside Git (e.g. your submission artifact folder)")
    args = parser.parse_args()
    print("Source bundle SHA-256:", build(args.output))
