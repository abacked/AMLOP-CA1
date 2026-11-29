"""Offline checks: python -m unittest discover -s infra/mlflow -p test_preflight.py."""
from pathlib import Path
import tempfile
import unittest
from urllib.parse import urlencode

import certifi

from storage_preflight import validate


class StoragePreflightTests(unittest.TestCase):
    def backend(self, **options):
        query = {"ssl_ca": certifi.where(), "ssl_check_hostname": "true", **options}
        return "mysql+pymysql://example_user:example_password@db.example.com/mlflow?" + urlencode(query)

    def test_local_default_is_explicitly_not_durable(self):
        self.assertEqual(validate("sqlite:////mlflow/mlflow.db", "/mlflow/artifacts"), "local")
        with self.assertRaises(ValueError):
            validate("sqlite:////mlflow/mlflow.db", "/mlflow/artifacts", True)

    def test_verified_sqlalchemy_pymysql_context_is_accepted(self):
        self.assertEqual(validate(self.backend(), "s3://example-bucket/mlflow", True), "durable-configured")

    def test_insecure_or_ambiguous_uri_options_fail(self):
        for kwargs in ({"ssl_check_hostname": "false"}, {"ssl_verify_identity": "true"},
                       {"ssl_disabled": "true"}, {"ssl_ca": "/missing.pem"}):
            with self.subTest(option=next(iter(kwargs))), self.assertRaises(ValueError):
                validate(self.backend(**kwargs), "s3://example-bucket/mlflow", True)

    def test_deployment_can_validate_container_ca_path_without_aws(self):
        self.assertEqual(validate(self.backend(ssl_ca="/opt/aws/rds-us-east-1-bundle.pem"),
                                  "s3://example-bucket/mlflow", True, check_ca=False), "durable-configured")

    def test_incomplete_artifact_destinations_and_credentials_fail(self):
        for destination in ("/mlflow/artifacts", "s3://example-bucket", "s3://user:secret@bucket/mlflow",
                            "s3://example-bucket/mlflow?token=secret"):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                validate(self.backend(), destination, True)

    def test_errors_never_echo_backend_credentials(self):
        with self.assertRaises(ValueError) as error:
            validate(self.backend(ssl_check_hostname="false"), "s3://example-bucket/mlflow", True)
        self.assertNotIn("example_password", str(error.exception))
        self.assertNotIn("example_user", str(error.exception))

    def test_bundle_is_reproducible_and_excludes_private_configuration(self):
        import zipfile
        from build_bundle import FILES, build

        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "first.zip", Path(folder) / "second.zip"
            self.assertEqual(build(first), build(second))
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as bundle:
                self.assertEqual(set(bundle.namelist()), set(FILES))
                self.assertFalse(any(".env" in name or ".elasticbeanstalk" in name for name in bundle.namelist()))


if __name__ == "__main__":
    unittest.main()
