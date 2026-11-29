"""Fail clearly on missing LFS objects, without displaying source rows."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEYS = {
    "customers": {"country_code", "customer_id", "first_order_datetime"},
    "orders": {"country_code", "order_id", "order_value", "order_date"},
    "labels": {"country_code", "order_id", "customer_id", "is_fraud"},
}
for table, required in KEYS.items():
    path = ROOT / "data" / f"{table}_base.csv"
    if not path.is_file():
        raise SystemExit(f"Missing {path.name}; download the base Git LFS objects")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        first = handle.readline()
        if first.startswith("version https://git-lfs.github.com/spec/"):
            raise SystemExit(f"{path.name} is an LFS pointer; actual data is required")
        handle.seek(0)
        reader = csv.reader(handle)
        columns = next(reader, [])
        if next(reader, None) is None:
            raise SystemExit(f"{path.name} has no data records")
    if not required.issubset(columns):
        raise SystemExit(f"Unexpected schema in {path.name}")
    print(f"{path.name}: actual CSV present; required header columns verified")
