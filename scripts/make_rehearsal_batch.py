"""Make a synthetic rehearsal batch from the base files, for practising the demo.

The tutor's real batch is only given out at the interview, so we rehearse with
a batch built from base data: a random sample of labelled orders gets new
order IDs and dates moved forward, so the files look like later orders from
the same customers. A few data issues are added on purpose so the cleaning
and quarantine paths run too:

- one exact duplicate order row and one blank order_id
- payment/collect spellings in a different case
- one label that conflicts with a stored base label (is_fraud flipped)
- refreshed activity counts for the sampled customers (newer snapshot)

    python scripts/make_rehearsal_batch.py --suffix rehearsal1 --orders 50000 --out data/rehearsal

The output is synthetic. Never commit it or report its model metrics as results
on real new data.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ID_DTYPES = {"country_code": "string", "customer_id": "string", "order_id": "string"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--suffix", default="rehearsal1")
    parser.add_argument("--orders", type=int, default=50000)
    parser.add_argument("--days", type=int, default=60, help="move order dates forward by this many days")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="data/rehearsal")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    data = Path(args.data_dir)
    labels = pd.read_csv(data / "labels_base.csv", dtype=ID_DTYPES, low_memory=False)
    orders = pd.read_csv(data / "orders_base.csv", dtype=ID_DTYPES, low_memory=False)
    customers = pd.read_csv(data / "customers_base.csv", dtype=ID_DTYPES, low_memory=False)

    sample = labels.sample(n=args.orders, random_state=args.seed).reset_index(drop=True)
    new_orders = sample[["country_code", "order_id"]].merge(orders, on=["country_code", "order_id"], how="left")
    new_orders = new_orders.dropna(subset=["order_value"]).reset_index(drop=True)
    sample = sample.merge(new_orders[["country_code", "order_id"]], on=["country_code", "order_id"])

    # New 10-character IDs that cannot clash with base IDs (base IDs are hex).
    new_ids = pd.Series([f"r{args.suffix[:2]}{i:07d}" for i in range(len(sample))], dtype="string")
    id_map = dict(zip(sample["order_id"], new_ids))
    sample["order_id"] = sample["order_id"].map(id_map)
    new_orders["order_id"] = new_orders["order_id"].map(id_map)
    dates = pd.to_datetime(new_orders["order_date"], format="mixed", errors="coerce")
    new_orders["order_date"] = (dates + pd.Timedelta(days=args.days)).dt.strftime("%Y/%m/%d")

    used = sample[["country_code", "customer_id"]].drop_duplicates()
    new_customers = used.merge(customers, on=["country_code", "customer_id"], how="left")
    new_customers = new_customers.dropna(subset=["num_orders_last_50days"]).reset_index(drop=True)
    bump = rng.integers(0, 3, len(new_customers))
    new_customers["num_orders_last_50days"] = new_customers["num_orders_last_50days"] + bump

    # Deliberate issues for the cleaning and quarantine paths.
    new_orders.loc[0:9, "payment_method"] = new_orders.loc[0:9, "payment_method"].str.upper()
    new_orders = pd.concat([new_orders, new_orders.iloc[[1]]], ignore_index=True)
    blank = new_orders.iloc[[2]].copy()
    blank["order_id"] = " "
    new_orders = pd.concat([new_orders, blank], ignore_index=True)
    conflict = labels.iloc[[0]].copy()
    conflict["is_fraud"] = 1 - conflict["is_fraud"]
    sample = pd.concat([sample, conflict], ignore_index=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    new_customers.to_csv(out / f"customers_{args.suffix}.csv", index=False)
    new_orders.to_csv(out / f"orders_{args.suffix}.csv", index=False)
    sample.to_csv(out / f"labels_{args.suffix}.csv", index=False)
    print(f"wrote {len(new_customers)} customers, {len(new_orders)} orders, {len(sample)} labels to {out}")


if __name__ == "__main__":
    main()
