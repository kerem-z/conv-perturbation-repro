"""Join the shard files of a split run into one file of results/queries.

    python experiments/merge_shards.py table5_sri_resnet_a_box_centre

reads results/queries/table5_sri_resnet_a_box_centre_shard*.csv and writes
results/queries/table5_sri_resnet_a_box_centre.csv, sorted by family, size, image and strength.
The shard files are left in place.
"""
import sys

from common import QUERIES, read_csv, write_csv
from convverify import kernels


def main(name):
    paths = sorted(QUERIES.glob(f"{name}_shard*.csv"))
    if not paths:
        sys.exit(f"no files {name}_shard*.csv in {QUERIES}")
    rows = [r for path in paths for r in read_csv(path)]
    keys = {(r["network"], r["image"], r["kernel"], r["s"], r["zbar"]) for r in rows}
    assert len(keys) == len(rows), "a query appears in more than one shard"
    rows.sort(key=lambda r: (kernels.FAMILIES.index(r["kernel"]), int(r["s"]), int(r["image"]), float(r["zbar"])))
    write_csv(QUERIES / f"{name}.csv", rows)
    print(f"{len(paths)} shards, {len(rows)} queries -> {name}.csv")


if __name__ == "__main__":
    main(sys.argv[1])
