import argparse
import multiprocessing as mp
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import time

from common import QUERIES, grid, run_queries, write_csv
from convverify import kernels, networks, verifier
from convverify.encoding import PADDINGS

COLUMNS = ["network", "image", "label", "kernel", "s", "zbar", "padding", "status", "z_star",
           "margin", "pieces", "halvings", "seconds"]
NETS, IMAGES = {}, {}


def load():
    for name in networks.MNIST_FC_NETWORKS:
        NETS[name] = networks.mnist_fc_network(name)
    for i in networks.MNIST_FC_IMAGES:
        IMAGES[i] = networks.mnist_fc_image(i)


def run(query):
    family, s, zbar, net, i, padding = query
    image, label = IMAGES[i]
    r = verifier.verify(NETS[net], image, label, family, s, zbar, padding)
    return {"network": net, "image": i, "label": label, "kernel": family, "s": s, "zbar": zbar,
            "padding": padding, "status": r.status, "z_star": r.z_star, "margin": r.margin,
            "pieces": r.pieces, "halvings": r.halvings, "seconds": round(r.seconds, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--padding", default="reflect", choices=PADDINGS)
    ap.add_argument("--kernels", default="paper", choices=["paper", "sharpen_rule"])
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    a = ap.parse_args()
    if a.kernels == "paper":
        queries = grid(networks.MNIST_FC_NETWORKS, networks.MNIST_FC_IMAGES)
        out = QUERIES / f"table1_my_verifier_{a.padding}.csv"
    else:
        queries = grid(networks.MNIST_FC_NETWORKS, networks.MNIST_FC_IMAGES,
                       families=kernels.SHARPEN_RULE_VARIANTS, sizes=(5, 7, 9))
        out = QUERIES / "table1_sharpen_rule.csv"
    start = time.perf_counter()
    desc = a.padding if a.kernels == "paper" else "sharpen rule"
    with mp.Pool(a.workers, initializer=load) as pool:
        rows, counts = run_queries(pool, run, [q + (a.padding,) for q in queries], f"{desc:>12}")
    write_csv(out, rows, COLUMNS)
    print(f"{len(rows)} queries in {time.perf_counter() - start:.0f} s, {counts['SAFE']} safe, {counts['UNSAFE']} unsafe, "
          f"{counts['TIMEOUT']} timeouts, written to results/queries/{out.name}")


if __name__ == "__main__":
    main()
