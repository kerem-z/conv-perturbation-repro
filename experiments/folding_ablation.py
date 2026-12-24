import argparse
import multiprocessing as mp
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np

import time

from common import QUERIES, run_queries, write_csv
from convverify import encoding, networks, verifier

NETS, IMAGES = {}, {}


def load():
    for name in networks.MNIST_FC_NETWORKS:
        NETS[name] = networks.mnist_fc_network(name)
    for i in networks.MNIST_FC_IMAGES:
        IMAGES[i] = networks.mnist_fc_image(i)


def run(query):
    bounds, net, i, s, zbar = query
    image, label = IMAGES[i]
    b, w = encoding.encode(image, "box", s)
    B = verifier.Bounds(NETS[net], b, w, label, *verifier.BOUNDS[bounds])
    zl, zu = np.array([0.0]), np.array([zbar])
    lo, hi = B.first_layer(zl, zu)
    r = verifier.verify(NETS[net], image, label, "box", s, zbar, bounds=bounds)
    return {"bounds": bounds, "network": net, "image": i, "s": s, "zbar": zbar, "status": r.status,
            "pieces": r.pieces, "closed_at_once": bool(B.lower(zl, zu)[0] > verifier.DELTA),
            "first_layer_width": float((hi - lo).mean()), "seconds": round(r.seconds, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    a = ap.parse_args()
    queries = [(bounds, n, i, s, z) for s in (3, 9) for bounds in verifier.BOUNDS for z in (0.2, 0.6, 1.0)
               for n in networks.MNIST_FC_NETWORKS for i in networks.MNIST_FC_IMAGES]
    start = time.perf_counter()
    with mp.Pool(a.workers, initializer=load) as pool:
        rows, counts = run_queries(pool, run, queries, "    ablation")
    write_csv(QUERIES / "folding_ablation.csv", rows)
    print(f"{len(rows)} queries in {time.perf_counter() - start:.0f} s, {counts['SAFE']} safe, {counts['UNSAFE']} unsafe, "
          "written to results/queries/folding_ablation.csv")


if __name__ == "__main__":
    main()
