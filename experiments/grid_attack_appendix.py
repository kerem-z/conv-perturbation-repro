"""Grid attack on oval21 and sri_resnet_a: an independent check of the alpha,beta-CROWN answers.

For every image and kernel the 1001 strengths z = 0, 0.001, ..., 1 are pushed through the original
network with ONNX Runtime (float32, reflect padding, normalised as in appendix_abcrown.py). The
first z with margin <= -1e-4 is recorded. A query reported SAFE on [0, z-bar] must have no such z
below z-bar, and a query reported UNSAFE should usually have one.
"""
import argparse
import time

import numpy as np

from common import QUERIES, write_csv
from convverify import kernels
from appendix_abcrown import instances, normalised_layer

STRENGTHS = np.arange(1001) / 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", choices=("cifar", "box_centre"), default="cifar")
    ap.add_argument("--benchmarks", nargs="+", choices=("oval21", "sri_resnet_a"), default=["oval21", "sri_resnet_a"])
    ap.add_argument("--out", help="CSV file (default results/queries/grid_attack_appendix[_box_centre].csv)")
    a = ap.parse_args()
    rows, start = [], time.perf_counter()
    for benchmark in a.benchmarks:
        listed, sessions = instances(benchmark, a.image)
        for i, (net, index, label, image) in enumerate(listed):
            session = sessions[net]
            name = session.get_inputs()[0].name
            for family in kernels.FAMILIES:
                for s in kernels.SIZES:
                    b, w = normalised_layer(image, family, s, benchmark)
                    x = (b[None, :] + STRENGTHS[:, None] * w[None, :]).astype(np.float32).reshape(-1, 3, 32, 32)
                    logits = np.concatenate([session.run(None, {name: x[k:k + 1]})[0] for k in range(len(x))])
                    margins = logits[:, label] - np.delete(logits, label, axis=1).max(axis=1)
                    hits = np.nonzero(margins <= -1e-4)[0]
                    rows.append({"benchmark": benchmark, "network": net.split("/")[-1][:-5], "image": i,
                                 "kernel": family, "s": s,
                                 "first_unsafe_z": float(STRENGTHS[hits[0]]) if hits.size else None})
            print(f"[{i + 1:>2}/{len(listed)}]  {benchmark} image {i:>2}  {sum(r['first_unsafe_z'] is not None for r in rows):>3} of {len(rows):>4} attacks hit  "
                  f"{time.perf_counter() - start:>5.0f} s", flush=True)
    write_csv(a.out or QUERIES / f"grid_attack_appendix{'_box_centre' if a.image == 'box_centre' else ''}.csv", rows)
    print(f"{len(rows)} attacks, {sum(r['first_unsafe_z'] is not None for r in rows)} found a misclassified image")


if __name__ == "__main__":
    main()
