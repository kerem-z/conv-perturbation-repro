import numpy as np

import time

from common import QUERIES, progress, write_csv
from convverify import encoding, kernels, networks, verifier

STRENGTHS = np.arange(1001) / 1000.0


def main():
    rows, start = [], time.perf_counter()
    jobs = [(n, i) for n in networks.MNIST_FC_NETWORKS for i in networks.MNIST_FC_IMAGES]
    nets = {n: networks.mnist_fc_network(n) for n in networks.MNIST_FC_NETWORKS}
    bar = progress(jobs, len(jobs), " grid attack")
    for net_name, i in bar:
        net = nets[net_name]
        image, label = networks.mnist_fc_image(i)
        for padding in encoding.PADDINGS:
            for family in kernels.FAMILIES:
                for s in kernels.SIZES:
                    b, w = encoding.encode(image, family, s, padding)
                    logits = net.forward(b[None, :] + STRENGTHS[:, None] * w[None, :])
                    margins = logits[:, label] - np.delete(logits, label, axis=1).max(axis=1)
                    hits = np.nonzero(margins <= -1e-4)[0]
                    z = float(STRENGTHS[hits[0]]) if hits.size else None
                    if z is not None and not verifier.check_counterexample(net, image, label, family, s, z,
                                                                           padding)[0]:
                        z = None
                    rows.append({"network": net_name, "image": i, "kernel": family, "s": s,
                                 "padding": padding, "first_unsafe_z": z})
        if hasattr(bar, "set_postfix_str"):
            bar.set_postfix_str(f"{sum(r['first_unsafe_z'] is not None for r in rows)} of {len(rows)} attacks hit", refresh=False)
    write_csv(QUERIES / "grid_attack.csv", rows)
    print(f"{len(rows)} attacks in {time.perf_counter() - start:.0f} s, {sum(r['first_unsafe_z'] is not None for r in rows)} "
          f"found a misclassified image, written to results/queries/grid_attack.csv")


if __name__ == "__main__":
    main()
