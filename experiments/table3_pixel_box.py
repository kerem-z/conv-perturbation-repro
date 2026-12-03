import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import QUERIES, WORK, append_csv, read_csv
from convverify import networks, venus
from convverify.onnx_export import box_query
from convverify.pixel_box import check_box_counterexample, neighbourhood_box

COLUMNS = ["network", "image", "label", "s", "status", "margin", "seconds"]
OUT = QUERIES / "table3_pixel_box.csv"
COUNTEREXAMPLES = WORK / "table3_counterexamples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--wall", type=float, default=3700.0)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    nets = {n: networks.mnist_fc_network(n) for n in networks.MNIST_FC_NETWORKS}
    images = {i: networks.mnist_fc_image(i) for i in networks.MNIST_FC_IMAGES}
    done = {(r["network"], int(r["image"]), int(r["s"])) for r in (read_csv(OUT) if OUT.exists() else [])}
    todo = [(n, i, s) for s in (3, 5, 7, 9) for n in nets for i in images if (n, i, s) not in done]
    work = WORK / "table3_pixel_box"
    work.mkdir(parents=True, exist_ok=True)
    COUNTEREXAMPLES.mkdir(parents=True, exist_ok=True)
    boxes = {}
    for i, (image, label) in images.items():
        for s in (3, 5, 7, 9):
            lo, hi = neighbourhood_box(image, s)
            spec = work / f"image{i}_s{s}.vnnlib"
            spec.write_text(box_query(lo, hi, label))
            boxes[(i, s)] = (spec, lo, hi)

    def run(q):
        net, i, s = q
        image, label = images[i]
        spec, lo, hi = boxes[(i, s)]
        answer, summary, seconds = venus.run(nets[net].path, spec, work / f"{net}_{i}_{s}", a.timeout, a.wall,
                                             ("--split_strategy", "node"))
        status, m = {"unsat": "SAFE", "timeout": "TIMEOUT", "killed": "TIMEOUT"}.get(answer, "ERROR"), None
        if answer == "sat":
            point = venus.assignment(summary, lo.size)
            ok, x, m, _ = check_box_counterexample(nets[net], lo, hi, point, label) if point else (False,) * 4
            if ok:
                status = "UNSAFE"
                np.savez_compressed(COUNTEREXAMPLES / f"{net}_{i}_{s}.npz", x=x, image=image)
        return {"network": net, "image": i, "label": label, "s": s, "status": status, "margin": m,
                "seconds": round(seconds, 2)}

    with ThreadPoolExecutor(a.jobs) as pool:
        for k, row in enumerate(pool.map(run, todo), 1):
            append_csv(OUT, row, COLUMNS)
            print(f"[{k}/{len(todo)}] {row['network']} image {row['image']} s={row['s']} {row['status']}", flush=True)


if __name__ == "__main__":
    main()
