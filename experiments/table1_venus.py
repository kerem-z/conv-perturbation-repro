import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx

from common import QUERIES, WORK, append_csv, grid, read_csv
from convverify import encoding, networks, venus, verifier
from convverify.onnx_export import strength_query, with_kernel_layer

COLUMNS = ["network", "image", "label", "kernel", "s", "zbar", "padding", "status", "z_star", "margin", "seconds"]
OUT = QUERIES / "table1_venus.csv"


def status_of(answer, summary, zbar, net, image, label, family, s):
    if answer == "unsat":
        return "SAFE", None, None
    if answer in ("timeout", "killed"):
        return "TIMEOUT", None, None
    if answer == "sat":
        z = venus.assignment(summary, 1)[0]
        if -np.spacing(np.float32(zbar)) <= z <= zbar + np.spacing(np.float32(zbar)):
            z = min(max(z, 0.0), zbar)
            ok, m, _ = verifier.check_counterexample(net, image, label, family, s, z)
            if ok:
                return "UNSAFE", z, m
    return "ERROR", None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--wall", type=float, default=3700.0)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    nets = {n: networks.mnist_fc_network(n) for n in networks.MNIST_FC_NETWORKS}
    images = {i: networks.mnist_fc_image(i) for i in networks.MNIST_FC_IMAGES}
    done = {(r["network"], int(r["image"]), r["kernel"], int(r["s"]), float(r["zbar"]))
            for r in (read_csv(OUT) if OUT.exists() else [])}
    todo = [q for q in grid(nets, images) if (q[3], q[4], q[0], q[1], q[2]) not in done]
    work = WORK / "table1_venus"
    work.mkdir(parents=True, exist_ok=True)

    files = {}
    for family, s, zbar, net, i in todo:
        image, label = images[i]
        stem = work / f"{net}_{i}_{family}_{s}"
        if not (stem.with_suffix(".onnx")).exists():
            b, w = encoding.encode(image, family, s)
            onnx.save(with_kernel_layer(nets[net].path, b, w), stem.with_suffix(".onnx"))
        spec = work / f"image{i}_z{zbar}.vnnlib"
        spec.write_text(strength_query(label, zbar))
        files[(family, s, zbar, net, i)] = (stem.with_suffix(".onnx"), spec, work / f"{stem.name}_z{zbar}")

    def run(q):
        family, s, zbar, net, i = q
        image, label = images[i]
        onnx_path, spec, log = files[q]
        answer, summary, seconds = venus.run(onnx_path, spec, log, a.timeout, a.wall)
        status, z, m = status_of(answer, summary, zbar, nets[net], image, label, family, s)
        return {"network": net, "image": i, "label": label, "kernel": family, "s": s, "zbar": zbar,
                "padding": "reflect", "status": status, "z_star": z, "margin": m, "seconds": round(seconds, 2)}

    with ThreadPoolExecutor(a.jobs) as pool:
        for k, row in enumerate(pool.map(run, todo), 1):
            append_csv(OUT, row, COLUMNS)
            print(f"[{k}/{len(todo)}] {row['network']} image {row['image']} {row['kernel']} s={row['s']} "
                  f"zbar={row['zbar']} {row['status']} {row['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
