"""Table 3 of the paper (the pixel box) on the CIFAR-10 networks: oval21, sri_resnet_a and ResNet18.

For every colour channel each pixel may move between the darkest and the brightest value of its
s x s window (pixel_box.neighbourhood_box, applied per channel). The box is mapped to the network's
input space (normalised for oval21 and sri_resnet_a; the two ResNet18 files take [0, 1] pixels) and
written as an ordinary VNNLIB box. alpha,beta-CROWN runs with PGD first and branch and bound on the
ReLUs (configs/abcrown_pixel_box.yaml). A counterexample counts only if it lies in the box and
ONNX Runtime gives it a margin <= 0 on the original network.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common import QUERIES, ROOT, WORK, append_csv, read_csv
from convverify.networks import margin
from convverify.onnx_export import box_query, rewrite_maxpool
from convverify.pixel_box import neighbourhood_box
from appendix_abcrown import NORMALISATION, batch_free, instances
from table2_abcrown import cifar10_test

NETWORKS = ("oval21", "sri_resnet_a", "authors_resnet18", "my_resnet18")
RESNET18_FILES = {"authors_resnet18": WORK / "authors_resnet18" / "resnet18.onnx",
                  "my_resnet18": ROOT / "models" / "my_resnet18.onnx"}
COLUMNS = ["benchmark", "network", "image", "cifar_index", "label", "s", "status", "margin", "seconds"]
OUT = QUERIES / "table3_pixel_box_cifar.csv"


def load(benchmark, work, image_source="cifar"):
    """[(network name, onnx path for alpha,beta-CROWN, ORT session of the original, index, label, image)]"""
    import onnx
    import onnxruntime as ort

    if benchmark in NORMALISATION:
        listed, sessions = instances(benchmark, image_source)
        prepared = {}
        for net in sessions:
            path = work / Path(net).name
            onnx.save(batch_free(onnx.load(str(ROOT / "benchmarks" / benchmark / net))), path)
            prepared[net] = path
        return [(Path(net).stem, prepared[net], sessions[net], index, label, image)
                for net, index, label, image in listed]
    source = RESNET18_FILES[benchmark]
    path = work / "resnet18_no_maxpool.onnx"
    rewrite_maxpool(source, path)
    session = ort.InferenceSession(str(source))
    test_images, _ = cifar10_test()
    rows = [r for r in read_csv(ROOT / "data" / "table2_images.csv") if r["model"] == benchmark]
    return [(benchmark, path, session, int(r["cifar_index"]), int(r["label"]),
             test_images[int(r["cifar_index"])].astype(np.float64)) for r in rows]


def to_input(x, benchmark):
    if benchmark not in NORMALISATION:
        return x
    mean, std = (np.array(v).reshape(3, 1, 1) for v in NORMALISATION[benchmark])
    return (x - mean) / std


def run_abcrown(a, onnx_path, spec, stem):
    result = f"{stem}.result"
    if os.path.exists(result):
        os.remove(result)
    cmd = [a.abcrown_python, "abcrown.py", "--config", str(ROOT / "configs" / "abcrown_pixel_box.yaml"),
           "--onnx_path", str(onnx_path), "--vnnlib_path", str(spec), "--results_file", result,
           "--cex_path", f"{stem}.counterexample", "--timeout", str(a.timeout), "--device", "cpu"]
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    start = time.monotonic()
    with open(f"{stem}.log", "w") as log:
        try:
            subprocess.run(cmd, cwd=os.path.join(a.abcrown_dir, "complete_verifier"), stdout=log,
                           stderr=subprocess.STDOUT, timeout=a.wall, env=env)
        except subprocess.TimeoutExpired:
            return "timeout", "", time.monotonic() - start
    text = open(result).read() if os.path.exists(result) else ""
    return (text.split() or ["error"])[0], text, time.monotonic() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=NETWORKS)
    ap.add_argument("--abcrown-dir", required=True)
    ap.add_argument("--abcrown-python", default=sys.executable)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--wall", type=float, default=700.0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--image", choices=("cifar", "box_centre"), default="cifar",
                    help="oval21 and sri_resnet_a only: the CIFAR-10 image or the VNNLIB box centre")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.image == "box_centre" and a.benchmark not in NORMALISATION:
        ap.error("--image box_centre needs oval21 or sri_resnet_a")
    suffix = "_box_centre" if a.image == "box_centre" else ""
    out = Path(a.out) if a.out else OUT.with_name(f"{OUT.stem}{suffix}.csv")
    work = WORK / f"table3_pixel_box_cifar{suffix}" / a.benchmark
    work.mkdir(parents=True, exist_ok=True)
    listed = load(a.benchmark, work, a.image)
    done = {(r["benchmark"], int(r["image"]), int(r["s"])) for r in (read_csv(out) if out.exists() else [])}
    todo = [(s, i) for s in (3, 5, 7, 9) for i in range(len(listed)) if (a.benchmark, i, s) not in done]
    todo = todo[:a.limit] if a.limit else todo
    print(f"{len(todo)} queries to run", flush=True)
    for n, (s, i) in enumerate(todo, 1):
        net, path, session, index, label, image = listed[i]
        lo, hi = (np.stack(c) for c in zip(*(neighbourhood_box(channel, s) for channel in image)))
        lo, hi = to_input(lo, a.benchmark).reshape(-1), to_input(hi, a.benchmark).reshape(-1)
        spec = work / "query.vnnlib"
        spec.write_text(box_query(lo, hi, label))
        stem = work / f"{i}_{s}"
        answer, text, seconds = run_abcrown(a, path, spec, stem)
        status, m = {"unsat": "SAFE", "timeout": "TIMEOUT"}.get(answer, "ERROR"), None
        if answer == "sat":
            values = dict((int(k), float(v)) for k, v in re.findall(r"\(X_(\d+)\s+([-+0-9.eE]+)\)", text))
            if len(values) == lo.size:
                x = np.array([values[k] for k in range(lo.size)])
                ulp = np.spacing(np.maximum(np.abs(lo), np.abs(hi)).astype(np.float32)).astype(np.float64)
                if np.all((lo - ulp <= x) & (x <= hi + ulp)):
                    x = np.clip(x, lo, hi).astype(np.float32).reshape(1, 3, 32, 32)
                    m = margin(session.run(None, {session.get_inputs()[0].name: x})[0][0].astype(np.float64), label)
                    status = "UNSAFE" if m <= 0.0 else "ERROR"
        if status in ("SAFE", "UNSAFE"):
            for suffix in (".log", ".result", ".counterexample"):
                Path(f"{stem}{suffix}").unlink(missing_ok=True)
        append_csv(out, {"benchmark": a.benchmark, "network": net, "image": i, "cifar_index": index, "label": label,
                         "s": s, "status": status, "margin": m, "seconds": round(seconds, 2)}, COLUMNS)
        print(f"[{n}/{len(todo)}] {net} image {i} s={s} {status} {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
