import argparse
import hashlib
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from common import QUERIES, ROOT, WORK, append_csv, read_csv
from convverify import encoding, kernels
from convverify.networks import margin
from convverify.onnx_export import rewrite_maxpool, strength_query, with_kernel_layer

CIFAR10 = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
CIFAR10_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
COLUMNS = ["image", "cifar_index", "label", "kernel", "s", "zbar", "status", "z_star", "margin", "seconds"]


def cifar10_test():
    path = WORK / "cifar-10-binary.tar.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CIFAR10, path)
    assert hashlib.md5(path.read_bytes()).hexdigest() == CIFAR10_MD5
    with tarfile.open(path) as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("test_batch.bin"))
        raw = np.frombuffer(tar.extractfile(member).read(), dtype=np.uint8).reshape(10000, 3073)
    return raw[:, 1:].reshape(10000, 3, 32, 32).astype(np.float32) / 255.0, raw[:, 0].astype(np.int64)


def run_abcrown(a, onnx_path, spec, stem):
    result = f"{stem}.result"
    if os.path.exists(result):
        os.remove(result)
    cmd = [a.abcrown_python, "abcrown.py", "--config", str(ROOT / "configs" / "abcrown_resnet18.yaml"),
           "--onnx_path", str(onnx_path), "--vnnlib_path", str(spec), "--results_file", result,
           "--cex_path", f"{stem}.counterexample", "--timeout", str(a.timeout), "--device", a.device]
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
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
    ap.add_argument("--model", required=True, choices=["my_resnet18", "authors_resnet18"])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--abcrown-dir", required=True)
    ap.add_argument("--abcrown-python", default=sys.executable)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--wall", type=float, default=700.0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--queries")
    ap.add_argument("--out")
    a = ap.parse_args()
    import onnx
    import onnxruntime as ort

    out = Path(a.out) if a.out else QUERIES / (f"table2_{a.model}.csv" if a.shards == 1 else f"table2_{a.model}_shard{a.shard}.csv")
    work = WORK / f"table2_{a.model}"
    work.mkdir(parents=True, exist_ok=True)
    listed = [r for r in read_csv(ROOT / "data" / "table2_images.csv") if r["model"] == a.model]
    test_images, _ = cifar10_test()
    images = [test_images[int(r["cifar_index"])] for r in listed]
    labels = [int(r["label"]) for r in listed]

    rewritten = work / "resnet18_no_maxpool.onnx"
    rewrite_maxpool(a.onnx, rewritten)
    original, check = ort.InferenceSession(a.onnx), ort.InferenceSession(str(rewritten))
    for x in images:
        l1 = original.run(None, {original.get_inputs()[0].name: x[None]})[0]
        l2 = check.run(None, {check.get_inputs()[0].name: x[None]})[0]
        assert np.abs(l1 - l2).max() < 1e-4 and l1.argmax() == l2.argmax()

    done = {(int(r["image"]), r["kernel"], int(r["s"]), float(r["zbar"]))
            for r in (read_csv(out) if out.exists() else [])}
    order = [(f, s, i, z) for f in kernels.FAMILIES for s in kernels.SIZES for i in range(len(images))
             for z in kernels.STRENGTHS]
    if a.queries:
        wanted = {(int(r["image"]), r["kernel"], int(r["s"]), float(r["zbar"])) for r in read_csv(a.queries)}
        order = [q for q in order if (q[2], q[0], q[1], q[3]) in wanted]
    todo = [q for k, q in enumerate(order) if k % a.shards == a.shard and (q[2], q[0], q[1], q[3]) not in done]
    print(f"{len(todo)} queries to run", flush=True)
    current = None
    for n, (family, s, i, zbar) in enumerate(todo, 1):
        image = images[i].astype(np.float64)
        if current != (family, s, i):
            b, w = encoding.encode(image, family, s)
            onnx.save(with_kernel_layer(rewritten, b, w), work / "query.onnx")
            current = (family, s, i)
        spec = work / "query.vnnlib"
        spec.write_text(strength_query(labels[i], zbar))
        answer, text, seconds = run_abcrown(a, work / "query.onnx", spec, work / f"{i}_{family}_{s}_{zbar}")
        status, z, m = {"unsat": "SAFE", "timeout": "TIMEOUT"}.get(answer, "ERROR"), None, None
        if answer == "sat":
            found = re.search(r"\(X_0\s+([-+0-9.eE]+)\)", text)
            z = float(found.group(1)) if found else None
            if z is not None and -np.spacing(np.float32(zbar)) <= z <= zbar + np.spacing(np.float32(zbar)):
                z = min(max(z, 0.0), zbar)
                x = encoding.perturb(image, family, s, z).astype(np.float32).reshape(1, 3, 32, 32)
                m = margin(original.run(None, {original.get_inputs()[0].name: x})[0][0].astype(np.float64), labels[i])
                status = "UNSAFE" if m <= 0.0 else "ERROR"
        append_csv(out, {"image": i, "cifar_index": listed[i]["cifar_index"], "label": labels[i], "kernel": family,
                         "s": s, "zbar": zbar, "status": status, "z_star": z, "margin": m,
                         "seconds": round(seconds, 2)}, COLUMNS)
        print(f"[{n:>{len(str(len(todo)))}}/{len(todo)}]  image {i:>2}  {family:<9}  s={s}  zbar={zbar}  {status:<7} {seconds:>6.1f} s", flush=True)


if __name__ == "__main__":
    main()
