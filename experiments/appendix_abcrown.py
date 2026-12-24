"""Tables 4 and 5 of the paper (appendix): oval21 and sri_resnet_a with parameterised kernels.

The networks and the images are those of the VNN-COMP 2022 benchmarks (fetch_appendix.py). Each
instance names a CIFAR-10 test image; its VNNLIB box is used only to check that the image and the
normalisation are right (the box centre must be the normalised image wherever the box was not
clipped at [0, 1]). The networks take normalised input (x - mean) / std, so the kernel layer is
built in pixel space and then normalised: b' = (b - mean) / std, w' = w / std. This is the same
affine map, folded into the prepended layer, and leaves the original network unchanged.

Each query runs alpha,beta-CROWN with input splitting on z (configs/abcrown_appendix.yaml).
A counterexample is accepted only if the perturbed image, computed directly in float64 and passed
through the original network with ONNX Runtime, has margin <= 0.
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
from convverify import encoding, kernels
from convverify.networks import margin
from convverify.onnx_export import strength_query, with_kernel_layer
from table2_abcrown import cifar10_test

NORMALISATION = {
    "oval21": ((0.485, 0.456, 0.406), (0.225, 0.225, 0.225)),
    "sri_resnet_a": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
}
IMAGE_IN_NAME = {"oval21": r"img(\d+)", "sri_resnet_a": r"idx_(\d+)"}
COLUMNS = ["network", "image", "cifar_index", "label", "kernel", "s", "zbar", "status", "z_star", "margin",
           "seconds"]


def read_box(path):
    text = Path(path).read_text()
    lo, hi = np.full(3072, np.nan), np.full(3072, np.nan)
    for m in re.finditer(r"\(assert \((<=|>=) X_(\d+) ([-+0-9.eE]+)\)\)", text):
        (hi if m[1] == "<=" else lo)[int(m[2])] = float(m[3])
    outputs = text[text.rfind("(assert (or"):]
    labels = {int(a) for a in re.findall(r"\(<= Y_(\d+) Y_\d+\)", outputs)}
    labels |= {int(b) for b in re.findall(r"\(>= Y_\d+ Y_(\d+)\)", outputs)}
    assert len(labels) == 1 and not np.isnan(lo).any() and not np.isnan(hi).any(), path
    return lo, hi, labels.pop()


def instances(benchmark, image_source="cifar"):
    """(network file, CIFAR-10 index, label, image) per VNN-COMP instance, after the checks.

    image_source "cifar" is the CIFAR-10 test image; "box_centre" is the centre of the VNNLIB box
    mapped back to pixels, which differs from it where the box was clipped at 0 or 1.
    """
    import onnxruntime as ort

    root = ROOT / "benchmarks" / benchmark
    mean, std = (np.array(v).reshape(3, 1, 1) for v in NORMALISATION[benchmark])
    test_images, test_labels = cifar10_test()
    rows, sessions = [], {}
    with open(root / "instances.csv") as f:
        listed = [line.strip().split(",") for line in f if line.strip()]
    for net, spec, _ in listed:
        index = int(re.search(IMAGE_IN_NAME[benchmark], spec)[1])
        lo, hi, label = read_box(root / spec)
        image = test_images[index].astype(np.float64)
        assert label == test_labels[index], (spec, label, test_labels[index])
        normalised = ((image - mean) / std).reshape(-1)
        floor, ceiling = (((v - mean) / std * np.ones((3, 32, 32))).reshape(-1) for v in (0.0, 1.0))
        unclipped = (lo > floor + 1e-6) & (hi < ceiling - 1e-6)
        assert np.all((lo - 1e-5 <= normalised) & (normalised <= hi + 1e-5)), spec
        assert unclipped.sum() >= 100 and np.abs((lo + hi) / 2 - normalised)[unclipped].max() < 1e-5, spec
        if net not in sessions:
            sessions[net] = ort.InferenceSession(str(root / net))
        session = sessions[net]
        logits = session.run(None, {session.get_inputs()[0].name: normalised.reshape(1, 3, 32, 32).astype(np.float32)})[0][0]
        assert logits.argmax() == label, spec
        if image_source == "box_centre":
            image = ((lo + hi) / 2).reshape(3, 32, 32) * std + mean
        rows.append((net, index, label, image))
    return rows, sessions


def batch_free(model):
    """Replace a Reshape to the constant shape [1, -1] by Flatten(axis=1), the same map at batch 1.

    sri_resnet_a flattens this way, which breaks the batched PGD attack of alpha,beta-CROWN.
    """
    from onnx import helper, numpy_helper

    constants = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for k, node in enumerate(model.graph.node):
        shape = constants.get(node.input[1]) if node.op_type == "Reshape" else None
        if shape is not None and shape.tolist() == [1, -1]:
            model.graph.node[k].CopyFrom(helper.make_node("Flatten", [node.input[0]], list(node.output),
                                                          name=node.name or f"flatten_{k}", axis=1))
    return model


def normalised_layer(image, family, s, benchmark):
    mean, std = (np.array(v).reshape(3, 1) for v in NORMALISATION[benchmark])
    b, w = encoding.encode(image, family, s)
    return ((b.reshape(3, -1) - mean) / std).reshape(-1), (w.reshape(3, -1) / std).reshape(-1)


def run_abcrown(a, onnx_path, spec, stem):
    result = f"{stem}.result"
    if os.path.exists(result):
        os.remove(result)
    cmd = [a.abcrown_python, "abcrown.py", "--config", str(ROOT / "configs" / "abcrown_appendix.yaml"),
           "--onnx_path", str(onnx_path), "--vnnlib_path", str(spec), "--results_file", result,
           "--cex_path", f"{stem}.counterexample", "--timeout", str(a.timeout), "--device", a.device]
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
    ap.add_argument("--benchmark", required=True, choices=sorted(NORMALISATION))
    ap.add_argument("--abcrown-dir", required=True)
    ap.add_argument("--abcrown-python", default=sys.executable)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--wall", type=float, default=700.0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, help="run only the first LIMIT queries of this shard (smoke test)")
    ap.add_argument("--image", default="cifar", choices=["cifar", "box_centre"])
    ap.add_argument("--queries", help="CSV with image, kernel, s, zbar: run only these queries")
    ap.add_argument("--out")
    a = ap.parse_args()
    import onnx

    name = f"table{4 if a.benchmark == 'oval21' else 5}_{a.benchmark}" + ("" if a.image == "cifar" else "_box_centre")
    out = Path(a.out) if a.out else QUERIES / (f"{name}.csv" if a.shards == 1 else f"{name}_shard{a.shard}.csv")
    work = WORK / name / f"shard{a.shard}"
    work.mkdir(parents=True, exist_ok=True)
    listed, sessions = instances(a.benchmark, a.image)
    print(f"{len(listed)} instances checked against their VNNLIB boxes", flush=True)

    done = {(int(r["image"]), r["kernel"], int(r["s"]), float(r["zbar"]))
            for r in (read_csv(out) if out.exists() else [])}
    order = [(f, s, i, z) for f in kernels.FAMILIES for s in kernels.SIZES for i in range(len(listed))
             for z in kernels.STRENGTHS]
    if a.queries:
        wanted = {(int(r["image"]), r["kernel"], int(r["s"]), float(r["zbar"])) for r in read_csv(a.queries)}
        order = [q for q in order if (q[2], q[0], q[1], q[3]) in wanted]
    todo = [q for k, q in enumerate(order) if k % a.shards == a.shard and (q[2], q[0], q[1], q[3]) not in done]
    todo = todo[:a.limit] if a.limit else todo
    print(f"{len(todo)} queries to run", flush=True)
    current = None
    for n, (family, s, i, zbar) in enumerate(todo, 1):
        net, index, label, image = listed[i]
        if current != (family, s, i):
            b, w = normalised_layer(image, family, s, a.benchmark)
            onnx.save(batch_free(with_kernel_layer(ROOT / "benchmarks" / a.benchmark / net, b, w)), work / "query.onnx")
            current = (family, s, i)
        spec = work / "query.vnnlib"
        spec.write_text(strength_query(label, zbar))
        stem = work / f"{i}_{family}_{s}_{zbar}"
        answer, text, seconds = run_abcrown(a, work / "query.onnx", spec, stem)
        status, z, m = {"unsat": "SAFE", "timeout": "TIMEOUT"}.get(answer, "ERROR"), None, None
        if answer == "sat":
            found = re.search(r"\(X_0\s+([-+0-9.eE]+)\)", text)
            z = float(found.group(1)) if found else None
            if z is not None and -np.spacing(np.float32(zbar)) <= z <= zbar + np.spacing(np.float32(zbar)):
                z = min(max(z, 0.0), zbar)
                mean, std = (np.array(v).reshape(3, 1, 1) for v in NORMALISATION[a.benchmark])
                x = encoding.perturb(image, family, s, z).reshape(3, 32, 32)
                x = ((x - mean) / std).astype(np.float32).reshape(1, 3, 32, 32)
                session = sessions[net]
                m = margin(session.run(None, {session.get_inputs()[0].name: x})[0][0].astype(np.float64), label)
                status = "UNSAFE" if m <= 0.0 else "ERROR"
        if status in ("SAFE", "UNSAFE"):
            for suffix in (".log", ".result", ".counterexample"):
                Path(f"{stem}{suffix}").unlink(missing_ok=True)
        append_csv(out, {"network": Path(net).stem, "image": i, "cifar_index": index, "label": label,
                         "kernel": family, "s": s, "zbar": zbar, "status": status, "z_star": z, "margin": m,
                         "seconds": round(seconds, 2)}, COLUMNS)
        print(f"[{n:>{len(str(len(todo)))}}/{len(todo)}]  image {i:>2}  {family:<9}  s={s}  zbar={zbar}  {status:<7} {seconds:>6.1f} s", flush=True)


if __name__ == "__main__":
    main()
