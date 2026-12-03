import argparse
import hashlib
import os

import numpy as np
import onnxruntime as ort

from common import ROOT, read_csv
from table2_abcrown import cifar10_test
from convverify.onnx_export import prepend_normalisation

SHA256 = "438770ba718bd9ae8270c99d7f5e4c8ed9bf915c8ea612dd1de7bbe019ffc0cd"
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def logits_of(session, x):
    name = session.get_inputs()[0].name
    return np.concatenate([session.run(None, {name: x[i:i + 1]})[0] for i in range(len(x))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", default="work/authors_resnet18")
    a = ap.parse_args()
    assert hashlib.sha256(open(a.onnx, "rb").read()).hexdigest() == SHA256, "not the file the authors shared"
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "resnet18.onnx")
    prepend_normalisation(a.onnx, out, MEAN, STD)

    images, labels = cifar10_test()
    original, prepared = ort.InferenceSession(a.onnx), ort.InferenceSession(out)
    normalised = (images - MEAN.reshape(1, 3, 1, 1)) / STD.reshape(1, 3, 1, 1)
    reference = original.run(None, {original.get_inputs()[0].name: normalised})[0]
    logits = logits_of(prepared, images)
    assert np.abs(logits - reference).max() < 1e-4
    accuracy = float((logits.argmax(1) == labels).mean())
    assert abs(accuracy - 0.7889) < 5e-5, accuracy
    listed = [int(r["cifar_index"]) for r in read_csv(ROOT / "data" / "table2_images.csv")
              if r["model"] == "authors_resnet18"]
    wrong = sorted(i for i in listed if logits[i].argmax() != labels[i])
    assert wrong == [26, 31, 63], wrong
    print(f"test accuracy {accuracy:.4f}, misclassified among the 50 images {wrong}; written to {out}")


if __name__ == "__main__":
    main()
