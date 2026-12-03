import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MNIST_FC_DIR = ROOT / "benchmarks" / "mnist_fc"
MNIST_FC_NETWORKS = ("mnist-net_256x2", "mnist-net_256x4", "mnist-net_256x6")
MNIST_FC_IMAGES = tuple(range(15))


@dataclass(frozen=True)
class Layer:
    W: np.ndarray
    b: np.ndarray


@dataclass(frozen=True)
class Network:
    layers: tuple
    path: str

    @property
    def n_inputs(self):
        return self.layers[0].W.shape[1]

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        batch = x.ndim == 2 and x.shape[1] == self.n_inputs
        h = x.reshape(-1, self.n_inputs)
        for i, layer in enumerate(self.layers):
            h = h @ layer.W.T + layer.b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h if batch else h[0]


def load_network(path):
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(path)).graph
    weights = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    layers = []
    for node in graph.node:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type == "Gemm":
            W = weights[node.input[1]].astype(np.float64) * attrs.get("alpha", 1.0)
            if not attrs.get("transB", 0):
                W = W.T
            b = weights[node.input[2]].astype(np.float64) * attrs.get("beta", 1.0)
            layers.append(Layer(W, b.reshape(-1)))
        elif node.op_type not in ("Flatten", "Relu"):
            raise NotImplementedError(f"{path}: {node.op_type} is not supported")
    return Network(tuple(layers), str(path))


def onnxruntime_forward(path, x):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    out = session.run(None, {inp.name: np.asarray(x, dtype=np.float32).reshape(shape)})[0]
    return out.reshape(-1).astype(np.float64)


def margin(logits, label):
    return float(logits[label] - np.delete(logits, label).max())


def mnist_fc_image(index):
    eps = 0.03
    text = (MNIST_FC_DIR / "vnnlib" / f"prop_{index}_{eps}.vnnlib").read_text()
    lo, hi = np.zeros(784), np.zeros(784)
    for i, v in re.findall(r"\(assert \(>= X_(\d+) ([-+\d.eE]+)\)\)", text):
        lo[int(i)] = float(v)
    for i, v in re.findall(r"\(assert \(<= X_(\d+) ([-+\d.eE]+)\)\)", text):
        hi[int(i)] = float(v)
    label = int(re.search(r"\(>= Y_\d+ Y_(\d+)\)", text).group(1))
    x = np.where(lo == 0.0, hi - eps, np.where(hi == 1.0, lo + eps, 0.5 * (lo + hi)))
    grey = np.rint(x * 255.0)
    assert np.abs(x - grey / 255.0).max() < 1e-6, "image is not on the k/255 grid"
    return (grey / 255.0).reshape(28, 28), label


def mnist_fc_network(name):
    return load_network(MNIST_FC_DIR / "onnx" / f"{name}.onnx")
