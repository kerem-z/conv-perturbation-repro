import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from convverify import encoding, networks
from convverify.onnx_export import rewrite_maxpool, with_kernel_layer

needs_mnist_fc = pytest.mark.skipif(not networks.MNIST_FC_DIR.exists(), reason="run experiments/fetch_mnist_fc.py")


def run(model_or_path, x):
    data = model_or_path.SerializeToString() if isinstance(model_or_path, onnx.ModelProto) else str(model_or_path)
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    return session.run(None, {session.get_inputs()[0].name: x})[0]


@needs_mnist_fc
def test_kernel_layer_network_matches_the_original():
    net = networks.mnist_fc_network("mnist-net_256x2")
    image, _ = networks.mnist_fc_image(0)
    b, w = encoding.encode(image, "box", 5)
    model = with_kernel_layer(net.path, b, w)
    for z in (0.0, 0.5, 1.0):
        out = run(model, np.array([[z]], dtype=np.float32))[0]
        assert np.abs(out - net.forward(b + z * w)).max() < 1e-4


def test_maxpool_rewrite_is_exact(tmp_path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 9, 9])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 5, 5])
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["r"]),
         helper.make_node("MaxPool", ["r"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])],
        "pool", [x], [y])
    path = tmp_path / "pool.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    rewrite_maxpool(path, tmp_path / "rewritten.onnx")
    data = np.random.default_rng(0).normal(size=(1, 2, 9, 9)).astype(np.float32)
    assert np.array_equal(run(path, data), run(tmp_path / "rewritten.onnx", data))
