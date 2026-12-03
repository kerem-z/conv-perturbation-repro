import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def with_kernel_layer(network_path, b, w):
    base = onnx.load(str(network_path))
    g = base.graph
    weights = {t.name for t in g.initializer}
    [inp] = [i for i in g.input if i.name not in weights]
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    n = int(np.prod(dims))
    init = [numpy_helper.from_array(np.asarray(w, np.float64).astype(np.float32).reshape(1, n), "aug_w"),
            numpy_helper.from_array(np.asarray(b, np.float64).astype(np.float32), "aug_b")]
    if g.node[0].op_type == "Flatten" and g.node[0].input[0] == inp.name:
        nodes = [helper.make_node("Gemm", ["z", "aug_w", "aug_b"], ["x_augmented"], name="aug_gemm",
                                  alpha=1.0, beta=1.0, transA=0, transB=0)]
    else:
        init.append(numpy_helper.from_array(np.asarray([-1] + dims[1:], dtype=np.int64), "aug_shape"))
        nodes = [helper.make_node("Gemm", ["z", "aug_w", "aug_b"], ["x_augmented_flat"], name="aug_gemm",
                                  alpha=1.0, beta=1.0, transA=0, transB=0),
                 helper.make_node("Reshape", ["x_augmented_flat", "aug_shape"], ["x_augmented"],
                                  name="aug_reshape")]
    for k, node in enumerate(g.node):
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        copy.input[:] = ["x_augmented" if i == inp.name else i for i in node.input]
        copy.name = copy.name or f"orig_{k}_{node.op_type}"
        nodes.append(copy)
    graph = helper.make_graph(nodes, f"{g.name or 'net'}_augmented",
                              inputs=[helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 1])],
                              outputs=list(g.output), initializer=init + list(g.initializer))
    model = helper.make_model(graph, opset_imports=list(base.opset_import), producer_name="convverify")
    model.ir_version = base.ir_version
    onnx.checker.check_model(model)
    return model


def strength_query(label, zbar, n_classes=10):
    lines = ["(declare-const X_0 Real)"]
    lines += [f"(declare-const Y_{j} Real)" for j in range(n_classes)]
    lines += ["", "(assert (>= X_0 0.0))", f"(assert (<= X_0 {float(zbar)!r}))", "", "(assert (or"]
    lines += [f"    (and (>= Y_{j} Y_{label}))" for j in range(n_classes) if j != label]
    lines += ["))", ""]
    return "\n".join(lines)


def box_query(lo, hi, label, n_classes=10):
    lo, hi = np.ravel(lo), np.ravel(hi)
    lines = [f"(declare-const X_{i} Real)" for i in range(lo.size)]
    lines += [f"(declare-const Y_{j} Real)" for j in range(n_classes)]
    lines.append("")
    for i in range(lo.size):
        lines += [f"(assert (<= X_{i} {float(hi[i])!r}))", f"(assert (>= X_{i} {float(lo[i])!r}))"]
    lines += ["", "(assert (or"]
    lines += [f"    (and (>= Y_{j} Y_{label}))" for j in range(n_classes) if j != label]
    lines += ["))", ""]
    return "\n".join(lines)


def prepend_normalisation(src, dst, mean, std):
    m = onnx.load(str(src))
    g = m.graph
    old = g.input[0].name
    for node in g.node:
        node.input[:] = ["norm_output" if i == old else i for i in node.input]
    g.initializer.extend([numpy_helper.from_array(np.float32(mean).reshape(1, 3, 1, 1), "norm.mean"),
                          numpy_helper.from_array(np.float32(std).reshape(1, 3, 1, 1), "norm.std")])
    g.node.insert(0, helper.make_node("Div", ["norm_sub", "norm.std"], ["norm_output"], name="/norm/Div"))
    g.node.insert(0, helper.make_node("Sub", [old, "norm.mean"], ["norm_sub"], name="/norm/Sub"))
    for value, dims in ((g.input[0], [1, 3, 32, 32]), (g.output[0], [1, 10])):
        for d, size in zip(value.type.tensor_type.shape.dim, dims, strict=True):
            d.Clear()
            d.dim_value = size
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, str(dst))


def rewrite_maxpool(src, dst):
    m = onnx.shape_inference.infer_shapes(onnx.load(str(src)))
    g = m.graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(g.value_info) + list(g.input) + list(g.output)}
    producer = {o: n for n in g.node for o in n.output}
    nodes, init, count = [], [], 0
    for nd in g.node:
        if nd.op_type != "MaxPool":
            nodes.append(nd)
            continue
        at = {a.name: helper.get_attribute_value(a) for a in nd.attribute}
        k, strides, pads = list(at["kernel_shape"]), list(at.get("strides", [1, 1])), list(at.get("pads", [0] * 4))
        assert producer[nd.input[0]].op_type == "Relu" and not at.get("ceil_mode", 0)
        assert all(p < kk for p, kk in zip(pads, k + k))
        C, n, tag = shapes[nd.input[0]][1], k[0] * k[1], f"mp{count}"
        count += 1
        taps = np.zeros((C * n, C, k[0], k[1]), dtype=np.float32)
        for c in range(C):
            for t in range(n):
                taps[c * n + t, c, t // k[1], t % k[1]] = 1.0
        init.append(numpy_helper.from_array(taps, f"{tag}_taps_w"))
        current = f"{tag}_taps"
        nodes.append(helper.make_node("Conv", [nd.input[0], f"{tag}_taps_w"], [current], name=current,
                                      kernel_shape=k, strides=strides, pads=pads))
        level = 0
        while n > 1:
            p, r = n // 2, n % 2
            A = np.zeros((2 * p + r, n), dtype=np.float32)
            B = np.zeros((p + r, 2 * p + r), dtype=np.float32)
            for i in range(p):
                A[2 * i, 2 * i] = A[2 * i + 1, 2 * i + 1] = 1.0
                A[2 * i + 1, 2 * i] = -1.0
                B[i, 2 * i] = B[i, 2 * i + 1] = 1.0
            if r:
                A[2 * p, n - 1] = B[p, 2 * p] = 1.0
            eye = np.eye(C, dtype=np.float32)
            names = [f"{tag}_l{level}_{x}" for x in ("a", "relu", "b")]
            out = nd.output[0] if p + r == 1 else names[2]
            init += [numpy_helper.from_array(np.kron(eye, A).reshape(C * (2 * p + r), C * n, 1, 1), names[0] + "_w"),
                     numpy_helper.from_array(np.kron(eye, B).reshape(C * (p + r), C * (2 * p + r), 1, 1), names[2] + "_w")]
            nodes += [helper.make_node("Conv", [current, names[0] + "_w"], [names[0]], name=names[0], kernel_shape=[1, 1]),
                      helper.make_node("Relu", [names[0]], [names[1]], name=names[1]),
                      helper.make_node("Conv", [names[1], names[2] + "_w"], [out], name=names[2], kernel_shape=[1, 1])]
            current, n, level = out, p + r, level + 1
    del g.node[:]
    g.node.extend(nodes)
    g.initializer.extend(init)
    del g.value_info[:]
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
