import numpy as np

from .encoding import NUMPY_PAD_MODE
from .networks import margin, onnxruntime_forward

KERNEL_CLASSES = ("convex", "free")


def neighbourhood_box(image, s):
    x = np.asarray(image, dtype=np.float64)
    h = s // 2
    windows_lo = np.lib.stride_tricks.sliding_window_view(np.pad(x, h, constant_values=np.inf), (s, s))
    windows_hi = np.lib.stride_tricks.sliding_window_view(np.pad(x, h, constant_values=-np.inf), (s, s))
    return windows_lo.min(axis=(-2, -1)), windows_hi.max(axis=(-2, -1))


def check_box_counterexample(net, lo, hi, x, label, delta=1e-6):
    lo, hi, x = (np.ravel(np.asarray(a, dtype=np.float64)) for a in (lo, hi, x))
    ulp = np.spacing(np.maximum(np.abs(lo), np.abs(hi)).astype(np.float32)).astype(np.float64)
    if (np.maximum(lo - x, x - hi) > ulp).any():
        return False, None, None, None
    x = np.clip(x, lo, hi)
    m1 = margin(net.forward(x), label)
    m2 = margin(onnxruntime_forward(net.path, x), label)
    return m1 <= -delta and m2 <= -delta, x, m1, m2


def closest_kernel_distance(image, target, s, kernel_class="convex", padding="reflect"):
    from scipy.optimize import linprog

    x = np.asarray(image, dtype=np.float64)
    H, W = x.shape
    padded = np.pad(x, s // 2, mode=NUMPY_PAD_MODE[padding])
    A = np.stack([padded[a:a + H, b:b + W].reshape(-1) for a in range(s) for b in range(s)], axis=1)
    y = np.ravel(target)
    n, m = A.shape
    cost = np.zeros(m + 1)
    cost[-1] = 1.0
    ones = np.ones((n, 1))
    A_ub = np.vstack([np.hstack([A, -ones]), np.hstack([-A, -ones])])
    b_ub = np.concatenate([y, -y])
    if kernel_class == "convex":
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=np.concatenate([np.ones(m), [0.0]])[None, :],
                      b_eq=[1.0], bounds=[(0.0, None)] * (m + 1), method="highs")
    else:
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * m + [(0.0, None)], method="highs")
    assert res.status == 0, res.message
    return float(np.abs(A @ res.x[:m] - y).max())
