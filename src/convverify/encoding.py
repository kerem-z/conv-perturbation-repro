import numpy as np

from . import kernels

PADDINGS = ("reflect", "zero", "replicate", "symmetric", "circular")
NUMPY_PAD_MODE = {"zero": "constant", "replicate": "edge", "reflect": "reflect",
                  "symmetric": "symmetric", "circular": "wrap"}


def conv2d(image, kernel, padding="reflect"):
    x = np.asarray(image, dtype=np.float64)
    K = np.asarray(kernel, dtype=np.float64)
    s, h = K.shape[0], K.shape[0] // 2
    padded = np.pad(x, h, mode=NUMPY_PAD_MODE[padding])
    H, W = x.shape
    out = np.zeros((H, W))
    for a in range(s):
        for b in range(s):
            if K[a, b] != 0.0:
                out += K[a, b] * padded[a:a + H, b:b + W]
    return out


def convolve(image, kernel, padding="reflect"):
    x = np.asarray(image, dtype=np.float64)
    if x.ndim == 2:
        return conv2d(x, kernel, padding).reshape(-1)
    return np.stack([conv2d(channel, kernel, padding) for channel in x]).reshape(-1)


def encode(image, family, s, padding="reflect"):
    P, I = kernels.target(family, s), kernels.identity(s)
    A = [[P[r][c] - I[r][c] for c in range(s)] for r in range(s)]
    b = convolve(image, kernels.as_array(I), padding)
    w = convolve(image, kernels.as_array(A), padding)
    return b, w


def perturb(image, family, s, z, padding="reflect"):
    return convolve(image, kernels.as_array(kernels.at_strength(family, s, z)), padding)
