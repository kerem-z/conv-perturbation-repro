import time
from dataclasses import dataclass

import numpy as np

from . import encoding
from .networks import margin, onnxruntime_forward

DELTA = 1e-6

BOUNDS = {
    "folded": (True, True),
    "first_layer_only": (True, False),
    "property_only": (False, True),
    "no_folding": (False, False),
}


@dataclass
class Budget:
    seconds: float = 60.0
    max_pieces: int = 1 << 20
    max_halvings: int = 40
    batch: int = 2048


@dataclass
class Result:
    status: str
    pieces: int
    halvings: int
    seconds: float
    z_star: float | None = None
    margin: float | None = None
    margin_onnxruntime: float | None = None


class Bounds:
    def __init__(self, net, b, w, label, fold_first=True, fold_property=True):
        layers = net.layers
        self.b, self.w, self.label = b, w, label
        self.fold_first, self.fold_property = fold_first, fold_property
        self.first = layers[0]
        self.p = layers[0].W @ w
        self.q = layers[0].W @ b + layers[0].b
        self.hidden = layers[1:-1]
        self.last = layers[-1]
        self.others = [j for j in range(layers[-1].W.shape[0]) if j != label]
        self.Wm = layers[-1].W[label][None, :] - layers[-1].W[self.others]
        self.bm = layers[-1].b[label] - layers[-1].b[self.others]

    def first_layer(self, zl, zu):
        if self.fold_first:
            y0, y1 = zl[:, None] * self.p + self.q, zu[:, None] * self.p + self.q
            return np.minimum(y0, y1), np.maximum(y0, y1)
        x0, x1 = self.b + zl[:, None] * self.w, self.b + zu[:, None] * self.w
        mid, rad = 0.5 * (x0 + x1), 0.5 * np.abs(x1 - x0)
        centre, radius = mid @ self.first.W.T + self.first.b, rad @ np.abs(self.first.W).T
        return centre - radius, centre + radius

    def lower(self, zl, zu):
        lo, hi = self.first_layer(zl, zu)
        for layer in self.hidden:
            lo, hi = np.maximum(lo, 0.0), np.maximum(hi, 0.0)
            mid, rad = 0.5 * (lo + hi), 0.5 * (hi - lo)
            centre, radius = mid @ layer.W.T + layer.b, rad @ np.abs(layer.W).T
            lo, hi = centre - radius, centre + radius
        lo, hi = np.maximum(lo, 0.0), np.maximum(hi, 0.0)
        mid, rad = 0.5 * (lo + hi), 0.5 * (hi - lo)
        if self.fold_property:
            margins = mid @ self.Wm.T + self.bm - rad @ np.abs(self.Wm).T
        else:
            centre, radius = mid @ self.last.W.T + self.last.b, rad @ np.abs(self.last.W).T
            margins = (centre - radius)[:, [self.label]] - (centre + radius)[:, self.others]
        return margins.min(axis=1)

    def margins_at(self, z):
        h = np.maximum(z[:, None] * self.p + self.q, 0.0)
        for layer in self.hidden:
            h = np.maximum(h @ layer.W.T + layer.b, 0.0)
        return (h @ self.Wm.T + self.bm).min(axis=1)


def check_counterexample(net, image, label, family, s, z, padding="reflect"):
    x = encoding.perturb(image, family, s, z, padding)
    m1 = margin(net.forward(x), label)
    m2 = margin(onnxruntime_forward(net.path, x), label)
    return m1 <= -DELTA and m2 <= -DELTA, m1, m2


def verify(net, image, label, family, s, zbar, padding="reflect", budget=None, bounds="folded"):
    budget = budget or Budget()
    start = time.perf_counter()
    b, w = encoding.encode(image, family, s, padding)
    B = Bounds(net, b, w, label, *BOUNDS[bounds])
    zl, zu, depth = np.array([0.0]), np.array([float(zbar)]), np.array([0])
    pieces = halvings = 0
    tried = set()

    def result(status, **kw):
        return Result(status, pieces, halvings, time.perf_counter() - start, **kw)

    while zl.size:
        if time.perf_counter() - start > budget.seconds or pieces >= budget.max_pieces:
            return result("TIMEOUT")
        k = min(budget.batch, zl.size)
        l, u, d = zl[:k], zu[:k], depth[:k]
        zl, zu, depth = zl[k:], zu[k:], depth[k:]
        pieces += k
        halvings = max(halvings, int(d.max()))
        open_ = B.lower(l, u) <= DELTA
        l, u, d = l[open_], u[open_], d[open_]
        if not l.size:
            continue
        mid = 0.5 * (l + u)
        points = np.concatenate([l, mid, u])
        for z in np.unique(points[B.margins_at(points) <= -DELTA]):
            if float(z) in tried:
                continue
            tried.add(float(z))
            ok, m1, m2 = check_counterexample(net, image, label, family, s, float(z), padding)
            if ok:
                return result("UNSAFE", z_star=float(z), margin=m1, margin_onnxruntime=m2)
        if (d >= budget.max_halvings).any():
            return result("TIMEOUT")
        zl = np.concatenate([np.ravel(np.column_stack([l, mid])), zl])
        zu = np.concatenate([np.ravel(np.column_stack([mid, u])), zu])
        depth = np.concatenate([np.repeat(d + 1, 2), depth])
    return result("SAFE")
