from fractions import Fraction

import numpy as np

FAMILIES = ("box", "sharpen", "motion0", "motion45", "motion90", "motion135")
SIZES = (3, 5, 7, 9)
STRENGTHS = (0.2, 0.4, 0.6, 0.8, 1.0)

SHARPEN_RULE_VARIANTS = ("sharpen_rule", "sharpen_rule_count")

MOTION_LINES = {
    0: lambda dr, dc: dc == 0,
    45: lambda dr, dc: dr == -dc,
    90: lambda dr, dc: dr == 0,
    135: lambda dr, dc: dr == dc,
}


def identity(s):
    h = s // 2
    return [[Fraction(int(r == h and c == h)) for c in range(s)] for r in range(s)]


def target(family, s):
    if s < 3 or s % 2 == 0:
        raise ValueError("kernel size must be odd and at least 3")
    h = s // 2
    if family == "box":
        return [[Fraction(1, s * s)] * s for _ in range(s)]
    if family.startswith("motion"):
        on_line = MOTION_LINES[int(family[len("motion"):])]
        return [[Fraction(1, s) if on_line(r - h, c - h) else Fraction(0) for c in range(s)] for r in range(s)]
    if family == "sharpen":
        diamond = [[abs(r - h) + abs(c - h) <= h for c in range(s)] for r in range(s)]
        return _sharpen(diamond, (s * s - 1) // 2)
    if family in SHARPEN_RULE_VARIANTS:
        nonzero = [[(h - 1 - r if r < h else r - h) <= c < s - (h - 1 - r if r < h else r - h)
                    for c in range(s)] for r in range(s)]
        count = sum(map(sum, nonzero)) - 1
        stated_count = s * s - 2 * h * (h + 1) - 1
        return _sharpen(nonzero, count if family == "sharpen_rule" else stated_count)
    raise ValueError(f"unknown kernel family {family!r}")


def _sharpen(nonzero, q):
    s, h = len(nonzero), len(nonzero) // 2
    return [[Fraction(2) if (r, c) == (h, h) else Fraction(-1, q) if nonzero[r][c] else Fraction(0)
             for c in range(s)] for r in range(s)]


def at_strength(family, s, z):
    P, I = target(family, s), identity(s)
    return [[I[r][c] + z * (P[r][c] - I[r][c]) for c in range(s)] for r in range(s)]


def as_array(kernel):
    return np.array([[float(v) for v in row] for row in kernel])
