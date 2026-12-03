import numpy as np

from convverify import encoding, kernels
from convverify.pixel_box import closest_kernel_distance, neighbourhood_box


def test_box_contains_every_blur():
    image = np.random.default_rng(1).random((10, 10))
    lo, hi = neighbourhood_box(image, 5)
    for family in ("box", "motion0", "motion45"):
        for z in (0.3, 1.0):
            x = encoding.perturb(image, family, 5, z).reshape(10, 10)
            assert (lo - 1e-12 <= x).all() and (x <= hi + 1e-12).all()


def test_a_real_blur_has_distance_zero():
    image = np.random.default_rng(2).random((10, 10))
    blurred = encoding.conv2d(image, kernels.as_array(kernels.target("box", 3)))
    assert closest_kernel_distance(image, blurred, 3, "convex") < 1e-7
