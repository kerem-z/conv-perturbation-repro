import numpy as np
import pytest

from convverify import encoding, kernels

RNG = np.random.default_rng(0)


@pytest.mark.parametrize("padding", encoding.PADDINGS)
@pytest.mark.parametrize("family", kernels.FAMILIES)
@pytest.mark.parametrize("s", (3, 9))
def test_encoding_equals_direct_convolution(padding, family, s):
    image = RNG.random((12, 12))
    b, w = encoding.encode(image, family, s, padding)
    assert np.array_equal(b, image.reshape(-1))
    for z in (0.0, 0.37, 1.0):
        assert np.allclose(b + z * w, encoding.perturb(image, family, s, z, padding), atol=1e-12)


def test_colour_channels_use_the_same_kernel():
    image = RNG.random((3, 8, 8))
    b, w = encoding.encode(image, "motion45", 5)
    for c in range(3):
        bc, wc = encoding.encode(image[c], "motion45", 5)
        assert np.array_equal(b.reshape(3, -1)[c], bc) and np.array_equal(w.reshape(3, -1)[c], wc)


def test_reflect_padding_does_not_repeat_the_edge():
    image = np.arange(5.0).reshape(1, 5).repeat(5, axis=0)
    out = encoding.conv2d(image, [[0, 0, 0], [1, 0, 0], [0, 0, 0]], "reflect")
    assert out[0, 0] == image[0, 1]
