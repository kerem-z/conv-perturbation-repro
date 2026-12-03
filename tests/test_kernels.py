from fractions import Fraction

import pytest

from convverify import kernels


@pytest.mark.parametrize("family", kernels.FAMILIES)
@pytest.mark.parametrize("s", kernels.SIZES)
def test_entries_sum_to_one_for_every_strength(family, s):
    for z in (Fraction(0), Fraction(1, 3), Fraction(1)):
        assert sum(map(sum, kernels.at_strength(family, s, z))) == 1


def test_examples_printed_in_the_paper():
    q, t = Fraction(-1, 4), Fraction(1, 3)
    assert kernels.target("sharpen", 3) == [[0, q, 0], [q, 2, q], [0, q, 0]]
    assert kernels.target("motion45", 3) == [[0, 0, t], [0, t, 0], [t, 0, 0]]


def test_zero_degrees_is_the_centre_column():
    t = Fraction(1, 3)
    assert kernels.target("motion0", 3) == [[0, t, 0]] * 3
    assert kernels.target("motion90", 3) == [[0, 0, 0], [t, t, t], [0, 0, 0]]


@pytest.mark.parametrize("s, negatives", [(3, 4), (5, 12), (7, 24), (9, 40)])
def test_sharpen_is_a_diamond(s, negatives):
    assert sum(v < 0 for row in kernels.target("sharpen", s) for v in row) == negatives


def test_written_sharpen_rule_differs_from_the_drawing():
    for s in (5, 7, 9):
        assert kernels.target("sharpen_rule", s) != kernels.target("sharpen", s)
