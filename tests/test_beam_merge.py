"""Check scoring identity, token boundaries and order for coalescing paths."""

import math

import pytest

from occular._beam import _merge_beams


def test_merged_beams_preserve_order_and_acoustic_mass():
    first = ("", "abc", "", " ", -2.0)
    second = ("abc", "", "1", "1", -0.5)
    collision = ("abc", "", "", " ", -1.0)
    out = _merge_beams([first, second, collision])
    assert len(out) == 2
    assert out[0][:-1] == collision[:-1]
    assert out[0][-1] == pytest.approx(math.log(math.exp(-2) + math.exp(-1)))
    assert out[1] == second
