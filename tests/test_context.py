"""Context offset definitions must match the documented spec exactly."""

import pytest

from sleepcnn.constants import CONTEXT_RADII, context_offsets


def test_radii_exclude_target():
    assert CONTEXT_RADII == {"baseline": 0, "neighbors_only": 1,
                             "short": 3, "long": 5}


@pytest.mark.parametrize("setting,expected", [
    ("baseline", [0]),
    ("neighbors_only", [-1, 0, 1]),
    ("short", [-3, -2, -1, 0, 1, 2, 3]),
    ("long", [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]),
])
def test_bidirectional_offsets(setting, expected):
    off = context_offsets("bidirectional", setting)
    assert off == expected
    assert len(off) == 2 * CONTEXT_RADII[setting] + 1


@pytest.mark.parametrize("setting,expected", [
    ("baseline", [0]),
    ("neighbors_only", [-1, 0]),
    ("short", [-3, -2, -1, 0]),
    ("long", [-5, -4, -3, -2, -1, 0]),
])
def test_past_only_offsets(setting, expected):
    off = context_offsets("past_only", setting)
    assert off == expected
    assert off[-1] == 0            # target at window END
    assert len(off) == CONTEXT_RADII[setting] + 1


def test_unknown_keys_rejected():
    with pytest.raises(KeyError):
        context_offsets("future_only", "short")
    with pytest.raises(KeyError):
        context_offsets("past_only", "medium")
