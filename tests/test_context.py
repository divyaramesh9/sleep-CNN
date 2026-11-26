"""Context offset definitions must match the documented spec exactly."""

import pytest


@pytest.mark.parametrize("setting,expected", [
    ("baseline", [0]),
    ("neighbors_only", [-1, 0, 1]),
    ("short", [-3, -2, -1, 0, 1, 2, 3]),
    ("long", [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]),
])
def test_bidirectional_offsets(nb, setting, expected):
    off = nb["context_offsets"]("bidirectional", setting)
    assert off == expected
    assert len(off) == 2 * nb["CONTEXT_RADII"][setting] + 1


@pytest.mark.parametrize("setting,expected", [
    ("baseline", [0]),
    ("neighbors_only", [-1, 0]),
    ("short", [-3, -2, -1, 0]),
    ("long", [-5, -4, -3, -2, -1, 0]),
])
def test_past_only_offsets(nb, setting, expected):
    off = nb["context_offsets"]("past_only", setting)
    assert off == expected
    assert off[-1] == 0            # target at window END
    assert len(off) == nb["CONTEXT_RADII"][setting] + 1


def test_radii_exclude_target(nb):
    assert nb["CONTEXT_RADII"] == {"baseline": 0, "neighbors_only": 1,
                                   "short": 3, "long": 5}


def test_unknown_keys_rejected(nb):
    with pytest.raises(KeyError):
        nb["context_offsets"]("future_only", "short")
    with pytest.raises(KeyError):
        nb["context_offsets"]("past_only", "medium")


def test_loader_module_offsets_agree(nb):
    # the kept loading module must define identical offsets
    from data_loading import context_offsets as dl_offsets
    for d in ("bidirectional", "past_only"):
        for s in nb["CONTEXT_RADII"]:
            assert dl_offsets(d, s) == nb["context_offsets"](d, s)
