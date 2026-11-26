"""Canonical constants for the sleep staging data pipeline.

Single source of truth for label mapping, context definitions, and
sentinel values. The preprocessing config file records the same values;
``config.py`` validates that the file does not contradict this module.
"""

CONFIG_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Label mapping (Rechtschaffen & Kales -> 5 stages, stages 3 and 4 merged)
# ---------------------------------------------------------------------------
LABEL_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,  # merged into N3
    "Sleep stage R": 4,
}

STAGE_NAMES = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
NUM_STAGES = 5

# Annotations that never produce a supervised target.
EXCLUDED_ANNOTATIONS = {
    "Movement time": "movement",
    "Sleep stage ?": "unscored",
}

# Sentinel label codes used inside per-epoch label arrays during processing.
LABEL_NONE = -1  # epoch has no usable supervised label (any reason)

# Epoch-level stability / transition metadata (evaluation only).
STABILITY_STABLE = 0
STABILITY_TRANSITION = 1
STABILITY_INDETERMINATE = 2
STABILITY_NAMES = {
    STABILITY_STABLE: "stable",
    STABILITY_TRANSITION: "transition_adjacent",
    STABILITY_INDETERMINATE: "indeterminate",
}

# Labels that count as "asleep" for wake trimming.
SLEEP_LABELS = {1, 2, 3, 4}

# ---------------------------------------------------------------------------
# Context definitions. The radius excludes the target epoch itself.
# These are bounded windows: no hidden state may carry context across windows.
# ---------------------------------------------------------------------------
CONTEXT_SETTINGS = ("baseline", "neighbors_only", "short", "long")
CONTEXT_RADII = {
    "baseline": 0,
    "neighbors_only": 1,
    "short": 3,
    "long": 5,
}

CONTEXT_DIRECTIONS = ("bidirectional", "past_only")


def context_offsets(direction: str, setting: str):
    """Return the exact epoch offsets for a context configuration.

    The offset 0 is always the target epoch. Neighbor identity is defined by
    *original* temporal adjacency (consecutive original epoch indices), so an
    excluded epoch makes its former neighbours non-adjacent.

    bidirectional : target at window centre; radius r gives offsets [-r, ..., +r]
    past_only     : target at window end;    radius r gives offsets [-r, ..., 0]

    Examples
    --------
    bidirectional / short -> [-3,-2,-1,0,1,2,3]   (7 epochs)
    past_only     / long  -> [-5,-4,-3,-2,-1,0]   (6 epochs)
    """
    if setting not in CONTEXT_RADII:
        raise KeyError(f"unknown context setting {setting!r}")
    if direction not in CONTEXT_DIRECTIONS:
        raise KeyError(f"unknown context direction {direction!r}")
    r = CONTEXT_RADII[setting]
    if direction == "bidirectional":
        return list(range(-r, r + 1))
    return list(range(-r, 1))
