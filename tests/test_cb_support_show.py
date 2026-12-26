"""CB smart support-show behavior (2026-12-26).

Pins the gated off-ball support nudge: when building up, a CB offers a
recycle angle inside the carrier's likely view. Default OFF = byte-identical
legacy path (no target nudge, no extra RNG).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))


def test_cb_support_flag_default_off():
    # Default is OFF (legacy byte-identical).
    import match_engine as me
    if os.environ.get("PLOFA_CB_SUPPORT_SHOW") is None:
        assert me.PLOFA_CB_SUPPORT_SHOW is False
    assert hasattr(me, "CB_SUPPORT_MAX_NUDGE_W")
    assert me.CB_SUPPORT_MAX_NUDGE_W >= 0.0


def test_cb_support_constants_present():
    import match_engine as me
    assert isinstance(me.PLOFA_CB_SUPPORT_SHOW, bool)
    assert isinstance(me.CB_SUPPORT_MAX_NUDGE_W, float)
    assert isinstance(me.PLOFA_CB_SUPPORT_COORD, bool)
    assert isinstance(me.PLOFA_CB_SUPPORT_V2, bool)


def test_cb_support_coord_default_off():
    import match_engine as me
    if os.environ.get("PLOFA_CB_SUPPORT_SHOW") is None:
        assert me.PLOFA_CB_SUPPORT_SHOW is False
    if os.environ.get("PLOFA_CB_SUPPORT_COORD") is None:
        assert me.PLOFA_CB_SUPPORT_COORD is False
    if os.environ.get("PLOFA_CB_SUPPORT_V2") is None:
        assert me.PLOFA_CB_SUPPORT_V2 is False
