"""The perception proxy's `states`: off by default, armed for the next corpus.

WHY
---
`role_features._wing_block` reads `pe.states` for the defender-prediction
slots (marker approach speed / commitment) and the velocity WING features,
inside a try/except.  Live play passes `perception._PerceivedEngine`, which
for years exposed only `get_position` and `neural_states` - so 8 of the 19
WING slots were zero in BOTH the corpus and live play, and the shipped WING
brains never learned anything from them.

The fix must not feed real values to weights that never saw a gradient from
them, so it is armed by `PLOFA_PERCEIVED_STATES=1` for a future collection
(collect -> retrain -> gate).  This file pins both halves: the default stays
exactly the old behaviour, and the flag really does make the values reach
the role block.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_perceived_states.py -q
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception import _PerceivedEngine  # noqa: E402
from role_features import role_block  # noqa: E402


class _St:
    def __init__(self, vx, vy):
        self.velocity_x = vx
        self.velocity_y = vy


class _Eng:
    """A position engine: positions plus the spatial-state store."""

    def __init__(self):
        self.states = {"D1": _St(-8.0, 0.0), "D2": _St(-6.0, 2.0)}

    def get_position(self, name):
        return {"D1": (60.0, 34.0), "D2": (62.0, 30.0)}.get(name, (50.0, 34.0))


class _P:
    def __init__(self, name, position):
        self.name = name
        self.position = position
        self.dna = None


def _wing_block():
    carrier = _P("C", "LW")
    mates = [_P("M1", "CM"), _P("M2", "ST")]
    defs = [_P("D1", "CB"), _P("D2", "CDM"), _P("G", "GK")]
    pe = _PerceivedEngine(_Eng(), {}, 7)
    return role_block(carrier, 55.0, 34.0, mates, defs, pe, True)


def test_states_are_hidden_by_default(monkeypatch):
    monkeypatch.delenv("PLOFA_PERCEIVED_STATES", raising=False)
    pe = _PerceivedEngine(_Eng(), {}, 7)
    assert not hasattr(pe, "states"), (
        "the proxy must look exactly like the old one when disarmed")
    block = _wing_block()
    # slots 9,10 are the marker features; 13..18 the velocity features
    assert all(v == 0.0 for v in block[9:11] + block[13:19]), (
        "disarmed, the untrained WING slots must stay zero")


def test_the_flag_really_reaches_the_role_block(monkeypatch):
    monkeypatch.setenv("PLOFA_PERCEIVED_STATES", "1")
    pe = _PerceivedEngine(_Eng(), {}, 7)
    assert pe.states is pe._engine.states
    block = _wing_block()
    armed = block[9:11] + block[13:19]
    assert any(v != 0.0 for v in armed), (
        "armed, at least one of the 8 state-derived WING slots must move - "
        f"got {armed}")
