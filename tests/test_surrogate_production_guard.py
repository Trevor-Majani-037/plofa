"""The shipped surrogate must never be overwritten by a collection run.

WHY THIS EXISTS
---------------
On 2026-12-15 a corpus collection was resumed without ``--out``, so it took the
argparse default ``brains/surrogate.json`` and refitted the SHIPPED table on the
new 20-match corpus.  Nothing failed, nothing warned: the run reported
"Saved surrogate to brains/surrogate.json" as an ordinary success line, and the
production file was 0.8 MB instead of 0.2 MB on the next ``git status``.

The repo's non-negotiable is "never write into ``brains/`` until a real-match
gate has passed".  That rule was broken by a default value, not by a decision,
which is the only kind of breakage a later reader cannot see coming.

These tests pin the guard:
  * the shipped path is refused;
  * a candidate path is allowed;
  * ``PLOFA_BRAIN_DIR`` is honoured, so an experiment pointed at its own
    directory still works;
  * only ``surrogate*`` files are guarded (corpora and reports live in
    ``brains/`` too and are not promotion targets);
  * ``collect_from_matches`` refuses before it saves, not after.
"""
from __future__ import annotations

import os

import pytest

import surrogate_collect as sc


def test_the_shipped_surrogate_is_recognised(monkeypatch):
    monkeypatch.delenv("PLOFA_BRAIN_DIR", raising=False)
    assert sc._is_production_surrogate("brains/surrogate.json") is True
    assert sc._is_production_surrogate(
        os.path.join("brains", "surrogate_pos_v8_situational.json")) is True


def test_a_candidate_path_is_allowed(monkeypatch):
    monkeypatch.delenv("PLOFA_BRAIN_DIR", raising=False)
    assert sc._is_production_surrogate(
        "brains_v9/surrogate_pos_v9_situational.json") is False
    assert sc._is_production_surrogate(
        "brains_trainer/surrogate_pos_v9_situational.json") is False


def test_only_surrogate_files_are_guarded(monkeypatch):
    """A corpus or a report under brains/ is not a promotion target."""
    monkeypatch.delenv("PLOFA_BRAIN_DIR", raising=False)
    assert sc._is_production_surrogate("brains/corpus.json") is False
    assert sc._is_production_surrogate("brains/_manifest_all.json") is False
    assert sc._is_production_surrogate("") is False


def test_brain_dir_moves_the_guard(monkeypatch):
    monkeypatch.setenv("PLOFA_BRAIN_DIR", "brains_v9")
    assert sc._is_production_surrogate("brains/surrogate.json") is False
    assert sc._is_production_surrogate("brains_v9/surrogate.json") is True


def test_absolute_path_is_handled(monkeypatch, tmp_path):
    monkeypatch.delenv("PLOFA_BRAIN_DIR", raising=False)
    prod = os.path.abspath("brains/surrogate.json")
    assert sc._is_production_surrogate(prod) is True


def test_build_refuses_before_it_saves(monkeypatch, tmp_path):
    """The refusal has to happen BEFORE the write, not after it."""
    monkeypatch.delenv("PLOFA_BRAIN_DIR", raising=False)
    saved = []
    real_save = sc.FitnessSurrogate.save

    def _spy(self, path):
        saved.append(path)
        return real_save(self, path)

    monkeypatch.setattr(sc.FitnessSurrogate, "save", _spy)

    # Zero matches still fits an (empty) table and tries to save it.
    with pytest.raises(ValueError, match="refusing to overwrite"):
        sc.build_surrogate(n_matches=0, seed=0, verbose=False,
                           save_path="brains/surrogate.json")
    assert saved == [], "the guard ran after the file was already written"


def test_build_still_saves_a_candidate(monkeypatch, tmp_path):
    monkeypatch.delenv("PLOFA_BRAIN_DIR", raising=False)
    target = tmp_path / "surrogate_candidate.json"
    sc.build_surrogate(n_matches=0, seed=0, verbose=False,
                       save_path=str(target))
    assert target.exists()
