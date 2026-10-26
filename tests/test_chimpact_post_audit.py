"""Focused follow-up logic; no full audit or model execution."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("post_audit", Path(__file__).resolve().parents[1] / "scripts/chimpact_post_audit.py")
post = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(post)


@pytest.mark.parametrize("positives,sessions,phase,expected", [
    (0, 0, "train", "NOT_LEARNABLE_FROM_TRAIN"),
    (0, 0, "val", "NOT_EVALUABLE_IN_VALIDATION"),
    (0, 0, "test", "NOT_EVALUABLE_IN_TEST"),
    (1, 1, "train", "VERY_LIMITED"),
    (45, 1, "test", "VERY_LIMITED"),
    (40, 2, "val", "LIMITED"),
    (100, 3, "train", "ADEQUATE"),
    (10000, 1, "train", "VERY_LIMITED"),
])
def test_feasibility_explicit_boundaries(positives, sessions, phase, expected):
    assert post.feasibility(positives, sessions, phase) == expected


def test_output_never_escapes_new_followup_folder():
    with pytest.raises(ValueError, match="outside"):
        post.write_csv("../forbidden.csv", [], [])


def test_grouped_search_is_deterministic_and_session_scoped(tmp_path, monkeypatch):
    monkeypatch.setattr(post, "OUT", tmp_path)
    data = {f"session{i}_clip_0_1000": {"session": f"session{i}", "instances": 100,
            "positives": np.full(23, 50), "split": "train" if i < 4 else ("val" if i == 4 else "test")}
            for i in range(6)}
    assignment, search = post.search_grouped(data, trials=1000)
    repeated, _ = post.search_grouped(data, trials=1000)
    assert assignment == repeated
    assert set(assignment) == {r["session"] for r in data.values()}
    assert set(assignment.values()) == {"train", "val", "test"}
    assert search["objective"]["missing_train_classes"] == 0
    assert search["seed"] == 42
