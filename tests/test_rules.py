import numpy as np
import pytest

import synthetic as syn
from gestureflow.config import CLASSES
from gestureflow.landmarks import normalize_landmarks
from gestureflow.models.rules import RuleModel


@pytest.mark.parametrize("pose,expected", [
    (syn.one, "one"), (syn.peace, "peace"), (syn.rock, "rock"), (syn.ok, "ok"),
    (syn.fist, "other"), (syn.palm, "other"),
])
def test_rules_on_reference_poses(pose, expected):
    x = normalize_landmarks(pose())[None]
    assert CLASSES[RuleModel().predict(x)[0]] == expected


def test_inverted_peace_is_not_peace():
    x = normalize_landmarks(syn.hand({"index", "middle"}, spread=0.15, up=False))[None]
    assert CLASSES[RuleModel().predict(x)[0]] == "other"


def test_rules_output_is_probability():
    p = RuleModel().predict_proba(normalize_landmarks(np.stack([syn.one(), syn.fist()])))
    assert p.shape == (2, 5) and np.allclose(p.sum(1), 1)
