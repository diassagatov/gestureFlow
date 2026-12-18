import numpy as np
import pytest

import synthetic as syn
from gestureflow.landmarks import engineered_features, full_features, normalize_landmarks, to_pixel_space


def test_output_shape_single_and_batch():
    p = syn.one()
    assert normalize_landmarks(p).shape == (42,)
    assert normalize_landmarks(p.reshape(-1)).shape == (42,)
    assert normalize_landmarks(np.stack([p, p])).shape == (2, 42)


def test_wrist_is_origin_and_palm_scale_is_one():
    x = normalize_landmarks(syn.peace() * 3 + 7).reshape(21, 2)
    assert np.allclose(x[0], 0)
    assert np.isclose(np.linalg.norm(x[[5, 9, 13, 17]], axis=1).max(), 1.0)


@pytest.mark.parametrize("shift,scale", [((100, 50), 1.0), ((0, 0), 4.0), ((-30, 300), 0.2)])
def test_translation_and_scale_invariance(shift, scale):
    p = syn.rock()
    a = normalize_landmarks(p)
    b = normalize_landmarks(p * scale + np.array(shift, np.float32))
    assert np.allclose(a, b, atol=1e-3)  # float32 rounding after a large shift


def test_mirrored_hand_maps_to_same_vector():
    p = syn.ok()
    mirrored = p * np.array([-1, 1], np.float32)
    assert np.allclose(normalize_landmarks(p), normalize_landmarks(mirrored), atol=1e-5)


def test_orientation_is_kept():
    up, down = syn.hand({"index", "middle"}, spread=0.15), syn.hand({"index", "middle"}, spread=0.15, up=False)
    assert not np.allclose(normalize_landmarks(up), normalize_landmarks(down), atol=1e-2)


def test_chirality_can_be_disabled():
    p = syn.ok()
    m = p * np.array([-1, 1], np.float32)
    assert not np.allclose(normalize_landmarks(p, canonical_chirality=False),
                           normalize_landmarks(m, canonical_chirality=False))


def test_pixel_space_restores_aspect():
    p = syn.palm() + 5
    W, H = 1920.0, 1080.0
    p01 = p / np.array([W, H], np.float32)
    assert np.allclose(to_pixel_space(p01, W, H)[0], p, atol=1e-4)


def test_engineered_feature_dims_and_finiteness():
    X = normalize_landmarks(np.stack([syn.one(), syn.peace(), syn.ok(), syn.rock(), syn.fist()]))
    assert engineered_features(X).shape == (5, 40)
    assert full_features(X).shape == (5, 82)
    assert np.isfinite(full_features(X)).all()


def test_degenerate_hand_does_not_crash():
    assert np.isfinite(normalize_landmarks(np.zeros((21, 2)))).all()
