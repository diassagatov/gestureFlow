import numpy as np
import pytest

import synthetic as syn
from gestureflow.config import CLASSES
from gestureflow.evaluate import evaluate, trigger_metrics
from gestureflow.landmarks import normalize_landmarks
from gestureflow.models.base import GestureModel, load_model, one_hot
from gestureflow.models.classic import SklearnModel
from gestureflow.models.mlp import MLPModel

OTHER = CLASSES.index("other")


def toy_data(n_per=40, seed=0):
    rng = np.random.default_rng(seed)
    poses = {"one": syn.one, "peace": syn.peace, "ok": syn.ok, "rock": syn.rock, "other": syn.fist}
    X, y = [], []
    for c, f in poses.items():
        base = f()
        for _ in range(n_per):
            X.append(base + rng.normal(0, 0.03, base.shape))
            y.append(CLASSES.index(c))
    return normalize_landmarks(np.stack(X)), np.array(y)


class Fixed(GestureModel):
    def __init__(self, pred):
        self.pred = np.asarray(pred)

    def predict_proba(self, X):
        return one_hot(self.pred[: len(X)])


def test_trigger_metrics_known_values():
    y = np.array([0, 1, OTHER, OTHER, OTHER, OTHER])
    proba = one_hot(np.array([0, 2, OTHER, 0, OTHER, OTHER]))
    ftr, rec = trigger_metrics(y, proba)
    assert ftr == pytest.approx(0.25) and rec == pytest.approx(0.5)


def test_threshold_turns_unsure_predictions_into_other():
    y = np.array([0, OTHER])
    proba = np.array([[0.6, 0.1, 0.1, 0.1, 0.1], [0.7, 0, 0, 0, 0.3]])
    assert trigger_metrics(y, proba, threshold=0.8) == (0.0, 0.0)
    assert trigger_metrics(y, proba, threshold=0.0) == (1.0, 1.0)


def test_evaluate_perfect_model():
    y = np.array([0, 1, 2, 3, 4] * 4)
    res = evaluate(Fixed(y), np.zeros((len(y), 42)), y, "fixed", "test")
    assert res.accuracy == 1 and res.macro_f1 == 1 and res.ftr == 0
    assert np.trace(np.array(res.confusion)) == len(y)


@pytest.mark.parametrize("kind", ["knn", "logreg", "svm", "rf", "lgbm"])
@pytest.mark.parametrize("features", ["raw", "full"])
def test_classic_models_learn_toy_data(kind, features, tmp_path):
    X, y = toy_data()
    m = SklearnModel(kind, features).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(X), 5) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert (p.argmax(1) == y).mean() > 0.95
    m.save(tmp_path / "m.pkl")
    assert np.allclose(load_model(tmp_path / "m.pkl").predict_proba(X), p)


def test_mlp_overfits_tiny_set_and_numpy_matches_torch(tmp_path):
    import torch

    X, y = toy_data(10)
    m = MLPModel(hidden=(64,), epochs=150, augment=False, dropout=0.0, lr=5e-3).fit(X, y)
    assert (m.predict(X) == y).mean() == 1.0
    # NumPy inference equals the same network evaluated in torch
    from gestureflow.models.mlp import _engineered_torch
    h = (_engineered_torch(torch.tensor(X)) - torch.tensor(m.mean)) / torch.tensor(m.std)
    for i, (W, b) in enumerate(m.layers):
        h = h @ torch.tensor(W) + torch.tensor(b)
        if i < len(m.layers) - 1:
            h = torch.relu(h)
    assert np.allclose(torch.softmax(h, 1).numpy(), m.predict_proba(X), atol=1e-5)
    m.save(tmp_path / "mlp.pkl")
    assert np.allclose(load_model(tmp_path / "mlp.pkl").predict_proba(X), m.predict_proba(X))
