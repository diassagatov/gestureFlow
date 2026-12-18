"""Classical ML models on landmark features (scikit-learn / LightGBM)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..landmarks import full_features
from .base import GestureModel


def make_estimator(kind: str, **params):
    if kind == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(**{"n_neighbors": 7, "weights": "distance", **params}))
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(**{"C": 1.0, "max_iter": 3000, **params}))
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(**{"C": 10.0, "gamma": "scale", "probability": True, **params}))
    if kind == "rf":
        return RandomForestClassifier(**{"n_estimators": 300, "n_jobs": -1, "random_state": 0, **params})
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**{"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31,
                                 "random_state": 0, "verbose": -1, "n_jobs": -1, **params})
    raise ValueError(kind)


NAMES = {"knn": "k-NN", "logreg": "Logistic Regression", "svm": "SVM (RBF)",
         "rf": "Random Forest", "lgbm": "LightGBM"}


class SklearnModel(GestureModel):
    family = "classic"

    def __init__(self, kind: str, features: str = "full", **params):
        self.kind = kind
        self.features = features
        self.params = params
        self.est = make_estimator(kind, **params)
        self.name = f"{NAMES[kind]} [{features}]"

    def _feat(self, X):
        X = np.asarray(X, dtype=np.float32)
        return full_features(X) if self.features == "full" else X

    def fit(self, X, y, X_val=None, y_val=None):
        self.est.fit(self._feat(X), y)
        self.single_thread()
        return self

    def single_thread(self):
        """Real-time inference is batch=1; thread-pool start-up costs more than it saves."""
        est = self.est
        if hasattr(est, "n_jobs"):
            est.set_params(n_jobs=1)
        return self

    def predict_proba(self, X):
        p = self.est.predict_proba(self._feat(X))
        out = np.zeros((len(p), 5), dtype=np.float32)
        out[:, self.est.classes_] = p
        return out
