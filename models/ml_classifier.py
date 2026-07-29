from abc import ABC, abstractmethod
from pathlib import Path
from time import perf_counter
from typing import Tuple

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.config import CONFIG

class BaseMLClassifier(ABC):
    name = "base"

    def __init__(self, model_path: Path, scaler_path: Path = None, config=None):
        self._config = config  or CONFIG.ml
        self._model_path = Path(model_path)
        self._scaler_path = Path(scaler_path) if scaler_path else None
        self._model = self._build_model()
        self._scaler = StandardScaler()
        self._fitted = False

    @abstractmethod
    def _build_model(self):
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        Xs = self._scaler.fit_transform(X)
        self._model.fit(Xs, y)
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"Model '{self.name}' not trained. Call fit() or load().")
        Xs = self._scaler.transform(np.atleast_2d(X))
        return self._model.predict(Xs)

    def predict_single(self, vec: np.ndarray) -> Tuple[str, float]:
        t0 = perf_counter()
        label = self.predict(vec.reshape(1, -1))[0]
        ms = (perf_counter() - t0) * 1000.0
        return label, ms

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, n_latency: int = 200) -> dict:
        preds=self.predict(X_test)
        rng = np.random.default_rng(CONFIG.ml.random_state)
        n = min(n_latency, len(X_test))
        idx = rng.choice(len(X_test), size=n, replace=False)

        lats = []
        for  i in idx:
            t0=perf_counter()
            self.predict(X_test[i].reshape(1, -1))
            lats.append((perf_counter() - t0) * 1000.0)

        return {
            "model_name": self.name,
            "accuracy": accuracy_score(y_test, preds),
            "classification_report": classification_report(y_test, preds, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
            "confusion_matrix_labels": sorted(np.unique(y_test).tolist()),
            "avg_latency_ms": float(np.mean(lats)),
            "std_latency_ms": float(np.std(lats)),
            "latency_samples_used": int(n),
        }

    def save(self) -> None:
        self._model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, self._model_path)
        if self._scaler_path:
            joblib.dump(self._scaler, self._scaler_path)

    def load(self) -> None:
        if not self._model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self._model_path}")
        self._model=joblib.load(self._model_path)
        if  self._scaler_path and self._scaler_path.exists():
            self._scaler=joblib.load(self._scaler_path)
        self._fitted = True

    @property
    def is_fitted(self) -> bool:
        return self._fitted
