from abc import ABC, abstractmethod
from pathlib import Path
from time import perf_counter
from typing import List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.config import CONFIG

class SequenceDatasetBuilder:
    @staticmethod
    def build_windows(X: np.ndarray,
        y: np.ndarray,
        window_size: int,
        stride: int = 1,
        frame_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(y)
        if n < window_size:
            return(
                np.empty((0, window_size, X.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=y.dtype),
            )

        if frame_indices is None:
            frame_indices = np.arange(n)

        runs=[]
        start = 0
        for i in range(1, n):
            if  frame_indices[i] != frame_indices[i - 1] + 1:
                runs.append((start, i))
                start = i
        runs.append((start, n))

        wins, labs = [], []
        for s, e in runs:
            if e - s < window_size:
                continue
            for w in range(s, e - window_size + 1, stride):
                wins.append(X[w:w + window_size])
                labs.append(y[w + window_size - 1])

        if not wins:
            return(
                np.empty((0, window_size, X.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=y.dtype),
            )

        return np.stack(wins).astype(np.float32), np.array(labs)


class BaseSequenceClassifier(ABC):
    name = "base_sequence"

    def __init__(self, model_path: Path, scaler_path: Path = None, window_size: int = None, config=None):
        self._config=config or CONFIG.sequence
        self._model_path = Path(model_path)
        self._scaler_path = Path(scaler_path) if  scaler_path else None
        self.window_size = window_size or self._config.window_size

        self._scaler = StandardScaler()
        self._fitted = False
        self._classes: Optional[np.ndarray] = None
        self._net=None

    @abstractmethod
    def _build_network(self, n_features: int, n_classes: int):
        raise NotImplementedError

    @abstractmethod
    def _forward(self, net, X_batch: np.ndarray, training: bool) -> np.ndarray:
        raise  NotImplementedError

    @abstractmethod
    def _backward(self, net, grad_logits: np.ndarray) -> None:
        raise NotImplementedError

    def _fit_scaler(self, X: np.ndarray) -> np.ndarray:
        n, w, f = X.shape
        flat = X.reshape(n * w, f)
        self._scaler.fit(flat)
        return self._scale(X)

    def _scale(self, X: np.ndarray) -> np.ndarray:
        n, w, f = X.shape
        flat = X.reshape(n * w, f)
        scaled = self._scaler.transform(flat)
        return scaled.reshape(n, w, f).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = None, batch_size: int = None,
            learning_rate: float = None, verbose: bool = True) -> None:
        from models.nn.layers import Adam, softmax_cross_entropy

        cfg = self._config
        epochs = epochs or cfg.epochs
        batch_size = batch_size  or cfg.batch_size
        lr = learning_rate or cfg.learning_rate

        self._classes = np.unique(y)
        mapping={l: i for i, l in enumerate(self._classes)}
        y_idx = np.array([mapping[l] for l in y], dtype=np.int64)

        Xs=self._fit_scaler(X)
        n_feat=X.shape[2]
        n_cls = len(self._classes)
        self._net = self._build_network(n_feat, n_cls)

        opt = Adam(lr)
        rng = np.random.default_rng(CONFIG.ml.random_state)
        n_samples = Xs.shape[0]

        for ep in range(epochs):
            perm = rng.permutation(n_samples)
            loss = 0.0
            nb = 0

            for  start in range(0, n_samples, batch_size):
                idx = perm[start:start + batch_size]
                xb=Xs[idx]
                yb = y_idx[idx]

                logits = self._forward(self._net, xb, training=True)
                l, glog = softmax_cross_entropy(logits, yb)
                self._backward(self._net, glog)

                params = []
                for layer in self._net:
                    params.extend(layer.params())
                opt.step(params)

                loss += l
                nb += 1

            if verbose and(ep == 0 or(ep + 1) % max(1, epochs // 10) == 0 or ep == epochs - 1):
                print(f"        [{self.name}] epoch {ep + 1}/{epochs} - loss: {loss / max(nb, 1):.4f}")

        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"Model '{self.name}' not trained. Call fit() or load() first.")
        if X.ndim == 2:
            X=X[np.newaxis, ...]

        Xs = self._scale(X)
        logits = self._forward(self._net, Xs, training=False)
        pred = np.argmax(logits, axis=1)
        return self._classes[pred]

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, n_latency: int = 200) -> dict:
        preds = self.predict(X_test)
        rng = np.random.default_rng(CONFIG.ml.random_state)
        n=min(n_latency, len(X_test))
        idx = rng.choice(len(X_test), size=n, replace=False)

        lats=[]
        for i in idx:
            t0 = perf_counter()
            self.predict(X_test[i])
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
        if not self._fitted:
            raise  RuntimeError(f"Cannot save '{self.name}': not trained.")

        self._model_path.parent.mkdir(parents=True, exist_ok=True)

        arrays = {}
        for li, layer in enumerate(self._net):
            for pi, (p, _) in enumerate(layer.params()):
                arrays[f"l{li}_p{pi}"] = p

        np.savez(
            self._model_path,
            label_classes=self._classes,
            window_size=np.array([self.window_size]),
            n_features=np.array([self._scaler.mean_.shape[0]]),
            **arrays,
        )

        if self._scaler_path:
            self._scaler_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                self._scaler_path,
                mean=self._scaler.mean_,
                scale=self._scaler.scale_,
                var=self._scaler.var_,
            )

    def load(self) -> None:
        mf = self._model_path
        if not mf.exists():
            mf = Path(str(self._model_path) + ".npz")
        if not mf.exists():
            raise FileNotFoundError(f"Model file not found: {self._model_path}")

        data=np.load(mf, allow_pickle=True)
        self._classes=data["label_classes"]
        self.window_size = int(data["window_size"][0])
        n_feat = int(data["n_features"][0])
        n_cls = len(self._classes)

        self._net = self._build_network(n_feat, n_cls)

        for li, layer in enumerate(self._net):
            for  pi, (p, _) in enumerate(layer.params()):
                k=f"l{li}_p{pi}"
                if k in data:
                    p[...] = data[k]

        if self._scaler_path:
            sf = self._scaler_path
            if  not sf.exists():
                sf = Path(str(self._scaler_path) + ".npz")
            if sf.exists():
                sd = np.load(sf)
                self._scaler.mean_ = sd["mean"]
                self._scaler.scale_=sd["scale"]
                self._scaler.var_ = sd["var"]
                self._scaler.n_features_in_ = len(self._scaler.mean_)

        self._fitted = True

    @property
    def is_fitted(self) -> bool:
        return self._fitted
