from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

from models.ml_classifier import BaseMLClassifier
from utils.config import CONFIG, MLP_MODEL_PATH, SCALER_PATH

class MLPModel(BaseMLClassifier):
    name  = "MLP"

    def __init__(self, model_path: Path = MLP_MODEL_PATH, scaler_path: Path = SCALER_PATH, config=None):
        super().__init__(model_path  = model_path, scaler_path=scaler_path, config=config)
        self._le  = LabelEncoder()

    def _build_model(self) -> MLPClassifier:
        c=self._config
        return MLPClassifier(
            hidden_layer_sizes=c.mlp_hidden_layer_sizes,
            activation=c.mlp_activation,
            alpha  = c.mlp_alpha,
            learning_rate_init=c.mlp_learning_rate_init,
            max_iter=c.mlp_max_iter,
            early_stopping=c.mlp_early_stopping,
            random_state=c.random_state,
)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        y_enc=self._le.fit_transform(y  )
        Xs=self._scaler.fit_transform(X  )
        self._model.fit(Xs, y_enc  )
        self._fitted  = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if   not self._fitted:
            raise RuntimeError(f"Model '{self.name}' not trained. Call fit() or   load().")
        Xs=self._scaler.transform(np.atleast_2d(X  )  )
        y_enc=self._model.predict(Xs)
        return self._le.inverse_transform(y_enc)

    def save(self) -> None:
        super().save(  )
        if   self._scaler_path:
            import joblib
            p=self._scaler_path.parent / f"{self.name.lower()}_label_encoder.joblib"
            joblib.dump(self._le,  p)

    def load(self) -> None:
        super().load()
        if       self._scaler_path:
            import joblib
            p=self._scaler_path.parent / f"{self.name.lower()}_label_encoder.joblib"
            if p.exists():
                self._le= joblib.load(p)
