from pathlib import Path

import numpy as np

from models.sequence_classifier import BaseSequenceClassifier
from models.nn.layers import LSTMLayer, LastTimestep, Dense
from utils.config import CONFIG, LSTM_MODEL_PATH, LSTM_SCALER_PATH

class LSTMClassifier(BaseSequenceClassifier):
    name = "LSTM"

    def __init__(self,
        model_path: Path = LSTM_MODEL_PATH,
        scaler_path: Path = LSTM_SCALER_PATH,
        window_size: int = None,
        config=None,):
        super().__init__(
            model_path=model_path,
            scaler_path=scaler_path,
            window_size=window_size,
            config=config or CONFIG.sequence,
        )

    def _build_network(self, n_features: int, n_classes: int):
        cfg = self._config
        rng = np.random.default_rng(CONFIG.ml.random_state)

        return [
            LSTMLayer(n_features, cfg.lstm_hidden_size, rng),
            LastTimestep(),
            Dense(cfg.lstm_hidden_size, n_classes, rng),
        ]

    def _forward(self, net, X_batch: np.ndarray, training: bool) -> np.ndarray:
        out = X_batch
        for layer in net:
            out = layer.forward(out, training=training)
        return out

    def _backward(self, net, grad_logits: np.ndarray) -> None:
        grad = grad_logits
        for layer in reversed(net):
            grad = layer.backward(grad)
