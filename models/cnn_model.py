from pathlib import Path

import numpy as np

from models.sequence_classifier import BaseSequenceClassifier
from models.nn.layers import CausalConv1D, ReLU, GlobalAveragePool1D, Dense
from utils.config import CONFIG, CNN_MODEL_PATH, CNN_SCALER_PATH

class CNNClassifier(BaseSequenceClassifier):
    name = "CNN"

    def __init__(self,
        model_path: Path = CNN_MODEL_PATH,
        scaler_path: Path = CNN_SCALER_PATH,
        window_size: int = None,
        config=None,):
        super().__init__(
            model_path=model_path,
            scaler_path=scaler_path,
            window_size=window_size,
            config=config or CONFIG.sequence,
        )

    def _build_network(self, n_features: int, n_classes: int):
        cfg=self._config
        rng = np.random.default_rng(CONFIG.ml.random_state)

        return [
            CausalConv1D(n_features, cfg.cnn_channels_1, cfg.cnn_kernel_size, 1, rng),
            ReLU(),
            CausalConv1D(cfg.cnn_channels_1, cfg.cnn_channels_2, cfg.cnn_kernel_size, 1, rng),
            ReLU(),
            GlobalAveragePool1D(),
            Dense(cfg.cnn_channels_2, n_classes, rng),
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
