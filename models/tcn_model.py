from pathlib import Path

import numpy as np

from models.sequence_classifier import BaseSequenceClassifier
from models.nn.layers import GlobalAveragePool1D, Dense
from models.nn.tcn_block import TCNResidualBlock
from utils.config import CONFIG, TCN_MODEL_PATH, TCN_SCALER_PATH

class TCNClassifier(BaseSequenceClassifier):
    name = "TCN"

    def __init__(self,
        model_path: Path = TCN_MODEL_PATH,
        scaler_path: Path = TCN_SCALER_PATH,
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

        blocks=[]
        ch = n_features
        for i in range(cfg.tcn_num_blocks):
            d = 2 ** i
            blocks.append(TCNResidualBlock(ch, cfg.tcn_channels, cfg.tcn_kernel_size, d, rng))
            ch = cfg.tcn_channels

        net = list(blocks)
        net.append(GlobalAveragePool1D())
        net.append(Dense(cfg.tcn_channels, n_classes, rng))
        return net

    def _forward(self, net, X_batch: np.ndarray, training: bool) -> np.ndarray:
        out = X_batch
        for layer in net:
            out = layer.forward(out, training=training)
        return out

    def _backward(self, net, grad_logits: np.ndarray) -> None:
        grad = grad_logits
        for layer in reversed(net):
            grad = layer.backward(grad)
