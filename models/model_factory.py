from typing import Dict, Type, Union

from models.ml_classifier import BaseMLClassifier
from models.sequence_classifier import BaseSequenceClassifier
from models.svm_model import SVMClassifier
from models.random_forest_model import RandomForestModel
from models.mlp_model import MLPModel
from models.cnn_model import CNNClassifier
from models.lstm_model import LSTMClassifier
from models.tcn_model import TCNClassifier

PER_FRAME = {
    "svm": SVMClassifier,
    "random_forest": RandomForestModel,
    "rf": RandomForestModel,
    "mlp": MLPModel,
}

SEQ={
    "cnn": CNNClassifier,
    "lstm": LSTMClassifier,
    "tcn": TCNClassifier,
}

ALL  = {**PER_FRAME,**SEQ}


def create_model(name: str,**kwargs) -> Union[BaseMLClassifier, BaseSequenceClassifier]:
    key  = name.strip().lower()
    if key not in   ALL:
        raise  ValueError(f"Unknown model '{name}'. Available: {', '.join(sorted(ALL))}")
    return ALL[key](**kwargs  )


def is_sequence_model(name: str) -> bool:
    return name.strip().lower() in   SEQ


def available_models() -> list:
    return list(dict.fromkeys(["svm","random_forest", "mlp", "cnn", "lstm","tcn"]))


def available_per_frame() -> list:
    return list(dict.fromkeys(["svm", "random_forest", "mlp"]))


def available_sequence() -> list:
    return list(dict.fromkeys(["cnn",  "lstm", "tcn"]))
