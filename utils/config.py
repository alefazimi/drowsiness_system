from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
OUT_DIR = BASE / "output"
OUTPUT_DIR = OUT_DIR

DEFAULT_VIDEO = BASE / "test_video.mp4"
SVM_PATH = MODELS_DIR / "svm_model.joblib"
RF_PATH = MODELS_DIR / "rf_model.joblib"
SCALER_PATH = MODELS_DIR / "feature_scaler.joblib"
MLP_PATH = MODELS_DIR / "mlp_model.joblib"
CNN_PATH = MODELS_DIR / "cnn_model.npz"
CNN_SCALER = MODELS_DIR / "cnn_scaler.npz"
LSTM_PATH = MODELS_DIR / "lstm_model.npz"
LSTM_SCALER = MODELS_DIR / "lstm_scaler.npz"
TCN_PATH = MODELS_DIR / "tcn_model.npz"
TCN_SCALER = MODELS_DIR / "tcn_scaler.npz"

SVM_MODEL_PATH = SVM_PATH
RF_MODEL_PATH = RF_PATH
MLP_MODEL_PATH = MLP_PATH
CNN_MODEL_PATH = CNN_PATH
LSTM_MODEL_PATH = LSTM_PATH
TCN_MODEL_PATH = TCN_PATH
CNN_SCALER_PATH = CNN_SCALER
LSTM_SCALER_PATH = LSTM_SCALER
TCN_SCALER_PATH = TCN_SCALER


@dataclass
class MediaPipeCfg:
    max_num_faces: int = 1
    refine_landmarks: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class Thresholds:
    ear_threshold: float = 0.21
    ear_microsleep_frames: int = 30
    ear_drowsy_frames: int = 15
    mar_yawn_threshold: float = 0.6
    yawn_consec_frames: int = 15
    blink_rate_window_sec: float = 60.0
    head_yaw_distraction_deg: float = 25.0
    head_pitch_distraction_deg: float = 20.0
    distraction_consec_frames: int = 10
    gaze_off_center_threshold: float = 0.35


@dataclass
class BufferCfg:
    buffer_size: int = 90
    fps_assumed: int = 30


@dataclass
class SmoothCfg:
    window_size: int = 9
    min_state_persistence: int = 5


@dataclass
class MLConfig:
    random_state: int = 42
    test_size: float = 0.2
    svm_kernel: str = "rbf"
    svm_C: float = 1.0
    svm_gamma: str = "scale"
    svm_class_weight: str = "balanced"
    rf_n_estimators: int = 200
    rf_max_depth: int = 12
    rf_class_weight: str = "balanced"
    mlp_hidden_layer_sizes: tuple = (64, 32)
    mlp_activation: str = "relu"
    mlp_alpha: float = 1e-4
    mlp_learning_rate_init: float = 1e-3
    mlp_max_iter: int = 500
    mlp_early_stopping: bool = True


@dataclass
class SeqConfig:
    window_size: int = 30
    train_stride: int = 3
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 1e-3
    cnn_channels_1: int = 16
    cnn_channels_2: int = 32
    cnn_kernel_size: int = 3
    lstm_hidden_size: int = 32
    tcn_channels: int = 16
    tcn_kernel_size: int = 3
    tcn_num_blocks: int = 4


@dataclass
class States:
    ALERT = "Alert"
    DROWSY = "Drowsy"
    MICROSLEEP = "Microsleep"
    DISTRACTED = "Distracted"
    FNV = "FNV"


@dataclass
class AppConfig:
    mediapipe: MediaPipeCfg = field(default_factory= MediaPipeCfg)
    thresholds: Thresholds = field(default_factory=Thresholds)
    buffer: BufferCfg = field(default_factory=BufferCfg)
    smoothing: SmoothCfg = field(default_factory=SmoothCfg)
    ml: MLConfig = field(default_factory=MLConfig)
    sequence: SeqConfig = field(default_factory=SeqConfig)
    states: States = field(default_factory= States)


CONFIG = AppConfig()
