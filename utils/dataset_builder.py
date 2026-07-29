from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from core.face_landmarks import FaceLandmarkExtractor
from core.feature_extractor import FeatureExtractor, FrameFeatures
from core.temporal_buffer import TemporalBuffer, BlinkStats
from models.rule_based import RuleBasedClassifier
from utils.config import CONFIG, OUTPUT_DIR
from utils.logger import make_logger

@dataclass
class Sample:
    features: np.ndarray
    label: str
    frame_index: int


class VideoDatasetBuilder:
    def __init__(self, video_path: Path | str):
        self._video_path = Path(video_path)
        if not self._video_path.exists():
            raise FileNotFoundError(f"Video not found: {self._video_path}\nput a video next to the project")

    def build(self,
        max_frames: int | None=None,
        show_progress: bool = True,
        log_path: Path | str | None = None,
        log_format: str = "csv",) -> list[Sample]:
        cap=cv2.VideoCapture(str(self._video_path))
        if not cap.isOpened():
            raise IOError(f"Could not open video: {self._video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total= min(total, max_frames)

        fps =cap.get(cv2.CAP_PROP_FPS) or CONFIG.buffer.fps_assumed
        samples = []
        logger = None
        if log_path:
            logger = make_logger(log_path, fmt=log_format, fps=fps)

        with  FaceLandmarkExtractor() as lm:
            feat = FeatureExtractor()
            buf = TemporalBuffer()
            rule = RuleBasedClassifier()
            idx = 0
            pbar=tqdm(total=total, disable=not show_progress, desc="extracting")

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if max_frames and idx >= max_frames:
                    break

                faces = lm.process(frame)
                face = faces[0] if faces else None
                f = feat.extract(face)
                buf.push(f)
                label = rule.predict(f, buf)

                samples.append(Sample(features=f.to_vector(), label=label, frame_index= idx))

                if logger:
                    bs=buf.blink_stats(fps=fps)
                    logger.log(f, label, stable=label, blink_stats=bs)

                idx += 1
                pbar.update(1)

            pbar.close()

        cap.release()
        if logger:
            logger.close()
        return samples

    @staticmethod
    def to_arrays(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray]:
        X = np.stack([s.features for s in samples])
        y = np.array([s.label for s in samples])
        return X, y

    @staticmethod
    def to_arrays_with_index(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.stack([s.features for s in samples])
        y=np.array([s.label for s in samples])
        fi = np.array([s.frame_index for s in samples])
        return X, y, fi
