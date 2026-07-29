import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Union

from core.feature_extractor import FrameFeatures
from core.temporal_buffer import TemporalBuffer, BlinkStats
from utils.config import CONFIG

class FrameLogger:
    _FIELDS = [
        "frame_index", "timestamp", "face_detected", "ear", "mar",
        "head_pitch", "head_yaw", "head_roll", "gaze_x", "gaze_y",
        "raw_label", "stable_label", "blink_count", "blink_rate_per_min",
        "consecutive_closed_frames",
    ]

    def __init__(self, path: Union[str, Path], fps: float = None):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fps = fps or CONFIG.buffer.fps_assumed
        self._f = open(self._path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=self._FIELDS)
        self._w.writeheader()
        self._idx = 0

    def log(self, features, raw, stable=None, blink_stats=None):
        row={
            "frame_index": self._idx,
            "timestamp": self._idx/self._fps,
            "face_detected": features.face_detected,
            "ear": features.ear,
            "mar": features.mar,
            "head_pitch": features.head_pitch,
            "head_yaw": features.head_yaw,
            "head_roll": features.head_roll,
            "gaze_x": features.gaze_x,
            "gaze_y": features.gaze_y,
            "raw_label": raw,
            "stable_label": stable if stable is not None else raw,
            "blink_count": blink_stats.blink_count if blink_stats else 0,
            "blink_rate_per_min": blink_stats.blink_rate_per_min if blink_stats else 0.0,
            "consecutive_closed_frames": blink_stats.consecutive_closed_frames if blink_stats else 0,
        }
        self._w.writerow(row)
        self._idx += 1

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class JSONLogger:
    def __init__(self, path: Union[str, Path], fps: float = None):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fps = fps or CONFIG.buffer.fps_assumed
        self._f = open(self._path, "w", encoding="utf-8")
        self._idx = 0

    def log(self, features, raw, stable=None, blink_stats=None):
        rec = {
            "frame_index": self._idx,
            "timestamp": self._idx / self._fps,
            "features": asdict(features),
            "raw_label": raw,
            "stable_label": stable if stable is not None else raw,
            "blink_count": blink_stats.blink_count if blink_stats else 0,
            "blink_rate_per_min": blink_stats.blink_rate_per_min if blink_stats else 0.0,
            "consecutive_closed_frames": blink_stats.consecutive_closed_frames if blink_stats else 0,
        }
        self._f.write(json.dumps(rec, default=str) + "\n")
        self._idx += 1

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()


def make_logger(path, fmt="csv", fps=None):
    fmt = fmt.lower().strip().lstrip(".")
    if fmt == "json":
        return JSONLogger(path, fps=fps)
    return FrameLogger(path, fps=fps)


class ComparisonLogger:
    def __init__(self, path: Union[str, Path], model_names: list, fps: float = None):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fps = fps or CONFIG.buffer.fps_assumed
        self._names = list(model_names)
        self._idx = 0

        base = [
            "frame_index", "timestamp", "face_detected", "ear", "mar",
            "head_pitch", "head_yaw", "head_roll", "gaze_x", "gaze_y",
            "blink_count", "blink_rate_per_min", "consecutive_closed_frames",
        ]
        extra = []
        for n in self._names:
            extra += [f"{n}_raw_label", f"{n}_stable_label", f"{n}_latency_ms"]
        self._fields=base + extra

        self._f = open(self._path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=self._fields)
        self._w.writeheader()

    def log(self, features, predictions, blink_stats=None):
        row = {
            "frame_index": self._idx,
            "timestamp": self._idx/self._fps,
            "face_detected": features.face_detected,
            "ear": features.ear,
            "mar": features.mar,
            "head_pitch": features.head_pitch,
            "head_yaw": features.head_yaw,
            "head_roll": features.head_roll,
            "gaze_x": features.gaze_x,
            "gaze_y": features.gaze_y,
            "blink_count": blink_stats.blink_count if blink_stats else 0,
            "blink_rate_per_min": blink_stats.blink_rate_per_min if blink_stats else 0.0,
            "consecutive_closed_frames": blink_stats.consecutive_closed_frames  if blink_stats else 0,
        }
        for n in self._names:
            r, s, l=predictions.get(n, (None, None, None))
            row[f"{n}_raw_label"] = r
            row[f"{n}_stable_label"] = s
            row[f"{n}_latency_ms"] = l

        self._w.writerow(row)
        self._idx += 1

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
