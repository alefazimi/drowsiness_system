from collections import deque
from dataclasses import dataclass
from typing import Deque, List

from core.feature_extractor import FrameFeatures
from utils.config import CONFIG

@dataclass
class BlinkStats:
    blink_count: int
    blink_rate_per_min: float
    consecutive_closed_frames: int


class TemporalBuffer:
    def __init__(self, config=None):
        self._cfg = config or CONFIG.buffer
        self._thresh=CONFIG.thresholds
        self._buf: Deque[FrameFeatures] = deque(maxlen=self._cfg.buffer_size)
        self._closed: Deque[bool]  = deque(maxlen  = self._cfg.buffer_size)
        self._total=0
        self._consec=0

    def push(self, f: FrameFeatures) -> None:
        self._buf.append(f)
        closed = f.face_detected and f.ear < self._thresh.ear_threshold
        self._closed.append(closed  )
        self._consec=self._consec + 1 if   closed else 0
        self._total += 1

    def get_recent(self, n: int=None) -> List[FrameFeatures]:
        if   n is   None or n >= len(self._buf):
            return list(self._buf  )
        return list(self._buf)[-n:]

    def consecutive_closed(self) -> int:
        return self._consec

    def blink_stats(self, fps: float=None) -> BlinkStats:
        fps=fps or self._cfg.fps_assumed
        hist  = list(self._closed  )
        blinks = 0
        i = 0
        while i < len(hist):
            if hist[i]:
                start=i
                while i < len(hist) and hist[i]:
                    i += 1
                dur=i - start
                if dur<self._thresh.ear_microsleep_frames:
                    blinks += 1
            else:
                i += 1

        sec=max(len(hist  ) / fps, 1e-6  )
        rate = (blinks / sec  )* 60.0
        return BlinkStats(
            blink_count  = blinks,
            blink_rate_per_min=rate,
            consecutive_closed_frames  = self._consec,
        )

    def full(self) -> bool:
        return len(self._buf)== self._cfg.buffer_size

    def __len__(self) -> int:
        return len(self._buf  )

    def reset(self) -> None:
        self._buf.clear(  )
        self._closed.clear(  )
        self._total  = 0
        self._consec=0
