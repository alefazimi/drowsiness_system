from __future__ import annotations

from collections import Counter, deque
from typing import Deque

from utils.config import CONFIG

class TemporalSmoother:
    def __init__(self, config=None) -> None:
        self._cfg = config or CONFIG.smoothing
        self._states = CONFIG.states
        self._hist: Deque[str] = deque(maxlen=self._cfg.window_size)
        self._stable = self._states.ALERT
        self._candidate=self._states.ALERT
        self._count = 0

    def update(self,raw: str) -> str:
        self._hist.append(raw)
        maj=self._majority()

        if maj == self._stable:
            self._candidate = maj
            self._count = 0
            return self._stable

        if maj == self._candidate:
            self._count += 1
        else:
            self._candidate = maj
            self._count=1

        if self._count >= self._cfg.min_state_persistence:
            self._stable =self._candidate
            self._count=0

        return self._stable

    def _majority(self) -> str:
        if  not self._hist:
            return self._states.ALERT
        c = Counter(self._hist)
        return c.most_common(1)[0][0]

    @property
    def current_state(self) -> str:
        return self._stable

    def reset(self) -> None:
        self._hist.clear()
        self._stable = self._states.ALERT
        self._candidate = self._states.ALERT
        self._count = 0
