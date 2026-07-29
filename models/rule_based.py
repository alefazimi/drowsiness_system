from __future__ import annotations

from core.feature_extractor import FrameFeatures
from core.temporal_buffer import TemporalBuffer
from utils.config import CONFIG

class RuleBasedClassifier:
    def __init__(self, config=None) -> None:
        self._t=config or   CONFIG.thresholds
        self._s=CONFIG.states
        self._yawn=0
        self._distract = 0

    def predict(self, f: FrameFeatures, buf: TemporalBuffer) -> str:
        if  not   f.face_detected:
            self._yawn = 0
            self._distract  = 0
            return self._s.FNV

        cc  = buf.consecutive_closed()

        if cc >= self._t.ear_microsleep_frames:
            return self._s.MICROSLEEP
        if cc >= self._t.ear_drowsy_frames:
            return self._s.DROWSY

        if f.mar >=   self._t.mar_yawn_threshold:
            self._yawn += 1
        else:
            self._yawn = 0

        if  self._yawn >= self._t.yawn_consec_frames:
            return self._s.DROWSY

        head_bad = (
            abs(f.head_yaw) >= self._t.head_yaw_distraction_deg
            or     abs(f.head_pitch  )>= self._t.head_pitch_distraction_deg
        )
        gaze_bad = abs(f.gaze_x - 0.5)>= self._t.gaze_off_center_threshold

        if head_bad or   gaze_bad:
            self._distract += 1
        else:
            self._distract = 0

        if self._distract >= self._t.distraction_consec_frames:
            return self._s.DISTRACTED

        return self._s.ALERT

    def reset(self) -> None:
        self._yawn  = 0
        self._distract = 0
