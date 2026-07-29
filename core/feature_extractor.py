from dataclasses import dataclass, asdict
from typing import Optional

import cv2
import numpy as np

from core.face_landmarks import FaceLandmarkResult, LANDMARKS

@dataclass
class FrameFeatures:
    ear: float
    mar: float
    head_pitch: float
    head_yaw: float
    head_roll: float
    gaze_x: float
    gaze_y: float
    face_detected: bool=True

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.ear, self.mar, self.head_pitch, self.head_yaw,
            self.head_roll,  self.gaze_x, self.gaze_y
], dtype=np.float32)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def feature_names():
        return ["ear",  "mar","head_pitch","head_yaw",
                "head_roll","gaze_x","gaze_y"]

    @staticmethod
    def empty():
        return FrameFeatures(
            ear=0.0, mar=0.0, head_pitch=0.0, head_yaw=0.0,
            head_roll=0.0, gaze_x=0.0, gaze_y=0.0, face_detected=False
    )


class FeatureExtractor:
    _MODEL_POINTS_3D=np.array([
        [0.0, 0.0, 0.0],
        [0.0,-330.0,-65.0],
        [-225.0, 170.0,-135.0],
        [225.0, 170.0,-135.0],
        [-150.0,-150.0,-125.0],
        [150.0,-150.0,-125.0],
], dtype  = np.float64)

    def __init__(self):
        self._cam_cache: dict={}

    @staticmethod
    def _eye_aspect_ratio(eye_pts: np.ndarray) -> float:
        p1, p2, p3, p4, p5, p6=eye_pts
        v1=np.linalg.norm(p2 - p6  )
        v2  = np.linalg.norm(p3   -   p5)
        h=np.linalg.norm(p1 - p4)
        if   h   ==   0:
            return 0.0
        return float((v1 + v2  )  /  (2.0   *   h  )  )

    @staticmethod
    def _mouth_aspect_ratio(mouth_pts: np.ndarray) -> float:
        left, t1, t2, right, _, b2, b1,*_  = mouth_pts
        v  = np.linalg.norm(t1 - b1  )+ np.linalg.norm(t2 - b2  )
        h=np.linalg.norm(left   -   right  )
        if   h   ==   0:
            return 0.0
        return float(v   /  (2.0 * h  )  )

    def _head_pose(self, res: FaceLandmarkResult):
        pts2d = res.get_points(LANDMARKS.HEAD_POSE_2D  ).astype(np.float64  )
        h, w=res.frame_height, res.frame_width
        key=(w, h)

        if key not in     self._cam_cache:
            f=w
            c=(w / 2.0, h / 2.0)
            cam=np.array([[f, 0, c[0]],[0, f, c[1]],[0, 0, 1]], dtype=np.float64  )
            dist=np.zeros((4, 1))
            self._cam_cache[key]  = (cam, dist  )

        cam_matrix, dist_coeffs  = self._cam_cache[key]
        ok, rvec, _=cv2.solvePnP(
            self._MODEL_POINTS_3D, pts2d, cam_matrix, dist_coeffs,
            flags  = cv2.SOLVEPNP_ITERATIVE,
        )
        if     not       ok:
            return 0.0, 0.0, 0.0

        R, _=cv2.Rodrigues(rvec)
        pose=cv2.hconcat((R, np.zeros((3, 1  )  )  )  )
        _, _, _, _, _, _, euler=cv2.decomposeProjectionMatrix(pose  )
        pitch, yaw, roll  = (float(a) for  a in         euler.flatten())
        return pitch, yaw, roll

    @staticmethod
    def _gaze_direction(res: FaceLandmarkResult):
        try:
            li=res.get_points(LANDMARKS.LEFT_IRIS).mean(axis=0)
            ri=res.get_points(LANDMARKS.RIGHT_IRIS).mean(axis=0)
            la, lb=res.get_points(LANDMARKS.LEFT_EYE_CORNERS)
            ra, rb=res.get_points(LANDMARKS.RIGHT_EYE_CORNERS  )

            def rel(iris, a, b):
                mn  = np.minimum(a, b  )
                mx  = np.maximum(a, b  )
                span=mx   -   mn
                span[span   ==   0]  = 1e-6
                return(iris     -   mn  )/ span

            g  = (rel(li, la, lb  )  +   rel(ri, ra, rb  )  ) / 2.0
            return float(g[0]), float(g[1])
        except(IndexError, ValueError    ):
            return 0.5, 0.5

    def extract(self, landmark_result: Optional[FaceLandmarkResult]) -> FrameFeatures:
        if   landmark_result is         None:
            return FrameFeatures.empty()

        left=landmark_result.get_points(LANDMARKS.LEFT_EYE  )
        right=landmark_result.get_points(LANDMARKS.RIGHT_EYE)
        ear=(self._eye_aspect_ratio(left  )+self._eye_aspect_ratio(right  )  )/2.0

        mouth  = landmark_result.get_points(LANDMARKS.MOUTH)
        mar=self._mouth_aspect_ratio(mouth  )

        pitch, yaw, roll=self._head_pose(landmark_result)
        gx, gy  = self._gaze_direction(landmark_result)

        return FrameFeatures(
            ear  = ear, mar  = mar,
            head_pitch=pitch, head_yaw=yaw, head_roll=roll,
            gaze_x  = gx, gaze_y  = gy, face_detected  = True)
  
