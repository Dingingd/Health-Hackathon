from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "mediapipe is required for landmark extraction. Install it with `pip install mediapipe`."
    ) from exc


@dataclass
class FrameLandmarks:
    timestamp: float
    left_wrist: np.ndarray | None
    right_wrist: np.ndarray | None
    left_shoulder: np.ndarray | None
    right_shoulder: np.ndarray | None
    visibility_ok: bool


class PoseTracker:
    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmark_ids = mp.solutions.pose.PoseLandmark

    def process_frame(self, frame_bgr: np.ndarray, timestamp: float) -> FrameLandmarks:
        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._pose.process(frame_rgb)

        if not result.pose_landmarks:
            return FrameLandmarks(timestamp, None, None, None, None, False)

        landmarks = result.pose_landmarks.landmark

        left_wrist = self._extract_point(landmarks, self._landmark_ids.LEFT_WRIST, width, height)
        right_wrist = self._extract_point(landmarks, self._landmark_ids.RIGHT_WRIST, width, height)
        left_shoulder = self._extract_point(landmarks, self._landmark_ids.LEFT_SHOULDER, width, height)
        right_shoulder = self._extract_point(landmarks, self._landmark_ids.RIGHT_SHOULDER, width, height)

        visibility_ok = all(point is not None for point in (left_wrist, right_wrist, left_shoulder, right_shoulder))
        return FrameLandmarks(
            timestamp=timestamp,
            left_wrist=left_wrist,
            right_wrist=right_wrist,
            left_shoulder=left_shoulder,
            right_shoulder=right_shoulder,
            visibility_ok=visibility_ok,
        )

    def _extract_point(self, landmarks, landmark_id, width: int, height: int) -> np.ndarray | None:
        landmark = landmarks[landmark_id]
        if landmark.visibility < 0.4:
            return None
        return np.array([landmark.x * width, landmark.y * height], dtype=np.float32)

    def close(self) -> None:
        self._pose.close()
