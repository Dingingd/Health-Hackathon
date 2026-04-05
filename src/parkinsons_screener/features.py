from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from parkinsons_screener.landmarks import FrameLandmarks


@dataclass
class MotionSeries:
    timestamps: np.ndarray
    left_disp: np.ndarray
    right_disp: np.ndarray
    center_disp: np.ndarray
    visibility_ratio: float


@dataclass
class MotionFeatures:
    left_jitter: float
    right_jitter: float
    asymmetry_score: float
    average_speed: float
    smoothness_score: float
    dominant_frequency_hz: float
    duration_seconds: float
    visibility_ratio: float

    def to_dict(self) -> dict[str, float]:
        return {
            "left_jitter": float(self.left_jitter),
            "right_jitter": float(self.right_jitter),
            "asymmetry_score": float(self.asymmetry_score),
            "average_speed": float(self.average_speed),
            "smoothness_score": float(self.smoothness_score),
            "dominant_frequency_hz": float(self.dominant_frequency_hz),
            "duration_seconds": float(self.duration_seconds),
            "visibility_ratio": float(self.visibility_ratio),
        }


def build_motion_series(frames: list[FrameLandmarks]) -> MotionSeries:
    visible_frames = [frame for frame in frames if frame.visibility_ok]
    if len(visible_frames) < 5:
        raise ValueError("Not enough visible frames to extract motion features.")

    timestamps = np.array([frame.timestamp for frame in visible_frames], dtype=np.float32)

    left_relative = []
    right_relative = []
    for frame in visible_frames:
        shoulder_center = (frame.left_shoulder + frame.right_shoulder) / 2.0
        shoulder_width = np.linalg.norm(frame.left_shoulder - frame.right_shoulder)
        shoulder_width = max(float(shoulder_width), 1.0)
        left_relative.append((frame.left_wrist - shoulder_center) / shoulder_width)
        right_relative.append((frame.right_wrist - shoulder_center) / shoulder_width)

    left_relative = np.vstack(left_relative)
    right_relative = np.vstack(right_relative)

    left_disp = np.linalg.norm(left_relative - np.mean(left_relative, axis=0), axis=1)
    right_disp = np.linalg.norm(right_relative - np.mean(right_relative, axis=0), axis=1)
    center_disp = 0.5 * (left_disp + right_disp)

    return MotionSeries(
        timestamps=timestamps,
        left_disp=left_disp,
        right_disp=right_disp,
        center_disp=center_disp,
        visibility_ratio=len(visible_frames) / max(len(frames), 1),
    )


def extract_motion_features(series: MotionSeries) -> MotionFeatures:
    dt = np.diff(series.timestamps)
    dt = np.where(dt <= 1e-6, 1e-6, dt)
    disp_diff = np.diff(series.center_disp)
    speed = np.abs(disp_diff / dt)

    left_jitter = float(np.std(series.left_disp))
    right_jitter = float(np.std(series.right_disp))
    denom = max((left_jitter + right_jitter) / 2.0, 1e-6)
    asymmetry_score = float(abs(left_jitter - right_jitter) / denom)
    average_speed = float(np.mean(speed)) if len(speed) else 0.0

    accel = np.diff(speed) / np.where(dt[1:] <= 1e-6, 1e-6, dt[1:]) if len(speed) > 1 else np.array([0.0])
    smoothness_score = float(np.mean(np.abs(accel)))

    dominant_frequency_hz = _estimate_dominant_frequency(series.center_disp, series.timestamps)
    duration_seconds = float(series.timestamps[-1] - series.timestamps[0]) if len(series.timestamps) > 1 else 0.0

    return MotionFeatures(
        left_jitter=left_jitter,
        right_jitter=right_jitter,
        asymmetry_score=asymmetry_score,
        average_speed=average_speed,
        smoothness_score=smoothness_score,
        dominant_frequency_hz=dominant_frequency_hz,
        duration_seconds=duration_seconds,
        visibility_ratio=float(series.visibility_ratio),
    )


def _estimate_dominant_frequency(signal: np.ndarray, timestamps: np.ndarray) -> float:
    if len(signal) < 8:
        return 0.0

    dt = np.median(np.diff(timestamps))
    if dt <= 0:
        return 0.0

    centered = signal - np.mean(signal)
    spectrum = np.fft.rfft(centered)
    freqs = np.fft.rfftfreq(len(centered), d=float(dt))

    if len(freqs) < 2:
        return 0.0

    # Ignore the DC component and look for the strongest oscillation.
    magnitudes = np.abs(spectrum)
    magnitudes[0] = 0.0
    peak_index = int(np.argmax(magnitudes))
    return float(freqs[peak_index])
