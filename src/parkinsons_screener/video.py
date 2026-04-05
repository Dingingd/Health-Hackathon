from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass
class VideoSource:
    source_name: str
    capture: cv2.VideoCapture
    fps: float
    frame_width: int
    frame_height: int


def open_video_source(source: str, duration: float | None = None) -> VideoSource:
    if source == "webcam":
        capture = cv2.VideoCapture(0)
        source_name = "webcam"
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Video source not found: {path}")
        capture = cv2.VideoCapture(str(path))
        source_name = str(path)

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps != fps:
        fps = 30.0

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0:
        width = 640
    if height <= 0:
        height = 480

    if source == "webcam" and duration:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return VideoSource(
        source_name=source_name,
        capture=capture,
        fps=fps,
        frame_width=width,
        frame_height=height,
    )
