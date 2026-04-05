from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from parkinsons_screener.features import MotionSeries


def save_motion_plot(series: MotionSeries, path: str, title: str = "Wrist Motion Summary") -> None:
    width, height = 1100, 700
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    plot_left = 80
    plot_top = 120
    plot_width = 940
    plot_height = 420

    cv2.putText(canvas, title, (plot_left, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (plot_left, plot_top), (plot_left + plot_width, plot_top + plot_height), (60, 60, 60), 2)

    timestamps = series.timestamps
    t_min = float(timestamps[0])
    t_max = float(timestamps[-1]) if len(timestamps) > 1 else t_min + 1.0
    value_max = float(max(np.max(series.left_disp), np.max(series.right_disp), 1e-3))

    def to_xy(t: float, value: float) -> tuple[int, int]:
        x = plot_left + int(((t - t_min) / max(t_max - t_min, 1e-6)) * plot_width)
        y = plot_top + plot_height - int((value / value_max) * plot_height)
        return x, y

    _draw_series(canvas, timestamps, series.left_disp, to_xy, color=(70, 110, 230))
    _draw_series(canvas, timestamps, series.right_disp, to_xy, color=(60, 180, 75))

    cv2.putText(canvas, "Left wrist displacement", (plot_left, plot_top + plot_height + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 110, 230), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Right wrist displacement", (plot_left + 360, plot_top + plot_height + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 180, 75), 2, cv2.LINE_AA)

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)


def _draw_series(canvas: np.ndarray, timestamps: np.ndarray, values: np.ndarray, to_xy, color: tuple[int, int, int]) -> None:
    points = [to_xy(float(t), float(v)) for t, v in zip(timestamps, values)]
    for start, end in zip(points[:-1], points[1:]):
        cv2.line(canvas, start, end, color, 2, cv2.LINE_AA)
