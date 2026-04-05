from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from parkinsons_screener.config import TASK_CONFIG
from parkinsons_screener.features import build_motion_series, extract_motion_features
from parkinsons_screener.reporting import build_report_payload, build_summary_text
from parkinsons_screener.scoring import maybe_score_with_model, save_json_report, score_features
from parkinsons_screener.video import open_video_source
from parkinsons_screener.visualization import save_motion_plot

if TYPE_CHECKING:
    from parkinsons_screener.landmarks import FrameLandmarks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Proof-of-concept Parkinson's motion screener for webcam or short video input."
    )
    parser.add_argument("--source", default="webcam", help="Use `webcam` or provide a video file path.")
    parser.add_argument("--duration", type=float, default=TASK_CONFIG.target_duration_seconds, help="Capture duration in seconds when using webcam.")
    parser.add_argument("--save-summary", help="Optional path to save a JSON summary.")
    parser.add_argument("--save-plot", help="Optional path to save a simple motion plot image.")
    parser.add_argument("--model-path", help="Optional joblib file for a small sklearn baseline.")
    parser.add_argument("--show-preview", action="store_true", help="Show a live preview window while recording.")
    return parser.parse_args()


def collect_landmark_frames(source: str, duration: float, show_preview: bool) -> tuple[list[FrameLandmarks], float]:
    from parkinsons_screener.landmarks import PoseTracker

    video_source = open_video_source(source, duration=duration)
    tracker = PoseTracker()
    frames: list[FrameLandmarks] = []

    frame_index = 0
    max_frames = int(duration * video_source.fps) if source == "webcam" else None

    try:
        while True:
            ok, frame = video_source.capture.read()
            if not ok:
                break

            timestamp = frame_index / video_source.fps
            frame_landmarks = tracker.process_frame(frame, timestamp=timestamp)
            frames.append(frame_landmarks)

            if show_preview:
                preview = frame.copy()
                if frame_landmarks.left_wrist is not None:
                    cv2.circle(preview, tuple(frame_landmarks.left_wrist.astype(int)), 8, (255, 0, 0), -1)
                if frame_landmarks.right_wrist is not None:
                    cv2.circle(preview, tuple(frame_landmarks.right_wrist.astype(int)), 8, (0, 255, 0), -1)
                cv2.putText(preview, "Task: hold both hands out for 10 seconds", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
                cv2.imshow("Parkinson's Early Motion Screener", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1
            if max_frames is not None and frame_index >= max_frames:
                break
    finally:
        tracker.close()
        video_source.capture.release()
        if show_preview:
            cv2.destroyAllWindows()

    return frames, video_source.fps


def main() -> None:
    args = parse_args()
    frames, _fps = collect_landmark_frames(args.source, args.duration, args.show_preview)

    if len(frames) < 5:
        raise RuntimeError("Not enough frames were captured. Try a longer or clearer recording.")

    motion_series = build_motion_series(frames)
    features = extract_motion_features(motion_series)
    screening_result = score_features(features)
    model_output = maybe_score_with_model(features, args.model_path)

    print(build_summary_text(features, screening_result))

    if args.save_plot:
        save_motion_plot(motion_series, args.save_plot)
        print(f"\nSaved motion plot to {Path(args.save_plot)}")

    if args.save_summary:
        payload = build_report_payload(features, screening_result, model_output)
        save_json_report(args.save_summary, payload)
        print(f"Saved summary JSON to {Path(args.save_summary)}")


if __name__ == "__main__":
    main()
