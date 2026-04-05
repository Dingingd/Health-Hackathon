from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestClassifier


FEATURE_ORDER = [
    "left_jitter",
    "right_jitter",
    "asymmetry_score",
    "average_speed",
    "smoothness_score",
    "dominant_frequency_hz",
    "visibility_ratio",
]


def build_toy_dataset() -> tuple[np.ndarray, np.ndarray]:
    # These are synthetic examples only, meant to demonstrate the pipeline shape.
    data = np.array(
        [
            [0.005, 0.006, 0.12, 0.030, 0.030, 1.0, 0.95],
            [0.006, 0.005, 0.10, 0.028, 0.035, 1.3, 0.92],
            [0.020, 0.007, 0.95, 0.026, 0.050, 1.8, 0.96],
            [0.023, 0.008, 0.88, 0.024, 0.060, 1.9, 0.94],
            [0.018, 0.019, 0.08, 0.032, 0.070, 4.8, 0.93],
            [0.022, 0.021, 0.05, 0.034, 0.075, 5.3, 0.90],
            [0.008, 0.009, 0.09, 0.010, 0.120, 1.4, 0.97],
            [0.009, 0.010, 0.11, 0.012, 0.100, 1.5, 0.95],
        ],
        dtype=np.float32,
    )
    labels = np.array(
        [
            "stable",
            "stable",
            "possible_asymmetry",
            "possible_asymmetry",
            "possible_tremor_like",
            "possible_tremor_like",
            "worth_monitoring",
            "worth_monitoring",
        ]
    )
    return data, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny toy RandomForest for demo purposes.")
    parser.add_argument("--output", default="outputs/toy_motion_model.joblib")
    args = parser.parse_args()

    x, y = build_toy_dataset()
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x, y)

    payload = {"model": model, "feature_order": FEATURE_ORDER}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dump(payload, output_path)
    print(f"Saved toy model to {output_path}")


if __name__ == "__main__":
    main()
