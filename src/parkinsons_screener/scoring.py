from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from parkinsons_screener.config import SCORING_CONFIG, ScoringConfig
from parkinsons_screener.features import MotionFeatures


@dataclass
class ScreeningResult:
    primary_label: str
    flags: list[str]
    follow_up_recommended: bool
    confidence_note: str

    def to_dict(self) -> dict[str, object]:
        return {
            "primary_label": self.primary_label,
            "flags": self.flags,
            "follow_up_recommended": self.follow_up_recommended,
            "confidence_note": self.confidence_note,
        }


def score_features(features: MotionFeatures, config: ScoringConfig = SCORING_CONFIG) -> ScreeningResult:
    flags: list[str] = []

    tremor_like = (
        config.tremor_frequency_low_hz <= features.dominant_frequency_hz <= config.tremor_frequency_high_hz
        and max(features.left_jitter, features.right_jitter) >= config.tremor_jitter_threshold
    )
    if tremor_like:
        flags.append("possible tremor-like movement detected")

    if features.asymmetry_score >= config.asymmetry_threshold:
        flags.append("possible asymmetry detected")

    if features.average_speed <= config.slow_speed_threshold:
        flags.append("reduced movement speed detected")

    if features.smoothness_score >= config.roughness_threshold:
        flags.append("reduced motion smoothness detected")

    if features.visibility_ratio < 0.7:
        flags.append("limited landmark visibility; result confidence reduced")

    if not flags:
        primary_label = "movement appears stable"
    elif any(flag.startswith("possible") for flag in flags):
        primary_label = "worth monitoring / follow-up recommended"
    else:
        primary_label = "movement shows mild changes worth monitoring"

    confidence_note = (
        "Proof-of-concept screening output only. This is not a diagnosis and needs clinical validation."
    )
    return ScreeningResult(
        primary_label=primary_label,
        flags=flags,
        follow_up_recommended=primary_label != "movement appears stable",
        confidence_note=confidence_note,
    )


def maybe_score_with_model(features: MotionFeatures, model_path: str | None) -> dict[str, object] | None:
    if not model_path:
        return None

    try:
        from joblib import load
    except ImportError:
        return {"error": "joblib is not installed, so the sklearn model could not be loaded."}

    model_file = Path(model_path)
    if not model_file.exists():
        return {"error": f"Model file not found: {model_file}"}

    bundle = load(model_file)
    feature_order = bundle["feature_order"]
    model = bundle["model"]
    x = np.array([[features.to_dict()[name] for name in feature_order]], dtype=np.float32)
    pred = model.predict(x)[0]
    proba = model.predict_proba(x)[0].tolist() if hasattr(model, "predict_proba") else None
    return {"predicted_label": pred, "probabilities": proba}


def save_json_report(path: str, payload: dict[str, object]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
