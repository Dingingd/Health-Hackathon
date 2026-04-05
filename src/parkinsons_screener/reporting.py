from __future__ import annotations

from parkinsons_screener.features import MotionFeatures
from parkinsons_screener.scoring import ScreeningResult


def build_summary_text(features: MotionFeatures, result: ScreeningResult) -> str:
    lines = [
        "Parkinson's Early Motion Screener",
        "",
        f"Screening summary: {result.primary_label}",
        f"Follow-up recommended: {'yes' if result.follow_up_recommended else 'no'}",
        "",
        "Interpretable motion features:",
        f"- left hand jitter: {features.left_jitter:.4f}",
        f"- right hand jitter: {features.right_jitter:.4f}",
        f"- asymmetry score: {features.asymmetry_score:.4f}",
        f"- average motion speed: {features.average_speed:.4f}",
        f"- smoothness score: {features.smoothness_score:.4f}",
        f"- dominant oscillation frequency: {features.dominant_frequency_hz:.2f} Hz",
        f"- visible tracking ratio: {features.visibility_ratio:.2%}",
        "",
        "Flags:",
    ]

    if result.flags:
        lines.extend(f"- {flag}" for flag in result.flags)
    else:
        lines.append("- no major motion flags triggered by the current heuristic thresholds")

    lines.extend(
        [
            "",
            "Important note:",
            result.confidence_note,
        ]
    )
    return "\n".join(lines)


def build_report_payload(features: MotionFeatures, result: ScreeningResult, model_output: dict[str, object] | None) -> dict[str, object]:
    payload = {
        "disclaimer": "Proof-of-concept screening and symptom-tracking tool only. Not for diagnosis.",
        "screening_result": result.to_dict(),
        "motion_features": features.to_dict(),
    }
    if model_output is not None:
        payload["model_output"] = model_output
    return payload
