from dataclasses import dataclass


@dataclass(frozen=True)
class TaskConfig:
    name: str = "hands_out_10s"
    target_duration_seconds: float = 10.0
    min_visible_fraction: float = 0.7


@dataclass(frozen=True)
class ScoringConfig:
    tremor_frequency_low_hz: float = 3.0
    tremor_frequency_high_hz: float = 7.0
    tremor_jitter_threshold: float = 0.012
    asymmetry_threshold: float = 0.35
    slow_speed_threshold: float = 0.018
    roughness_threshold: float = 0.08


TASK_CONFIG = TaskConfig()
SCORING_CONFIG = ScoringConfig()
