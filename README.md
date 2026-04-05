# Parkinson's Early Motion Screener

Proof-of-concept video screening and symptom-tracking prototype for early Parkinsonian motor changes.

This project is intentionally framed as an assistive screening and longitudinal monitoring tool for:

- at-home screening
- telehealth support
- clinician review over time


## Hackathon MVP

This MVP focuses on one guided task:

- hold both hands out for 10 seconds

The pipeline is:

1. capture webcam or video input
2. detect pose landmarks from regular RGB video
3. track left and right wrist motion over time
4. extract simple motion features
5. apply a rule-based screening scorer
6. output an interpretable summary plus optional charts

## Why this design

For a hackathon, the goal is a complete end-to-end demo that is easy to explain:

- simple input: webcam or short video clip
- simple computer vision: wrist tracking from video
- simple features: jitter, asymmetry, speed, smoothness, oscillation frequency
- simple scoring: thresholds and flags
- simple output: "movement appears stable" or "worth monitoring"

This makes it easier to demo, debug, and extend later with better models or clinical data.

## Project structure

```text
src/parkinsons_screener/
  cli.py            # command-line entrypoint
  config.py         # task and scoring configuration
  video.py          # webcam/video ingestion
  landmarks.py      # pose landmark extraction
  features.py       # motion feature extraction
  scoring.py        # heuristic scoring + optional sklearn model
  reporting.py      # user-facing summary and JSON export
  visualization.py  # simple feature charts using OpenCV
scripts/
  train_toy_model.py
```

## Quick start

### 1. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run with webcam

```bash
python -m parkinsons_screener.cli --source webcam --duration 10 --save-summary outputs/summary.json --save-plot outputs/motion_summary.png
```

### 3. Run with a video file

```bash
python -m parkinsons_screener.cli --source sample.mp4 --save-summary outputs/summary.json --save-plot outputs/motion_summary.png
```

## Output

The app returns a screening-oriented summary such as:

- movement appears stable
- possible asymmetry detected
- possible tremor-like movement detected
- worth monitoring / follow-up recommended

It also outputs interpretable feature values such as:

- left hand jitter
- right hand jitter
- asymmetry score
- average motion speed
- smoothness score
- dominant oscillation frequency

## Demo strategy without real clinical labels

The fastest paths are:

- rule-based thresholds only
- a few manually labeled sample videos
- toy or synthetic labels for a baseline `RandomForest` demo

Recommended hackathon path:

1. demo the rule-based scorer first
2. collect 5-20 short clips from teammates acting out "stable", "asymmetric", or "shaky" motion
3. assign rough manual labels
4. use `scripts/train_toy_model.py` to fit a tiny baseline model

This is enough to show a full ML-shaped workflow without making unrealistic clinical claims.

## Where real validation would be needed later

Real deployment would require:

- clinically curated and consented datasets
- repeated recordings from real users over time
- validation against clinician-rated symptom measures
- subgroup analysis across age, lighting, camera placement, mobility level, and assistive device use
- failure analysis for occlusion, low light, and non-standard poses
- explicit safety review and human oversight

Those steps are outside hackathon scope and are intentionally left as future work.

## Notes on dependencies

This prototype uses:

- `opencv-python`
- `numpy`
- `scikit-learn`
- `mediapipe`

`mediapipe` is used only as a lightweight landmark detector so the demo can work quickly with regular camera video.
