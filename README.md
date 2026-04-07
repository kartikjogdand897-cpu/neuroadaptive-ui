# NeuroAdaptive UI

NeuroAdaptive UI is a small Python project that demonstrates how AI-based user behavior classification can drive adaptive interface decisions.

## Project structure

```text
NeuroAdaptive UI/
+-- app.py
+-- behavior_model.py
+-- ui_logic.py
+-- requirements.txt
+-- README.md
`-- data/
    `-- user_behavior.csv
```

## Features

- AI-based behavior classification using a pure-Python K-nearest-neighbors style model
- Adaptive UI logic that changes layout and guidance style
- End-to-end runnable example
- Clean, modular Python code

## Behavior profiles

- `focused_user`: high engagement, low friction, ready for denser interfaces
- `explorer_user`: curious and active, benefits from guided discovery
- `needs_guidance`: higher friction, benefits from simpler screens and clearer help

## Setup

```bash
pip install -r requirements.txt
```

The project currently runs with no external packages, so this step is optional.

## Run

```bash
python app.py
```

## How it works

1. `behavior_model.py` loads the dataset and trains a lightweight classifier.
2. `app.py` sends example user metrics into the model.
3. `ui_logic.py` converts the predicted profile into adaptive UI settings.

## Example output

```text
NeuroAdaptive UI
==================================================

Sample user metrics
--------------------------------------------------
session_duration_min: 22
click_rate_per_min: 15
scroll_depth_pct: 88
navigation_changes: 3
error_count: 0
help_requests: 0

Behavior classification
--------------------------------------------------
Predicted profile: focused_user
Confidence: 100.00%

Adaptive UI configuration
--------------------------------------------------
Layout Density: compact
Navigation Style: full
...
```

## Notes

- The CSV file acts as a lightweight training dataset for the demo.
- You can improve the model by collecting more real user telemetry and adding more features.
