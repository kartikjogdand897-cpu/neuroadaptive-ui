"""Entry point for the NeuroAdaptive UI demo project."""

from __future__ import annotations

from behavior_model import BehaviorClassifier
from ui_logic import AdaptiveUIEngine, print_ui_configuration


def main() -> None:
    """Run a simple end-to-end demonstration."""
    print("NeuroAdaptive UI")
    print("=" * 50)

    classifier = BehaviorClassifier("data/user_behavior.csv")
    classifier.train()

    sample_user = {
        "session_duration_min": 22,
        "click_rate_per_min": 15,
        "scroll_depth_pct": 88,
        "navigation_changes": 3,
        "error_count": 0,
        "help_requests": 0,
    }

    prediction = classifier.predict(sample_user)
    ui_engine = AdaptiveUIEngine()
    ui_config = ui_engine.generate_configuration(prediction["profile"])

    print("\nSample user metrics")
    print("-" * 50)
    for key, value in sample_user.items():
        print(f"{key}: {value}")

    print("\nBehavior classification")
    print("-" * 50)
    print(f"Predicted profile: {prediction['profile']}")
    print(f"Confidence: {prediction['confidence']:.2%}")
    print(f"Reason: {prediction['summary']}")

    print("\nAdaptive UI configuration")
    print("-" * 50)
    print_ui_configuration(ui_config)

    print("\nSuggested product behavior")
    print("-" * 50)
    for line in ui_engine.describe_experience(prediction["profile"]):
        print(f"- {line}")


if __name__ == "__main__":
    main()
