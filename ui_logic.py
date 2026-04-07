"""Adaptive UI configuration rules based on behavior classification."""

from __future__ import annotations

from typing import Dict, List


class AdaptiveUIEngine:
    """Map predicted behavior profiles to UI decisions."""

    def __init__(self) -> None:
        self._profiles = {
            "focused_user": {
                "layout_density": "compact",
                "navigation_style": "full",
                "content_priority": "advanced tools first",
                "helper_tips": "minimal",
                "visual_emphasis": "performance dashboard",
                "cta_style": "subtle",
            },
            "explorer_user": {
                "layout_density": "balanced",
                "navigation_style": "highlighted discovery paths",
                "content_priority": "recommended sections first",
                "helper_tips": "contextual",
                "visual_emphasis": "feature discovery cards",
                "cta_style": "prominent",
            },
            "needs_guidance": {
                "layout_density": "spacious",
                "navigation_style": "step-by-step",
                "content_priority": "core tasks first",
                "helper_tips": "persistent",
                "visual_emphasis": "onboarding panel",
                "cta_style": "high contrast",
            },
        }

    def generate_configuration(self, profile: str) -> Dict[str, str]:
        """Return the UI configuration for a predicted profile."""
        if profile not in self._profiles:
            raise ValueError(f"Unknown behavior profile: {profile}")
        return self._profiles[profile]

    def describe_experience(self, profile: str) -> List[str]:
        """Return product-oriented recommendations for the UI experience."""
        descriptions = {
            "focused_user": [
                "Reduce interruptions and surface productivity shortcuts.",
                "Show dense information panels for experienced users.",
                "Keep onboarding and tutorial prompts out of the main workflow.",
            ],
            "explorer_user": [
                "Promote recommended modules and recently discovered features.",
                "Use guided highlights to help users connect related sections.",
                "Surface helpful previews before full navigation transitions.",
            ],
            "needs_guidance": [
                "Simplify the screen and reduce simultaneous choices.",
                "Offer visible help, examples, and recovery guidance.",
                "Use stronger calls to action for the next best step.",
            ],
        }
        if profile not in descriptions:
            raise ValueError(f"Unknown behavior profile: {profile}")
        return descriptions[profile]


def print_ui_configuration(config: Dict[str, str]) -> None:
    """Pretty-print a UI configuration dictionary."""
    for key, value in config.items():
        label = key.replace("_", " ").title()
        print(f"{label}: {value}")
