"""Operational follow-up action strategies (Strategy pattern)."""

from __future__ import annotations

from delhivery_delay.core.interfaces import ActionStrategy


class OperationalActionStrategy(ActionStrategy):
    """Assigns escalation or proactive customer outreach based on delay flag and hub segment."""

    def determine_action(self, flagged: bool, segment: str | None) -> str:
        """Return 'Escalate to hub manager', 'Proactive customer call', or 'No action'."""
        if not flagged:
            return "No action"
        if segment == "Escalate":
            return "Escalate to hub manager"
        return "Proactive customer call"


class SimpleThresholdActionStrategy(ActionStrategy):
    """Alternative strategy flagging high-risk shipments without segment differentiation."""

    def determine_action(self, flagged: bool, segment: str | None) -> str:
        """Return 'Flagged for review' or 'No action'."""
        return "Flagged for review" if flagged else "No action"
