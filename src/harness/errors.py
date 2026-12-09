"""Harness error types."""

from __future__ import annotations


class HarnessError(Exception):
    """Base class for harness errors."""


class ConfigError(HarnessError):
    """Invalid or missing configuration."""


class PolicyDenied(HarnessError):
    """A hook denied an action."""

    def __init__(self, policy: str, reason: str, hint: str = "") -> None:
        super().__init__(f"{policy}: {reason}")
        self.policy = policy
        self.reason = reason
        self.hint = hint


class ToolError(HarnessError):
    """A tool failed in an expected way."""
