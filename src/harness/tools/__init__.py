"""Tool registry assembly."""

from __future__ import annotations

from . import exec_tool, fs, git_tool, tests_tool
from .base import Registry, Tool, schema

__all__ = ["Registry", "Tool", "schema", "build_registry"]


def build_registry() -> Registry:
    reg = Registry()
    fs.register(reg)
    exec_tool.register(reg)
    git_tool.register(reg)
    tests_tool.register(reg)
    return reg
