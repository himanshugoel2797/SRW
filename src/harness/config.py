"""Typed configuration.

Everything the harness enforces is declared here (or in ``config.toml``), never
in a prompt. Secrets are read from the environment via ``llm.key_env``.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .errors import ConfigError


class WorkspaceSettings(BaseModel):
    root: str = "."


class LLMRoleModels(BaseModel):
    main: str = ""
    explorer: str = ""
    verifier: str = ""


class LLMSettings(BaseModel):
    base_url: str = "http://localhost:8000/v1"
    model: str = "gpt-4o-mini"
    key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout_s: float = 120.0
    roles: LLMRoleModels = Field(default_factory=LLMRoleModels)

    def api_key(self) -> str:
        return os.environ.get(self.key_env, "")

    def model_for(self, role: str) -> str:
        override = getattr(self.roles, role, "") or ""
        return override or self.model


class EnvSettings(BaseModel):
    manager: Literal["micromamba", "mamba", "venv", "system"] = "micromamba"
    prefix: str = ".env"
    python: str = ""


class TestPolicy(BaseModel):
    __test__ = False  # not a pytest class

    max_runs: int = 6
    require_change: bool = True
    cooldown_s: int = 45
    changed_only: bool = True
    cache: bool = True


class PolicySettings(BaseModel):
    no_chaining: bool = True
    fail_closed: bool = True
    preview_lines: int = 60
    read_roots: list[str] = Field(default_factory=lambda: ["."])
    write_roots: list[str] = Field(
        default_factory=lambda: ["src", "scripts", "runs", "notes"]
    )
    tests: TestPolicy = Field(default_factory=TestPolicy)


class ApprovalSettings(BaseModel):
    run_over_s: int = 600
    gates: list[str] = Field(
        default_factory=lambda: [
            "run>10min",
            "install",
            "destructive",
            "network-egress",
        ]
    )


class BudgetSettings(BaseModel):
    max_turns: int = 60
    max_usd: float = 5.0


class Settings(BaseModel):
    workspace: WorkspaceSettings = Field(default_factory=WorkspaceSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    env: EnvSettings = Field(default_factory=EnvSettings)
    policy: PolicySettings = Field(default_factory=PolicySettings)
    approval: ApprovalSettings = Field(default_factory=ApprovalSettings)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)

    # -- path helpers -----------------------------------------------------
    def root(self, config_path: Path | None = None) -> Path:
        base = (config_path.parent if config_path else Path.cwd())
        return (base / self.workspace.root).resolve()

    def write_roots_abs(self, config_path: Path | None = None) -> list[Path]:
        base = self.root(config_path)
        return [(base / p).resolve() for p in self.policy.write_roots]

    def read_roots_abs(self, config_path: Path | None = None) -> list[Path]:
        base = self.root(config_path)
        return [(base / p).resolve() for p in self.policy.read_roots]


DEFAULT_CONFIG_NAMES = ("config.toml", "harness.toml")


def find_config(start: Path | None = None) -> Path | None:
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        for name in DEFAULT_CONFIG_NAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def load_settings(path: str | Path | None = None) -> tuple[Settings, Path | None]:
    """Load settings from an explicit path or the nearest config file.

    Returns ``(settings, config_path)``. ``config_path`` is ``None`` when only
    defaults are in effect.
    """
    cfg: Path | None
    if path is not None:
        cfg = Path(path).expanduser().resolve()
        if not cfg.is_file():
            raise ConfigError(f"config file not found: {cfg}")
    else:
        cfg = find_config()

    data: dict = {}
    if cfg is not None:
        try:
            data = tomllib.loads(cfg.read_text())
        except tomllib.TOMLDecodeError as exc:  # pragma: no cover - passthrough
            raise ConfigError(f"invalid TOML in {cfg}: {exc}") from exc

    settings = Settings.model_validate(data)
    return settings, cfg
