"""Shared execution context passed to every tool."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings, load_settings
from .env import resolve
from .hooks import HookBus
from .policy import install_default_policies
from .prov.record import ProvenanceLog
from .prov.store import ContentStore
from .tests_cache import TestCache
from .trace import Trace
from .vcs import GitRepo


@dataclass
class Context:
    settings: Settings
    config_path: Path | None
    root: Path
    bus: HookBus
    trace: Trace
    log_dir: Path
    run_dir: Path
    prov_log: ProvenanceLog
    store: ContentStore
    test_cache: TestCache
    repo: GitRepo
    python: str
    preview_lines: int
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @classmethod
    def build(cls, settings: Settings | None = None, config_path: Path | None = None) -> "Context":
        if settings is None:
            settings, config_path = load_settings()
        root = settings.root(config_path)
        root.mkdir(parents=True, exist_ok=True)
        state = root / ".runs"
        session = state / uuid.uuid4().hex[:12]
        session.mkdir(parents=True, exist_ok=True)
        bus = HookBus(fail_closed=settings.policy.fail_closed)
        install_default_policies(bus, settings, root)
        env_info = resolve(settings, root)
        return cls(
            settings=settings,
            config_path=config_path,
            root=root,
            bus=bus,
            trace=Trace(session / "trace.jsonl"),
            log_dir=session / "logs",
            run_dir=session,
            prov_log=ProvenanceLog(root / "prov"),
            store=ContentStore(root / ".cas"),
            test_cache=TestCache(root / ".testcache/testmon.sqlite"),
            repo=GitRepo(root),
            python=env_info.python,
            preview_lines=settings.policy.preview_lines,
        )
