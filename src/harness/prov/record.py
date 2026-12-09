"""Provenance records — canonical JSONL, mapped onto W3C PROV concepts."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

SCHEMA_VERSION = "0.1.0"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Actor(BaseModel):
    kind: str = "human"  # human | llm_agent | ci
    id: str = ""
    name: str = ""
    model: str = ""
    session: str = ""


class Activity(BaseModel):
    name: str = ""
    kind: str = "run"  # run | build | test | analysis | study | draft
    tool: str = ""
    tool_version: str = ""
    description: str = ""


class CodeRef(BaseModel):
    vcs: str = "git"
    commit: str = ""
    branch: str = ""
    dirty: bool = False
    tree_hash: str = ""


class EnvRef(BaseModel):
    os: str = ""
    python_version: str = ""
    packages: dict[str, str] = Field(default_factory=dict)
    env_hash: str = ""


class Artifact(BaseModel):
    role: str = ""
    ref: str = ""  # cas:sha256:<hex> | path | golden id
    sha256: str = ""
    size: int = 0
    media_type: str = ""


class ProvenanceRecord(BaseModel):
    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    schema_version: str = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)
    parent_run_id: str | None = None
    actor: Actor = Field(default_factory=Actor)
    activity: Activity = Field(default_factory=Activity)
    code: CodeRef = Field(default_factory=CodeRef)
    environment: EnvRef = Field(default_factory=EnvRef)
    params: dict = Field(default_factory=dict)
    command: list[str] = Field(default_factory=list)
    inputs: list[Artifact] = Field(default_factory=list)
    outputs: list[Artifact] = Field(default_factory=list)
    status: str = "running"
    exit_code: int | None = None
    log_path: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)
    # PROV mapping
    prov: dict = Field(default_factory=dict)
    signature: str = ""

    def repro_key(self) -> str:
        h = hashlib.blake2b(digest_size=32)
        for part in (
            self.code.tree_hash,
            self.environment.env_hash,
            json.dumps(self.params, sort_keys=True),
            json.dumps([i.sha256 for i in self.inputs], sort_keys=True),
        ):
            h.update(str(part).encode())
        return h.hexdigest()

    def finalize(self) -> "ProvenanceRecord":
        self.prov = {
            "prov:Activity": self.run_id,
            "prov:Agent": self.actor.id or self.actor.kind,
            "used": [i.ref for i in self.inputs],
            "wasGeneratedBy": [o.ref for o in self.outputs],
        }
        payload = self.model_dump(exclude={"signature"})
        self.signature = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()
        return self


class ProvenanceLog:
    """Append-only JSONL log plus one JSON file per run."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.root / "runs.jsonl"

    def append(self, record: ProvenanceRecord) -> Path:
        record.finalize()
        with self.jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.model_dump(), default=str) + "\n")
        per_run = self.root / f"{record.run_id}.json"
        per_run.write_text(json.dumps(record.model_dump(), indent=2, default=str))
        return per_run

    def read_all(self) -> list[dict]:
        if not self.jsonl.exists():
            return []
        return [json.loads(ln) for ln in self.jsonl.read_text().splitlines() if ln.strip()]
