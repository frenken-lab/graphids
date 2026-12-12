"""Hash-bound artifact identities shared by studies, reviews and detectors."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from graphids._fs import file_hash


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def link(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=file_hash(path))


def verify_link(entry):
    path = Path(entry["path"])
    if file_hash(path) != entry["sha256"]:
        raise ValueError(f"artifact hash differs: {path}")
    return path
