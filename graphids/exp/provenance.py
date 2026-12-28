"""Source freezing, dependency inventories and working/frozen source identities."""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from graphids._fs import file_hash
from graphids.paths import PROJECT_ROOT


def source_provenance(root):
    """Identify either a working checkout or a frozen, Git-free runtime copy."""
    receipt = root / "source-provenance.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        git_head = saved["git_head"]
        diff = saved["working_tree_diff"].encode()
        names = saved["files"]
    else:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=root)
        names = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            text=True,
        ).splitlines()
    hashes = {
        name: file_hash(root / name)
        for name in names
        if name.startswith(("graphids/", "tests/", "scripts/", "configs/"))
        and (root / name).is_file()
    }
    return git_head, diff, hashes


@dataclass(frozen=True)
class SourceSnapshot:
    root: Path
    git_sha: str
    hashes: dict[str, str]
    diff: str


def dependency_versions() -> dict[str, str]:
    return {
        dist.metadata["Name"]: dist.version
        for dist in importlib.metadata.distributions()
    }


def snapshot_source(
    destination: Path, *, source_root: Path = PROJECT_ROOT
) -> SourceSnapshot:
    """Copy runtime code, tests, docs and configs, including uncommitted files."""
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"source snapshot already exists: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    selected = {"graphids", "scripts", "tests", "configs", "docs"}
    selected_files = {
        "pyproject.toml",
        "uv.lock",
        "MODEL_IMPROVEMENT_PLAN.md",
        "mkdocs.yml",
        "requirements-docs.txt",
    }
    tracked = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=source_root,
        )
        .decode()
        .split("\0")
    )
    hashes = {}
    for name in sorted(set(tracked) - {""}):
        relative = Path(name)
        if relative.parts[0] not in selected and name not in selected_files:
            continue
        source = source_root / relative
        if not source.is_file():  # Preserve deletions in the working tree.
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[name] = file_hash(target)
    (destination / ".venv").symlink_to(source_root / ".venv", target_is_directory=True)
    git_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source_root, text=True
    ).strip()
    diff = subprocess.check_output(
        ["git", "diff", "HEAD", "--binary"], cwd=source_root, text=True
    )
    provenance = destination / "source-provenance.json"
    provenance.write_text(
        json.dumps(
            dict(
                git_head=git_sha,
                files=sorted(hashes),
                working_tree_diff=diff,
            ),
            indent=2,
        )
        + "\n"
    )
    hashes[provenance.name] = file_hash(provenance)
    return SourceSnapshot(destination, git_sha, hashes, diff)
