"""Implementation identities for working checkouts and frozen runtime snapshots."""

from __future__ import annotations

import json
import subprocess

from graphids._fs import file_hash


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
