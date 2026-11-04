from __future__ import annotations

import pytest


def test_atomic_json_failure_preserves_published_file_and_cleans_up(
    monkeypatch,
    tmp_path,
):
    """Failed journal publication must leave the last complete JSON readable."""
    import json
    from pathlib import Path

    from graphids._fs import atomic_write_json

    path = tmp_path / "journal" / "manifest.json"
    atomic_write_json(path, {"status": "created"})
    atomic_write_json(path, {"status": "finished", "name": "café"})
    assert json.loads(path.read_text()) == {"status": "finished", "name": "café"}
    published = path.read_bytes()

    with pytest.raises(TypeError):
        atomic_write_json(path, {"status": "running", "details": object()})
    assert path.read_bytes() == published
    assert list(path.parent.iterdir()) == [path]

    def cannot_replace(self, target):
        raise OSError("publication interrupted")

    monkeypatch.setattr(Path, "replace", cannot_replace)

    with pytest.raises(OSError, match="publication interrupted"):
        atomic_write_json(path, {"status": "running"})
    assert path.read_bytes() == published
    assert list(path.parent.iterdir()) == [path]
