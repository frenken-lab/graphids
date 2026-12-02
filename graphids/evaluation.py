"""Frame-score artifacts and exact metrics, independent of torch and Lightning."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np

from ._fs import atomic_write_json
from .metrics import frame_metrics

SCORE_COLUMNS = (
    "timestamp",
    "can_id",
    "label",
    "classification",
    "payload_nll",
    "payload_supported",
)
SCORE_DTYPE = np.dtype("<f8")
SCORE_FILE = "scores.bin"


def score_heads(index):
    """Historical indices contain both heads; new indices declare availability."""
    heads = tuple(index.get("heads", ("classification", "payload")))
    if (
        not heads
        or len(set(heads)) != len(heads)
        or set(heads) - {"classification", "payload"}
    ):
        raise ValueError("invalid event score heads")
    return heads


def prediction_storage_bytes(config, validation_rows):
    """Peak packed-score bytes, including the current epoch before pruning."""
    epochs = config["config"]["trainer"]["max_epochs"]
    callbacks = config["config"].get("callbacks", {})
    selected = any(
        spec
        and spec.get("class_path") == "graphids.callbacks.RetainSelectedEventScores"
        for spec in callbacks.values()
    )
    if selected:
        model = config["config"]["model"]
        heads = sum(
            model.get(f"{head}_weight", 1.0) > 0
            for head in ("classification", "payload")
        )
        # Winners plus previous latest plus the epoch currently being written.
        epochs = min(epochs, heads + 2)
    variants = 2 if config["config"]["model"].get("ema_decay") is not None else 1
    return (
        validation_rows * len(SCORE_COLUMNS) * SCORE_DTYPE.itemsize * epochs * variants
    )


def retain_selected_event_scores(artifacts, *, heads):
    """Keep exact winner/latest scores and every epoch's published summaries.

    Called only by an explicitly configured callback on a new run's artifacts.
    Retired binaries are marked in their index before unlinking; interrupted
    cleanup can be retried without touching a winner or an incomplete epoch.
    """
    paths = sorted(Path(artifacts).glob("val-events-epoch*/index.json"))
    if not paths or not heads:
        raise ValueError("retention requires published epochs and active heads")
    indices = [(path, json.loads(path.read_text())) for path in paths]
    if any(index["coverage"] != indices[-1][1]["coverage"] for _, index in indices):
        raise ValueError("retention requires unchanged validation coverage")
    keep = {paths[-1]}
    for head in heads:
        metric = f"{head}_frame_ap"
        if any(
            not math.isfinite(index["metrics"].get(metric, float("nan")))
            for _, index in indices
        ):
            raise ValueError(f"retention requires finite {metric} for every epoch")
        keep.add(max(indices, key=lambda row: row[1]["metrics"][metric])[0])
    # Validate every retained file before changing any index or removing a file.
    for path, index in indices:
        storage = index["storage"]
        if (
            index["schema_version"] != 2
            or storage["file"] != SCORE_FILE
            or storage["dtype"] != SCORE_DTYPE.str
        ):
            raise ValueError("retention requires packed float64 event scores")
        if path in keep:
            binary = path.parent / SCORE_FILE
            if (
                storage.get("retained", True) is False
                or not binary.is_file()
                or binary.stat().st_size
                != math.prod(storage["shape"]) * SCORE_DTYPE.itemsize
            ):
                raise ValueError(
                    "selected/latest event predictions are missing or incomplete"
                )
    removed = 0
    for path, index in indices:
        if path in keep:
            continue
        binary = path.parent / SCORE_FILE
        storage = index["storage"]
        if storage.get("retained", True):
            storage.update(retained=False, retention="selected_and_latest")
            atomic_write_json(path, index, allow_nan=False)
        if binary.exists():
            binary.unlink()
            removed += 1
    return dict(retained=[str(p.parent) for p in sorted(keep)], removed=removed)


class EventScores:
    """Append bounded chunks to one file; publish only after exact coverage checks.

    Values use ``SCORE_COLUMNS`` order. Only chunk metadata stays in memory;
    epoch metrics read labels and scalar scores through a local temporary mapping.
    Chunk boundaries are metadata, not separate filesystem objects.
    """

    def __init__(self, directory: Path, *, heads=("classification", "payload")):
        self.directory = Path(directory)
        self.heads = score_heads(dict(heads=heads))
        self.chunks: list[dict] = []
        self.coverage: dict[str, int] = {}
        self.by_recording: dict[str, dict] = {}
        self._rows = 0
        self._sources: dict[str, str] = {}
        self._finished = False

    def write(self, values, *, recording: str, source_digest: str, row_start: int):
        if self._finished:
            raise ValueError("event scores already finished")
        if values.ndim != 2 or values.shape[1] != len(SCORE_COLUMNS) or not len(values):
            raise ValueError(
                "event scores require nonempty rows in SCORE_COLUMNS order"
            )
        if row_start != self.coverage.get(recording, 0):
            raise ValueError("duplicate/missing event evaluation rows")
        if recording in self._sources and self._sources[recording] != source_digest:
            raise ValueError("event recording source changed")
        if "payload" not in self.heads and (
            not np.isnan(values[:, 4]).all() or (values[:, 5] != 0).any()
        ):
            raise ValueError(
                "unavailable payload requires NaN scores and false support"
            )
        self.directory.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents mixing an old/partial epoch into a new run.
        mode = "ab" if self.chunks else "xb"
        with (self.directory / SCORE_FILE).open(mode) as stream:
            np.asarray(values, dtype=SCORE_DTYPE, order="C").tofile(stream)
        self.chunks.append(
            dict(
                recording=recording,
                source_digest=source_digest,
                row_start=row_start,
                count=len(values),
                offset=self._rows,
            )
        )
        self._rows += len(values)
        self._sources[recording] = source_digest
        self.coverage[recording] = row_start + len(values)

    def finish(self, expected: dict[str, int]) -> dict[str, float | None]:
        if self._finished:
            raise ValueError("event scores already finished")
        if self.coverage != expected:
            raise ValueError(
                "incomplete event evaluation; every validation frame is required"
            )
        self.directory.mkdir(parents=True, exist_ok=True)
        if not self.chunks:
            (self.directory / SCORE_FILE).touch(exist_ok=False)
        storage = dict(
            file=SCORE_FILE,
            dtype=SCORE_DTYPE.str,
            shape=[self._rows, len(SCORE_COLUMNS)],
            order="C",
        )
        if (self.directory / SCORE_FILE).stat().st_size != self._rows * len(
            SCORE_COLUMNS
        ) * SCORE_DTYPE.itemsize:
            raise ValueError("incomplete packed event scores")
        metrics = self._metrics() if self.chunks else {}
        (self.directory / "index.json").write_text(
            json.dumps(
                dict(
                    schema_version=2,
                    prediction_unit="observed_frame",
                    heads=self.heads,
                    metrics=metrics,
                    by_recording=self.by_recording,
                    coverage=self.coverage,
                    columns=SCORE_COLUMNS,
                    chunks=self.chunks,
                    storage=storage,
                    calibration="unfitted; classification threshold 0.5 is diagnostic only",
                ),
                indent=2,
            )
            + "\n"
        )
        self._finished = True
        return metrics

    def _metrics(self):
        total = sum(chunk["count"] for chunk in self.chunks)
        packed = np.memmap(
            self.directory / SCORE_FILE,
            mode="r",
            dtype=SCORE_DTYPE,
            shape=(total, len(SCORE_COLUMNS)),
        )
        # The scratch file belongs on local TMPDIR, not the persistent lake.
        with tempfile.TemporaryFile() as backing:
            # Keep only label, classification, payload NLL and support columns.
            values = np.memmap(backing, mode="w+", dtype=np.float64, shape=(total, 4))
            # Group each recording contiguously, even if shards were interleaved.
            starts, offset = {}, 0
            for recording, count in self.coverage.items():
                starts[recording] = offset
                offset += count
            for chunk in self.chunks:
                start = chunk["offset"]
                block = packed[start : start + chunk["count"], 2:]
                offset = starts[chunk["recording"]] + chunk["row_start"]
                values[offset : offset + len(block)] = block
            self.by_recording = {
                recording: self._summarize(
                    values[start : start + self.coverage[recording]], heads=self.heads
                )
                for recording, start in starts.items()
            }
            return self._summarize(values, heads=self.heads)

    @staticmethod
    def _summarize(values, *, heads=("classification", "payload")):
        metrics = {}
        for head, column in (("classification", 1), ("payload", 2)):
            if head not in heads:
                continue
            eligible = values[:, 0] >= 0
            if head == "payload":
                eligible &= values[:, 3].astype(bool)
            results = frame_metrics(
                values[eligible, column],
                values[eligible, 0],
                threshold=0.5 if head == "classification" else None,
            )
            metrics.update((f"{head}_{key}", value) for key, value in results.items())
        return metrics


def iter_score_chunks(directory: Path):
    """Read complete legacy shards or packed scores with the same chunk contract."""
    directory = Path(directory)
    index = json.loads((directory / "index.json").read_text())
    if index["schema_version"] == 1:
        for number, chunk in enumerate(index["chunks"]):
            with np.load(directory / f"{number:08d}.npz", allow_pickle=False) as shard:
                yield (
                    dict(chunk, source_digest=str(shard["source_digest"])),
                    shard["values"],
                )
        return
    if index["schema_version"] != 2:
        raise ValueError("unsupported event score schema")
    storage = index["storage"]
    if storage.get("retained", True) is False:
        raise ValueError(
            "event predictions intentionally retired; epoch metrics remain in index.json"
        )
    shape = tuple(storage["shape"])
    if (
        storage["file"] != SCORE_FILE
        or storage["dtype"] != SCORE_DTYPE.str
        or storage["order"] != "C"
        or len(shape) != 2
        or shape[1] != len(SCORE_COLUMNS)
        or shape[0] < 0
    ):
        raise ValueError("invalid packed event score storage")
    path = directory / SCORE_FILE
    if path.stat().st_size != int(np.prod(shape)) * SCORE_DTYPE.itemsize:
        raise ValueError("incomplete packed event scores")
    if not shape[0]:
        return
    values = np.memmap(path, mode="r", dtype=SCORE_DTYPE, shape=shape)
    offset = 0
    for chunk in index["chunks"]:
        if (
            chunk["offset"] != offset
            or chunk["count"] <= 0
            or offset + chunk["count"] > len(values)
        ):
            raise ValueError("invalid packed event chunk offsets")
        yield chunk, values[offset : offset + chunk["count"]]
        offset += chunk["count"]
    if offset != len(values):
        raise ValueError("incomplete packed event chunk coverage")
