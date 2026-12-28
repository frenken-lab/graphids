"""Lossless frame caches and chronological source-only event chunks.

Caches preserve byte values, lengths, numeric CAN IDs, FP64 recording clocks,
row order (including ties), and unknown labels. Chunks never merge or drop rows.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader, Dataset

from graphids import event_defaults as defaults
from graphids._fs import file_hash
from graphids.data.config import CANEventDataConfig
from graphids.data.context import previous_rows
from graphids.data.recordings import (
    CANRecordingManifest,
    Recording,
    iter_rows,
)

from .representation import CANEventRepresentationConfig

COLUMNS = {
    "times": (np.float64, ()),
    "ids": (np.int64, ()),
    "payload": (np.uint8, (8,)),
    "lengths": (np.int64, ()),
    "labels": (np.int64, ()),
}


def recording_digest(rec):
    return hashlib.sha256(json.dumps(asdict(rec), sort_keys=True).encode()).hexdigest()


def materialize_events(rec: Recording, root: Path):
    """Two bounded-memory CSV passes; publish only fully written caches."""
    if file_hash(Path(rec.path)) != rec.sha256:
        raise ValueError(f"recording hash changed: {rec.key}")
    digest = recording_digest(rec)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"event-v1-{digest}"
    with FileLock(str(destination) + ".lock"):
        if (destination / "metadata.json").exists():
            return destination
        count = sum(1 for _ in iter_rows(rec))
        staging = Path(tempfile.mkdtemp(prefix=".events-", dir=root))
        try:
            arrays = {
                name: np.lib.format.open_memmap(
                    staging / f"{name}.npy",
                    mode="w+",
                    dtype=dtype,
                    shape=(count, *tail),
                )
                for name, (dtype, tail) in COLUMNS.items()
            }
            for i, row in enumerate(iter_rows(rec)):
                try:
                    numeric_id = int(row["id"], 16)
                except ValueError as exc:
                    raise ValueError(f"{rec.key}: invalid hexadecimal CAN ID") from exc
                if not 0 <= numeric_id < 2**29:
                    raise ValueError(f"{rec.key}: CAN ID exceeds 29 bits")
                arrays["times"][i] = row["time"]
                arrays["ids"][i] = numeric_id
                arrays["payload"][i] = 0
                arrays["payload"][i, : len(row["data"])] = np.frombuffer(
                    row["data"], np.uint8
                )
                arrays["lengths"][i] = len(row["data"])
                arrays["labels"][i] = -1 if row["label"] is None else row["label"]
            # Detect concurrent source changes across either parsing pass.
            if file_hash(Path(rec.path)) != rec.sha256:
                raise ValueError(
                    f"recording hash changed during cache build: {rec.key}"
                )
            for array in arrays.values():
                array.flush()
            metadata = dict(
                schema_version=1, count=count, recording=asdict(rec), digest=digest
            )
            (staging / "metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n"
            )
            if destination.exists():
                shutil.rmtree(destination)  # only an unpublished, incomplete cache
            staging.rename(destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return destination


class _TensorFields:
    """Copy dataclasses while transforming their tensors and prepared routing."""

    def _map_tensors(self, transform):
        return replace(
            self,
            **{
                name: transform(value)
                for name, value in vars(self).items()
                if isinstance(value, torch.Tensor | EventRouting | EventLocalContext)
            },
        )

    def to(self, device, **kwargs):
        return self._map_tensors(lambda value: value.to(device, **kwargs))

    def pin_memory(self):
        return self._map_tensors(lambda value: value.pin_memory())


@dataclass
class EventRouting(_TensorFields):
    """CPU-prepared causal indices plus source and incoming-history identity.

    The history bank contains incoming_ids first, then this chunk's T temporal
    states. For N encountered IDs, previous [T, N] and own [T] select only
    preceding states; -1 means absent. final [N] selects the outgoing ID memory.
    """

    recording: str
    source_digest: str
    row_start: int
    incoming_ids: tuple[int, ...]
    event_ids: tuple[int, ...]
    ids: tuple[int, ...]
    previous: torch.Tensor
    own: torch.Tensor
    final: torch.Tensor


def prepare_routing(recording, digest, start, event_ids, incoming_ids):
    ids = list(incoming_ids)
    mapping = {key: i for i, key in enumerate(ids)}
    slots = []
    for key in event_ids:
        if key not in mapping:
            mapping[key] = len(ids)
            ids.append(key)
        slots.append(mapping[key])
    latest = np.full(len(ids), -1, dtype=np.int64)
    latest[: len(incoming_ids)] = np.arange(len(incoming_ids))
    previous = np.empty((len(slots), len(ids)), dtype=np.int64)
    own = np.empty(len(slots), dtype=np.int64)
    for i, slot in enumerate(slots):
        previous[i], own[i] = latest, latest[slot]
        latest[slot] = len(incoming_ids) + i
    return EventRouting(
        recording,
        digest,
        start,
        incoming_ids,
        event_ids,
        tuple(ids),
        torch.from_numpy(previous),
        torch.from_numpy(own),
        torch.from_numpy(latest),
    )


@dataclass
class EventLocalContext(_TensorFields):
    """Preceding same-ID timing; first-seen rows have seen=False."""

    gaps: torch.Tensor  # FP64 physical seconds
    seen: torch.Tensor

    def slice(self, start, stop):
        return replace(self, **{k: v[start:stop] for k, v in vars(self).items()})


@dataclass
class CANEventBatch(_TensorFields):
    """T consecutive physical frames from one recording, without aggregation.

    ids, lengths, labels and scored have shape [T]; timestamps are FP64 [T].
    row_start and source_digest bind scores and carried state to physical rows.
    Routing and timing context describe history preceding each current frame.
    """

    recording: str
    source_digest: str
    row_start: int
    timestamps: torch.Tensor  # FP64 physical seconds, never input labels
    payload: torch.Tensor  # exact uint8 values, [events, 8]
    lengths: torch.Tensor
    ids: torch.Tensor  # exact 29-bit IDs, used as message fields and state keys
    times: torch.Tensor  # [events, 2]: elapsed physical time and preceding bus gap
    labels: torch.Tensor
    scored: torch.Tensor
    verified_normal: bool
    payload_length_verified: bool
    routing_ids: tuple[
        int, ...
    ]  # same IDs on CPU, avoiding per-event GPU synchronizations

    recording_end: bool = False
    routing: EventRouting | None = None
    host_timestamps: tuple[float, ...] = ()
    context: EventLocalContext | None = None
    vehicle: str = ""  # provenance only; selects schema-3 normalizer, never encoded

    def slice(self, start, stop):
        if not 0 <= start < stop <= len(self.ids):
            raise ValueError("invalid event slice")
        return replace(
            self,
            row_start=self.row_start + start,
            recording_end=self.recording_end and stop == len(self.ids),
            routing_ids=self.routing_ids[start:stop],
            routing=None,
            host_timestamps=self.host_timestamps[start:stop],
            context=self.context.slice(start, stop)
            if self.context is not None
            else None,
            **{
                name: value[start:stop]
                for name, value in vars(self).items()
                if isinstance(value, torch.Tensor)
            },
        )


class EventRecording:
    def __init__(self, path, *, local_context=False):
        self.path = Path(path)
        metadata = json.loads((self.path / "metadata.json").read_text())
        self.recording = Recording(**metadata["recording"])
        self.digest, self.count = metadata["digest"], metadata["count"]
        self.arrays = {
            name: np.load(self.path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            for name in COLUMNS
        }
        # Compact first-appearance prefix metadata; never cache dense routing.
        unique, first = np.unique(self.arrays["ids"], return_index=True)
        order = np.argsort(first)
        self.first_rows = first[order]
        self.first_ids = unique[order]
        if any(len(a) != self.count for a in self.arrays.values()):
            raise ValueError("incomplete event cache")
        self.previous_rows = (
            previous_rows(self.arrays["ids"]) if local_context else None
        )

    def batch(self, start, stop, *, score_start=None):
        if not 0 <= start < stop <= self.count:
            raise ValueError("invalid event window")
        rec, arrays = self.recording, self.arrays
        tensors = {
            name: torch.from_numpy(np.array(values[start:stop]))
            for name, values in arrays.items()
            if name != "times"
        }
        physical = np.array(arrays["times"][start:stop])
        previous = np.array(arrays["times"][max(0, start - 1) : stop - 1])
        gaps = physical - previous if start else np.r_[0.0, np.diff(physical)]
        times = np.stack((physical - arrays["times"][0], gaps), -1)
        batch = CANEventBatch(
            rec.key,
            self.digest,
            start,
            torch.from_numpy(physical),
            tensors["payload"],
            tensors["lengths"],
            tensors["ids"],
            torch.from_numpy(times),
            tensors["labels"],
            torch.arange(start, stop)
            >= (start if score_start is None else score_start),
            rec.verified_normal,
            rec.payload_length_verified,
            tuple(arrays["ids"][start:stop].tolist()),
            stop == self.count,
            vehicle=rec.vehicle,
        )
        batch.host_timestamps = tuple(physical.tolist())
        batch.routing = prepare_routing(
            rec.key,
            self.digest,
            start,
            batch.routing_ids,
            tuple(self.first_ids[self.first_rows < start].tolist()),
        )
        if self.previous_rows is not None:
            previous = self.previous_rows[start:stop]
            seen = previous >= 0
            rows = previous.clip(min=0)
            batch.context = EventLocalContext(
                torch.from_numpy(np.where(seen, physical - arrays["times"][rows], 0)),
                torch.from_numpy(seen.copy()),
            )
        return batch


class EventChunks(Dataset):
    def __init__(self, recordings, chunk_events):
        self.recordings, self.windows = recordings, []
        for index, rec in enumerate(recordings):
            self.windows.extend(
                (index, start, min(rec.count, start + chunk_events))
                for start in range(0, rec.count, chunk_events)
            )

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        rec, start, stop = self.windows[index]
        return self.recordings[rec].batch(start, stop)


@dataclass
class EventTrainingWindow:
    """One optimizer step, with CPU target totals for exact accumulation."""

    groups: list[list[CANEventBatch]]
    classification_targets: int
    payload_targets: int
    # Interleaving retains each chunk's original recording-schedule weighting.
    loss_denominators: list[tuple[int, int]] | None = None

    def to(self, device, **kwargs):
        return replace(
            self, groups=[[b.to(device, **kwargs) for b in g] for g in self.groups]
        )

    def pin_memory(self):
        return replace(self, groups=[[b.pin_memory() for b in g] for g in self.groups])


class EventStreamWindows(Dataset):
    """Schedule independent live recordings; group tails by exact length.

    Replacement starts only after a slot's recording ends. No fake frames,
    warmup replay or padding. Metadata only is retained by the scheduler.
    """

    def __init__(
        self,
        recordings,
        chunk_events,
        streams=defaults.STREAM_BATCH_SIZE,
        effective_events=defaults.EFFECTIVE_BATCH_EVENTS,
        *,
        training_schedule="recording",
    ):
        self.recordings, self.windows = recordings, []
        pending = iter(range(len(recordings)))
        active = [
            (i, 0)
            for i in [next(pending, None) for _ in range(streams)]
            if i is not None
        ]
        groups, events = [], 0
        while active:
            by_length, following = {}, []
            for i, start in active:
                stop = min(start + chunk_events, recordings[i].count)
                if stop <= start:
                    raise ValueError("empty recording cannot form an event stream")
                by_length.setdefault(stop - start, []).append((i, start, stop))
                if stop < recordings[i].count:
                    following.append((i, stop))
                else:
                    replacement = next(pending, None)
                    if replacement is not None:
                        following.append((replacement, 0))
            for group in by_length.values():
                length = group[0][2] - group[0][1]
                if length > effective_events:
                    raise ValueError(
                        "effective window must cover one chronological chunk"
                    )
                while group:
                    fitting = (effective_events - events) // length
                    if not fitting:
                        self.windows.append(groups)
                        groups, events = [], 0
                        continue
                    part, group = group[:fitting], group[fitting:]
                    groups.append(part)
                    events += len(part) * length
                    if events == effective_events:
                        self.windows.append(groups)
                        groups, events = [], 0
            active = following
        if groups:
            self.windows.append(groups)
        self.reference_denominators = {}
        if training_schedule == "interleaved":
            if streams != 1:
                raise ValueError("interleaved scheduling requires stream_batch_size=1")
            self._interleave(effective_events)
        elif training_schedule != "recording":
            raise ValueError(f"unknown training schedule: {training_schedule}")

    def _interleave(self, effective_events):
        """Fair progress across recordings with unchanged chunks, steps and weights."""
        chunks = []
        slots = [len(window) for window in self.windows]
        for window in self.windows:
            nc = npayload = 0
            for ((index, start, stop),) in window:
                events = self.recordings[index]
                nc += int((events.arrays["labels"][start:stop] >= 0).sum())
                if (
                    events.recording.verified_normal
                    and events.recording.payload_length_verified
                ):
                    npayload += int(events.arrays["lengths"][start:stop].sum())
            for (chunk,) in window:
                self.reference_denominators[chunk] = (max(1, nc), max(1, npayload))
                chunks.append(chunk)
        # Midpoint progress spreads both long normal captures across the epoch.
        # Within a recording this key is strictly increasing, retaining causality.
        chunks.sort(
            key=lambda c: (Fraction(c[1] + c[2], self.recordings[c[0]].count), c[0])
        )
        self.windows = []
        offset = 0
        for count in slots:
            chosen = chunks[offset : offset + count]
            if sum(stop - start for _, start, stop in chosen) > effective_events:
                raise ValueError(
                    "interleaved chunks exceed the matched optimizer-window capacity"
                )
            self.windows.append([[chunk] for chunk in chosen])
            offset += count

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        groups = [
            [self.recordings[i].batch(start, stop) for i, start, stop in group]
            for group in self.windows[index]
        ]
        batches = [b for g in groups for b in g]
        return EventTrainingWindow(
            groups,
            sum(int((b.scored & (b.labels >= 0)).sum()) for b in batches),
            sum(
                int((b.lengths * b.scored).sum())
                for b in batches
                if b.verified_normal and b.payload_length_verified
            ),
            [self.reference_denominators[group[0]] for group in self.windows[index]]
            if self.reference_denominators
            else None,
        )


class EventTrainingLoader(DataLoader):
    """Stage one future optimizer window in the main process only."""

    def __init__(self, *args, cuda_prefetch=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.cuda_prefetch = cuda_prefetch

    def __iter__(self):
        source = super().__iter__()
        if not self.cuda_prefetch or not torch.cuda.is_available():
            yield from source
            return
        device = torch.device("cuda", torch.cuda.current_device())
        copy_stream = torch.cuda.Stream(device=device)

        def stage():
            try:
                window = next(source)
            except StopIteration:
                return None
            with torch.cuda.stream(copy_stream):
                return window.to(device, non_blocking=True)

        try:
            upcoming = stage()
            while upcoming is not None:
                current = torch.cuda.current_stream(device)
                current.wait_stream(copy_stream)
                window = upcoming
                for group in window.groups:
                    for batch in group:
                        for obj in (batch, batch.routing, batch.context):
                            if obj is not None:
                                for value in vars(obj).values():
                                    if isinstance(value, torch.Tensor):
                                        value.record_stream(current)
                upcoming = stage()
                yield window
        finally:
            # Also covers early exit and exceptions during CPU preparation.
            copy_stream.synchronize()
            source = None


class CANEventDataModule(pl.LightningDataModule):
    """Explicit source-only learning path with optional causal observation context.

    Continuous chronological training and evaluation on one device.
    Each optimizer window declares independent objective target totals.
    """

    def __init__(
        self,
        *,
        manifest_path: str | Path,
        datasets: list[str],
        cache_root: str | Path,
        representation_cfg: CANEventRepresentationConfig | None = None,
        chunk_events: int = defaults.CHUNK_EVENTS,
        stream_batch_size: int = defaults.STREAM_BATCH_SIZE,
        effective_batch_events: int = defaults.EFFECTIVE_BATCH_EVENTS,
        training_schedule: str = "recording",
        max_microbatch_events: int = defaults.MAX_MICROBATCH_EVENTS,
        num_workers: int = defaults.NUM_WORKERS,
        pin_memory: bool = defaults.PIN_MEMORY,
        prefetch_factor: int = defaults.PREFETCH_FACTOR,
        persistent_workers: bool = defaults.PERSISTENT_WORKERS,
        cuda_prefetch: bool = defaults.CUDA_PREFETCH,
    ):
        super().__init__()
        cfg = CANEventDataConfig(
            manifest_path=str(manifest_path),
            datasets=datasets,
            cache_root=str(cache_root),
            representation_cfg=representation_cfg or CANEventRepresentationConfig(),
            chunk_events=chunk_events,
            stream_batch_size=stream_batch_size,
            effective_batch_events=effective_batch_events,
            training_schedule=training_schedule,
            max_microbatch_events=max_microbatch_events,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            cuda_prefetch=cuda_prefetch,
        )
        self.manifest_path = cfg.manifest_path
        self.datasets = cfg.datasets
        self.cache_root = Path(cfg.cache_root)
        self.representation_cfg = cfg.representation_cfg
        self.chunk_events = cfg.chunk_events
        self.stream_batch_size = cfg.stream_batch_size
        self.effective_batch_events = cfg.effective_batch_events
        self.training_schedule = cfg.training_schedule
        self.max_microbatch_events = cfg.max_microbatch_events
        self.num_workers = cfg.num_workers
        self.pin_memory = cfg.pin_memory
        self.prefetch_factor = cfg.prefetch_factor
        self.persistent_workers = cfg.persistent_workers
        self.cuda_prefetch = cfg.cuda_prefetch
        self.train_sampler = None  # disable Lightning's automatic padded DDP sampler
        self.event_recordings = {}

    def setup(self, stage=None):
        if self.event_recordings:
            return
        raw = CANRecordingManifest.load(self.manifest_path, verify_files=False)
        # Validate reviewed metadata globally; never open reserved target files.
        self.manifest = CANRecordingManifest(
            tuple(
                r
                for r in raw.records
                if r.role.startswith(("train_", "val_")) and r.dataset in self.datasets
            ),
            provenance_reviewed=True,
        )
        self.manifest.validate(verify_files=False)
        recordings = {}
        for rec in self.manifest.records:
            if rec.role not in ("train_query", "val_query"):
                continue
            recordings[rec.key] = EventRecording(
                materialize_events(rec, self.cache_root),
                local_context=self.representation_cfg.schema_version == 2,
            )
        if not recordings:
            raise ValueError("no reviewed source query recordings selected")
        self.event_recordings = recordings
        self.test_data = {"source": None}

    def _loader(self, role, *, training=False):
        if self.trainer is not None and self.trainer.world_size != 1:
            raise ValueError(
                "can_event_dm currently requires one device; no stream may be padded or split across ranks"
            )
        records = [
            r for r in self.event_recordings.values() if r.recording.role == role
        ]
        options = {}
        if training:
            loader = EventTrainingLoader
            dataset = EventStreamWindows(
                records,
                self.chunk_events,
                self.stream_batch_size,
                self.effective_batch_events,
                training_schedule=self.training_schedule,
            )
            options["cuda_prefetch"] = self.cuda_prefetch and (
                self.trainer is None or self.trainer.strategy.root_device.type == "cuda"
            )
        else:
            loader = DataLoader
            dataset = EventChunks(records, self.chunk_events)
        if self.num_workers:
            options.update(
                prefetch_factor=self.prefetch_factor,
                persistent_workers=self.persistent_workers,
            )
        return loader(
            dataset,
            **options,
            batch_size=None,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            # Dataloader base seeds must not consume the model/dropout RNG;
            # iterator construction differs on epoch-boundary resume.
            generator=torch.Generator().manual_seed(42),
        )

    def train_dataloader(self):
        return self._loader("train_query", training=True)

    def val_dataloader(self):
        return self._loader("val_query")

    def test_dataloader(self):
        return self._loader("val_query")
