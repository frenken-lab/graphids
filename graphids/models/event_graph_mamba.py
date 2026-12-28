"""Message-resolution Mamba and learned causal CAN-ID graph readout.

Every observed frame enters Mamba before any learned compression. Graph keys are
latest *preceding* per-ID temporal states, with learned attention rather than
count/change correlation edges. This is a separate, incompatible checkpoint type.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import lightning.pytorch as pl
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from graphids import event_defaults as defaults
from graphids.evaluation import EventScores
from graphids.models.config import EventGraphMambaConfig

from .mamba_chunk import mamba_chunk

if TYPE_CHECKING:
    from graphids.data.events import CANEventBatch, EventLocalContext

_GRAPH_WORKSPACE_BYTES = 256 * 1024**2


@dataclass
class _FrameFields:
    """Only the input tensors needed to encode packed independent streams."""

    ids: torch.Tensor
    lengths: torch.Tensor
    times: torch.Tensor
    payload: torch.Tensor
    context: EventLocalContext | None = None


class _ReadoutRouting(NamedTuple):
    """Indices into a bank of incoming ID states followed by current states.

    For T frames and N encountered IDs, previous is [T, N], own is [T],
    and final is [N]. A negative index denotes absent preceding history.
    """

    ids: tuple[int, ...]
    previous: torch.Tensor
    own: torch.Tensor
    final: torch.Tensor


@dataclass
class EventGraphMambaState:
    """One recording's numerical history, independent of execution chunks.

    Each layer cache holds convolution [1, inner, d_conv] and SSM
    [1, inner, d_state] tensors. nodes is [N, width], aligned with ids.
    previous_bus is forecast-only history; classifier-core state leaves it None.
    next_row binds a continuation to the next unconsumed physical frame.
    """

    recording: str = ""
    source_digest: str = ""
    next_row: int = 0
    last_timestamp: float = -math.inf
    caches: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)
    ids: tuple[int, ...] = ()
    nodes: torch.Tensor | None = None
    previous_bus: torch.Tensor | None = None
    vehicle: str = ""


class EventGraphMamba(pl.LightningModule):
    """Shared frame encoder, causal CAN-ID readout and Lightning lifecycle.

    Follow fields -> scan/_execute -> _readout_batched -> losses for the
    scientific computation. Training hooks carry detached recording histories
    through objective-normalized optimizer windows; evaluation and checkpoint
    hooks own score publication, fitted buffers and epoch-boundary resume.

    Layers remain registered directly on this model so parameter names,
    initialization order and checkpoint identities have one owner.
    """

    def __init__(
        self,
        *,
        width: int = 128,
        layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        backend: str = "official",
        learning_rate: float = 1e-3,
        weight_decay: float = 0.01,
        classification_weight: float = 1.0,
        payload_weight: float = 1.0,
        execution_mode: str = "full",
        ema_decay: float | None = None,
        positive_weight: float = 1.0,
        node_capacity: int = 512,
        max_graph_tokens: int = defaults.MAX_GRAPH_TOKENS,
        use_graph_context: bool = True,
        use_id_gap: bool | None = None,
        timing_min_support: int = 32,
        timing_scope: str = "pooled",
        schema_version: int = 2,
        **legacy_options,
    ):
        super().__init__()
        cfg = EventGraphMambaConfig(
            width=width,
            layers=layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            backend=backend,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            classification_weight=classification_weight,
            payload_weight=payload_weight,
            execution_mode=execution_mode,
            ema_decay=ema_decay,
            positive_weight=positive_weight,
            node_capacity=node_capacity,
            max_graph_tokens=max_graph_tokens,
            use_graph_context=use_graph_context,
            use_id_gap=schema_version >= 2 if use_id_gap is None else use_id_gap,
            timing_min_support=timing_min_support,
            timing_scope=timing_scope,
            schema_version=schema_version,
            **legacy_options,
        )
        self.save_hyperparameters(cfg.model_dump(exclude={"type"}))
        # Exact frame fields encoded numerically: bytes, byte-presence masks,
        # all 29 ID bits, byte length, elapsed time, preceding interarrival time.
        header_width = 32 + 3 * int(cfg.use_id_gap)
        self.input_proj = nn.Linear(16 + header_width, cfg.width)
        self.norms = nn.ModuleList(nn.LayerNorm(cfg.width) for _ in range(cfg.layers))
        if cfg.backend == "official":
            from graphids.runtime_checks import assert_mamba_backend

            assert_mamba_backend()
            from mamba_ssm import Mamba

            self.temporal = nn.ModuleList(
                Mamba(
                    d_model=cfg.width,
                    d_state=cfg.d_state,
                    d_conv=cfg.d_conv,
                    expand=cfg.expand,
                    layer_idx=i,
                )
                for i in range(cfg.layers)
            )
        else:
            from .mamba_reference import ReferenceMamba

            self.temporal = nn.ModuleList(
                ReferenceMamba(cfg.width, cfg.d_state, cfg.d_conv, cfg.expand)
                for _ in range(cfg.layers)
            )
        self.dropout = nn.Dropout(cfg.dropout)
        self.query, self.key, self.value = (
            nn.Linear(cfg.width, cfg.width) for _ in range(3)
        )
        self.graph_gate = nn.Linear(cfg.width * 2, cfg.width)
        self.graph_norm = nn.LayerNorm(cfg.width)
        self.classifier = nn.Linear(cfg.width, 1)
        # Header/current arrival are known; current payload is absent from every
        # path feeding this forecast. Predictions precede the frame-state update.
        if cfg.execution_mode == "full":
            self.payload_head = nn.Sequential(
                nn.Linear(cfg.width * 2 + header_width, cfg.width),
                nn.SiLU(),
                nn.Linear(cfg.width, 8 * 256),
            )
        if cfg.use_id_gap:
            self.register_buffer("timing_ids", torch.empty(0, dtype=torch.long))
            self.register_buffer(
                "timing_statistics", torch.empty((0, 4), dtype=torch.float64)
            )
        self._timing_vehicle_lookup = {}
        self._resume_vehicle_digest = None
        if cfg.timing_scope == "vehicle":
            self.register_buffer(
                "vehicle_timing_names", torch.empty(0, dtype=torch.uint8)
            )
            self.register_buffer(
                "vehicle_timing_keys", torch.empty(0, dtype=torch.long)
            )
            self.register_buffer(
                "vehicle_timing_statistics", torch.empty((0, 4), dtype=torch.float64)
            )
            self.register_buffer(
                "vehicle_timing_fallbacks", torch.empty((0, 4), dtype=torch.float64)
            )
        self.automatic_optimization = False
        self._training_states = {}
        self._epoch_complete = True
        self._stream_state = None
        self._scores = None
        self._ema = None
        self._ema_stream_state = None
        self._ema_scores = None
        self._source_manifest_digest = None
        self._resume_contract = None
        self._resume_rng = None
        self._gradient_observer = None

    def prepare_from_datamodule(self, dm, *, fit_normalizers=True):
        digest = dm.manifest.digest
        if (
            self._source_manifest_digest is not None
            and self._source_manifest_digest != digest
        ):
            raise ValueError(
                "event checkpoint source manifest differs from current data"
            )
        if self.hparams.use_id_gap and dm.representation_cfg.schema_version != 2:
            raise ValueError(
                "per-ID context requires can_event representation schema_version=2"
            )
        if not fit_normalizers:
            # Public resume/test restores fitted buffers through Lightning after
            # component construction. Bind provenance now, without a transient fit.
            self._source_manifest_digest = digest
            return
        if self.hparams.use_id_gap and not len(self.timing_statistics):
            from graphids.data.context import fit_timing_statistics

            keys, statistics = fit_timing_statistics(
                dm.event_recordings.values(),
                min_support=self.hparams.timing_min_support,
            )
            device = self.timing_statistics.device
            self.timing_ids = torch.as_tensor(keys, device=device)
            self.timing_statistics = torch.as_tensor(statistics, device=device)
        if self.hparams.timing_scope == "vehicle" and not len(
            self.vehicle_timing_names
        ):
            from graphids.data.context import fit_vehicle_timing_statistics

            names, keys, statistics, fallbacks = fit_vehicle_timing_statistics(
                dm.event_recordings.values(),
                min_support=self.hparams.timing_min_support,
            )
            encoded = json.dumps(
                names, ensure_ascii=False, separators=(",", ":")
            ).encode()
            device = self.timing_statistics.device
            self.vehicle_timing_names = torch.tensor(
                list(encoded), dtype=torch.uint8, device=device
            )
            self.vehicle_timing_keys = torch.as_tensor(keys, device=device)
            self.vehicle_timing_statistics = torch.as_tensor(statistics, device=device)
            self.vehicle_timing_fallbacks = torch.as_tensor(fallbacks, device=device)
            self._timing_vehicle_lookup = {name: i for i, name in enumerate(names)}
        self._source_manifest_digest = digest

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Fitted supported IDs vary by source cohort; buffers are checkpoint-owned.
        if self.hparams.use_id_gap:
            keys = state_dict.get(prefix + "timing_ids")
            statistics = state_dict.get(prefix + "timing_statistics")
            if (
                keys is not None
                and statistics is not None
                and (
                    keys.ndim != 1
                    or statistics.shape != (len(keys) + 2, 4)
                    or not torch.isfinite(statistics).all()
                    or not (statistics[:, (0, 2, 3)] > 0).all()
                    or not ((keys >= 0) & (keys < 2**29)).all()
                    or not (keys[1:] > keys[:-1]).all()
                )
            ):
                raise ValueError("invalid fitted timing statistics in checkpoint")
            for name in ("timing_ids", "timing_statistics"):
                if prefix + name in state_dict:
                    getattr(self, name).resize_(state_dict[prefix + name].shape)
        if self.hparams.timing_scope == "vehicle":
            names = (
                "vehicle_timing_names",
                "vehicle_timing_keys",
                "vehicle_timing_statistics",
                "vehicle_timing_fallbacks",
            )
            if all(prefix + name in state_dict for name in names):
                encoded, keys, statistics, fallbacks = (
                    state_dict[prefix + name] for name in names
                )
                try:
                    if encoded.dtype != torch.uint8 or encoded.ndim != 1:
                        raise ValueError("invalid vocabulary encoding")
                    raw = bytes(encoded.detach().cpu().tolist())
                    vehicles = json.loads(raw.decode())
                    if (
                        not isinstance(vehicles, list)
                        or not vehicles
                        or any(not isinstance(v, str) or not v for v in vehicles)
                        or vehicles != sorted(set(vehicles))
                    ):
                        raise ValueError("invalid vehicle vocabulary")
                    if (
                        self._resume_vehicle_digest is not None
                        and hashlib.sha256(raw).hexdigest()
                        != self._resume_vehicle_digest
                    ):
                        raise ValueError(
                            "vehicle vocabulary differs from checkpoint contract"
                        )
                    if (
                        keys.dtype != torch.long
                        or keys.ndim != 1
                        or statistics.dtype != torch.float64
                        or fallbacks.dtype != torch.float64
                        or statistics.shape != (len(keys), 4)
                        or fallbacks.shape != (len(vehicles), 4)
                    ):
                        raise ValueError("invalid vehicle timing shapes")
                    if (
                        not ((keys >= 0) & (keys < len(vehicles) * 2**29)).all()
                        or not (keys[1:] > keys[:-1]).all()
                    ):
                        raise ValueError("invalid vehicle timing keys")
                    for table in (statistics, fallbacks):
                        if (
                            not torch.isfinite(table).all()
                            or not (table[:, (0, 2, 3)] > 0).all()
                        ):
                            raise ValueError("invalid vehicle timing scales")
                except (ValueError, TypeError, UnicodeError) as exc:
                    raise ValueError(
                        f"invalid fitted vehicle timing statistics: {exc}"
                    ) from exc
                self._timing_vehicle_lookup = {
                    name: i for i, name in enumerate(vehicles)
                }
                for name in names:
                    getattr(self, name).resize_(state_dict[prefix + name].shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @staticmethod
    def _normalize_gap(gaps, statistics):
        scale, center, spread, clip = statistics.unbind(-1)
        return (
            (torch.log1p(torch.minimum(gaps, clip) / scale) - center) / spread
        ).float()

    def _id_gap_features(self, batch):
        if self.hparams.timing_scope == "vehicle":
            vehicle = getattr(batch, "vehicle", "")
            if not isinstance(vehicle, str) or not vehicle:
                raise ValueError(
                    "vehicle timing requires explicit nonempty batch.vehicle metadata"
                )
            if not self._timing_vehicle_lookup:
                raise ValueError("vehicle timing normalizers are not fitted")
            vehicle_index = self._timing_vehicle_lookup.get(vehicle)
            if vehicle_index is not None:
                return self._vehicle_id_gap_features(batch, vehicle_index)
        context = batch.context
        supported = torch.zeros_like(context.seen)
        index = torch.ones_like(batch.ids)
        if len(self.timing_ids):
            position = torch.searchsorted(self.timing_ids, batch.ids).clamp_max(
                len(self.timing_ids) - 1
            )
            supported = (self.timing_ids[position] == batch.ids) & context.seen
            index = torch.where(supported, position + 2, index)
        gap = self._normalize_gap(context.gaps, self.timing_statistics[index])
        return torch.stack(
            (gap * context.seen, supported.float(), (~context.seen).float()), -1
        )

    def _vehicle_id_gap_features(self, batch, vehicle_index):
        context = batch.context
        supported = torch.zeros_like(context.seen)
        statistics = self.vehicle_timing_fallbacks[vehicle_index].expand(
            len(batch.ids), -1
        )
        if len(self.vehicle_timing_keys):
            keys = batch.ids + vehicle_index * 2**29
            position = torch.searchsorted(self.vehicle_timing_keys, keys).clamp_max(
                len(self.vehicle_timing_keys) - 1
            )
            supported = (self.vehicle_timing_keys[position] == keys) & context.seen
            statistics = torch.where(
                supported[:, None], self.vehicle_timing_statistics[position], statistics
            )
        gap = self._normalize_gap(context.gaps, statistics)
        return torch.stack(
            (gap * context.seen, supported.float(), (~context.seen).float()), -1
        )

    def fields(
        self, batch: CANEventBatch | _FrameFields
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode T frames as observations [T, 51] and headers [T, 35].

        Schema 1 omits the three same-ID timing fields, giving widths 48/32.
        Headers exclude payload and byte masks for the historical forecaster.
        """
        local = self.hparams.use_id_gap
        if local and batch.context is None:
            raise ValueError("batch lacks representation-v2 per-ID context")
        if self.hparams.use_id_gap and not len(self.timing_statistics):
            raise ValueError(
                "prepare timing statistics from verified-normal training data first"
            )
        bits = (
            (batch.ids[:, None] >> torch.arange(29, device=batch.ids.device)) & 1
        ).float()
        mask = torch.arange(8, device=batch.ids.device)[None] < batch.lengths[:, None]
        # Scaling is invertible for every byte and length; no message aggregates.
        header = [bits, batch.lengths[:, None].float() / 8, batch.times.float()]
        if self.hparams.use_id_gap:
            header.append(self._id_gap_features(batch))
        header = torch.cat(header, -1)
        fields = [batch.payload.float() / 255, mask.float(), header]
        return torch.cat(fields, -1), header

    def _routing(
        self, batch: CANEventBatch, state: EventGraphMambaState
    ) -> _ReadoutRouting:
        from graphids.data.events import prepare_routing

        route = batch.routing
        if route is not None and (
            route.recording,
            route.source_digest,
            route.row_start,
            route.event_ids,
            route.incoming_ids,
        ) != (
            batch.recording,
            batch.source_digest,
            batch.row_start,
            batch.routing_ids,
            state.ids,
        ):
            raise ValueError("prepared routing provenance/history mismatch")
        ids = (
            route.ids
            if route is not None
            else tuple(dict.fromkeys((*state.ids, *batch.routing_ids)))
        )
        # Guard capacity before the CPU helper allocates dense routing indices.
        if len(ids) > self.hparams.node_capacity:
            raise ValueError(
                "event node capacity exceeded; no IDs were silently evicted"
            )
        if len(ids) * len(batch.ids) > self.hparams.max_graph_tokens:
            raise ValueError("event graph capacity exceeded; use smaller event chunks")
        if route is None:
            route = prepare_routing(
                batch.recording,
                batch.source_digest,
                batch.row_start,
                batch.routing_ids,
                state.ids,
            )
        return _ReadoutRouting(route.ids, route.previous, route.own, route.final)

    @staticmethod
    def _gather_rows(bank, index):
        # index_select uses a dedicated index-add backward rather than the
        # generic multidimensional indexing gradient kernel (profiled bottleneck).
        return bank.index_select(0, index.reshape(-1)).reshape(
            *index.shape, bank.shape[-1]
        )

    def _graph_aggregate(self, h, banks, routes):
        """Attend to preceding per-ID states, tiled under 256 MiB per stream."""
        width = h.shape[-1]
        bank = torch.cat(banks)
        lengths = [len(b) for b in banks]
        # Each tile gathers from its own bank. Its backward therefore zeros only
        # that stream's gradient buffer, while projections remain batched.
        keys, values = self.key(bank).split(lengths), self.value(bank).split(lengths)
        queries = self.query(h)
        aggregates = []
        for query, key, value, route in zip(queries, keys, values, routes, strict=True):
            previous = torch.as_tensor(route.previous, device=h.device)
            # Two gathered banks plus attention/backward workspace per tile.
            bytes_per_node = 4 * width * h.element_size()
            tile = max(1, _GRAPH_WORKSPACE_BYTES // (len(route.ids) * bytes_per_node))
            tiles = []
            for lo in range(0, len(query), tile):
                index = previous[lo : lo + tile]
                mask = index >= 0
                index = index.clamp_min(0)
                k = self._gather_rows(key, index)
                logits = torch.bmm(k, query[lo : lo + tile, :, None]).squeeze(-1)
                logits = logits / math.sqrt(width)
                weights = logits.masked_fill(
                    ~mask, torch.finfo(logits.dtype).min
                ).softmax(-1)
                # Entirely empty history produces exactly zero aggregate.
                weights = weights * mask
                v = self._gather_rows(value, index)
                tiles.append(torch.bmm(weights[:, None], v).squeeze(1))
            aggregates.append(torch.cat(tiles))
        return torch.stack(aggregates)

    def _forecast_payload(self, h, header, states, banks, routes):
        """Forecast bytes using only preceding bus/ID states and current headers."""
        previous_ids = []
        for history, route in zip(banks, routes, strict=True):
            own = torch.as_tensor(route.own, device=h.device)
            previous_ids.append(
                self._gather_rows(history, own.clamp_min(0)) * (own >= 0)[:, None]
            )
        preceding = torch.stack(
            [
                s.previous_bus
                if s.previous_bus is not None
                else h.new_zeros(h.shape[-1])
                for s in states
            ]
        )
        previous_bus = torch.cat((preceding[:, None], h[:, :-1]), 1)
        payload = self.payload_head(
            torch.cat((previous_bus, torch.stack(previous_ids), header), -1)
        )
        return payload.reshape(*h.shape[:2], 8, 256)

    def _readout_batched(self, h, header, states, routes):
        """Classify temporal states with optional causal graph context."""
        banks = [
            torch.cat(
                (
                    s.nodes if s.nodes is not None else h.new_empty((0, h.shape[-1])),
                    current,
                )
            )
            for s, current in zip(states, h, strict=True)
        ]
        if self.hparams.use_graph_context:
            aggregate = self._graph_aggregate(h, banks, routes)
            z = self.graph_norm(
                h
                + torch.sigmoid(self.graph_gate(torch.cat((h, aggregate), -1)))
                * aggregate
            )
        else:
            z = self.graph_norm(h)
        classification = self.classifier(z).squeeze(-1)
        outputs = [dict(classification_logits=c) for c in classification]
        if self.hparams.execution_mode == "full":
            payload = self._forecast_payload(h, header, states, banks, routes)
            for output, logits in zip(outputs, payload, strict=True):
                output["payload_logits"] = logits
        nodes = [
            self._gather_rows(history, torch.as_tensor(route.final, device=h.device))
            for history, route in zip(banks, routes, strict=True)
        ]
        return outputs, nodes

    def forward(self, batch: CANEventBatch) -> dict[str, torch.Tensor]:
        """Encode a stateless physical slice; use scan to carry recording history."""
        # Stateless execution intentionally accepts arbitrary physical slices.
        # Prepared routes describe recording-prefix history, which is absent here.
        outputs, _ = self._execute(
            [replace(batch, routing=None)], [EventGraphMambaState()], detach=False
        )
        return outputs[0]

    def _validate_state(self, batch, state):
        if state.recording:
            if (state.recording, state.source_digest) != (
                batch.recording,
                batch.source_digest,
            ):
                raise ValueError("event state belongs to another recording/source")
            if (
                self.hparams.timing_scope == "vehicle"
                and state.vehicle != batch.vehicle
            ):
                raise ValueError("event state belongs to another vehicle normalizer")
        elif batch.row_start != 0:
            raise ValueError("a new event stream must start at physical row zero")
        if state.next_row != batch.row_start:
            raise ValueError(
                "event stream is not contiguous: duplicate or missing rows"
            )
        first_timestamp = (
            batch.host_timestamps[0]
            if batch.host_timestamps
            else float(batch.timestamps[0])
        )
        if first_timestamp < state.last_timestamp:
            raise ValueError("event stream clock decreased")

    def scan(
        self,
        batches: list[CANEventBatch],
        states: list[EventGraphMambaState] | None = None,
        *,
        detach: bool = False,
    ) -> tuple[list[dict[str, torch.Tensor]], list[EventGraphMambaState]]:
        """Differentiable equal-length independent streams, with explicit state.

        B batches of T frames produce B classification-logit tensors [T].
        Full execution also returns payload logits [T, 8, 256] per stream.
        Detach only returned learned history for truncated backpropagation;
        current chunk outputs retain their complete parameter gradients.
        """
        states = (
            states if states is not None else [EventGraphMambaState() for _ in batches]
        )
        if (
            not batches
            or any(len(b.ids) == 0 for b in batches)
            or len(states) != len(batches)
            or len({len(b.ids) for b in batches}) != 1
        ):
            raise ValueError("scan requires one state per equal-length stream")
        if len({(b.recording, b.source_digest) for b in batches}) != len(batches):
            raise ValueError("independent streams must name distinct recordings")
        for batch, state in zip(batches, states, strict=True):
            self._validate_state(batch, state)
        return self._execute(batches, states, detach=detach)

    def _execute(self, batches, states, *, detach):
        routes = [self._routing(b, s) for b, s in zip(batches, states, strict=True)]
        # Encode all independent frames in a single field/projection operation.
        packed = _FrameFields(
            ids=torch.cat([b.ids for b in batches]),
            lengths=torch.cat([b.lengths for b in batches]),
            times=torch.cat([b.times for b in batches]),
            payload=torch.cat([b.payload for b in batches]),
        )
        if self.hparams.use_id_gap:
            from graphids.data.events import EventLocalContext

            if any(b.context is None for b in batches):
                raise ValueError("batch lacks representation-v2 per-ID context")
            packed.context = EventLocalContext(
                gaps=torch.cat([b.context.gaps for b in batches]),
                seen=torch.cat([b.context.seen for b in batches]),
            )
        if self.hparams.timing_scope == "vehicle":
            pieces = [self.fields(b) for b in batches]
            fields, header = (torch.cat([p[i] for p in pieces]) for i in (0, 1))
        else:
            fields, header = self.fields(packed)
        h = self.input_proj(fields).reshape(len(batches), len(batches[0].ids), -1)
        header = header.reshape(len(batches), len(batches[0].ids), -1)
        caches = []
        for i, (norm, block) in enumerate(zip(self.norms, self.temporal, strict=True)):
            incoming = [
                s.caches[i]
                if s.caches
                else block.allocate_inference_cache(1, h.shape[1])
                for s in states
            ]
            conv, memory = (torch.cat([c[j] for c in incoming]) for j in range(2))
            out, conv, memory = mamba_chunk(
                block,
                norm(h),
                conv,
                memory,
                official=self.hparams.backend == "official",
                differentiable_state=not detach,
            )
            caches.append((conv, memory))
            h = h + self.dropout(out)
        outputs, nodes_by_stream = self._readout_batched(h, header, states, routes)
        following = []
        for i, batch in enumerate(batches):
            ids, nodes = routes[i].ids, nodes_by_stream[i]

            def learn(x):
                return x.detach() if detach else x

            following.append(
                EventGraphMambaState(
                    batch.recording,
                    batch.source_digest,
                    batch.row_start + len(batch.ids),
                    batch.host_timestamps[-1]
                    if batch.host_timestamps
                    else float(batch.timestamps[-1]),
                    [(learn(c[i : i + 1]), learn(m[i : i + 1])) for c, m in caches],
                    ids,
                    learn(nodes),
                    learn(h[i, -1]) if self.hparams.execution_mode == "full" else None,
                    batch.vehicle if self.hparams.timing_scope == "vehicle" else "",
                )
            )
        return outputs, following

    @torch.no_grad()
    def stream(
        self, batch: CANEventBatch, state: EventGraphMambaState | None = None
    ) -> tuple[dict[str, torch.Tensor], EventGraphMambaState]:
        """Score one chronological stream in eval mode without gradients."""
        if self.training:
            raise ValueError("stream requires eval mode")
        outputs, states = self.scan(
            [batch], [state or EventGraphMambaState()], detach=True
        )
        return outputs[0], states[0]

    def loss_sums(
        self, output: dict[str, torch.Tensor], batch: CANEventBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return classification sum/count and eligible normal-byte sum/count."""
        return self.batched_loss_sums([output], [batch])

    def batched_loss_sums(
        self, outputs: list[dict[str, torch.Tensor]], batches: list[CANEventBatch]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One classification reduction and one eligible normal-byte reduction."""
        return self._loss_sums(outputs, batches)

    @staticmethod
    def _payload_nll(logits, payload):
        """Unmasked categorical byte losses, shaped [frames, 8]."""
        return F.cross_entropy(
            logits.flatten(0, 1), payload.long().flatten(), reduction="none"
        ).reshape(-1, 8)

    def _loss_sums(self, outputs, batches, *, payload_nll=None):
        """Reduce objectives, optionally reusing one byte-loss tensor per batch."""
        logits = torch.cat([o["classification_logits"] for o in outputs])
        labels = torch.cat([b.labels for b in batches])
        scored = torch.cat([b.scored for b in batches])
        known = scored & (labels >= 0)
        cls = (
            F.binary_cross_entropy_with_logits(
                logits,
                labels.clamp_min(0).float(),
                reduction="none",
                pos_weight=logits.new_tensor(self.hparams.positive_weight),
            )
            * known
        ).sum()
        if self.hparams.execution_mode == "classifier_only":
            return (
                cls,
                known.sum(),
                logits.new_zeros(()),
                known.new_zeros((), dtype=torch.long),
            )
        eligible = [
            (i, o, b)
            for i, (o, b) in enumerate(zip(outputs, batches, strict=True))
            if b.verified_normal and b.payload_length_verified
        ]
        # Preserve a connected zero even when the entire objective is masked.
        payload = sum(
            (o["payload_logits"].reshape(-1)[:1].sum() * 0 for o in outputs),
            logits.new_zeros(()),
        )
        count = torch.zeros((), dtype=torch.long, device=logits.device)
        if eligible:
            lengths = torch.cat([b.lengths for _, _, b in eligible])
            selected = torch.cat([b.scored for _, _, b in eligible])
            valid = (
                torch.arange(8, device=logits.device)[None] < lengths[:, None]
            ) & selected[:, None]
            if payload_nll is None:
                nll = self._payload_nll(
                    torch.cat([o["payload_logits"] for _, o, _ in eligible]),
                    torch.cat([b.payload for _, _, b in eligible]),
                )
            else:
                nll = torch.cat([payload_nll[i] for i, _, _ in eligible])
            payload = payload + (nll * valid).sum()
            count = valid.sum()
        return cls, known.sum(), payload, count

    def losses(
        self, output: dict[str, torch.Tensor], batch: CANEventBatch
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the weighted objective and separately normalized active losses."""
        return self._normalize_loss_sums(self.loss_sums(output, batch))

    def _normalize_loss_sums(self, sums):
        cls, nc, payload, npayload = sums
        cls, payload = cls / nc.clamp_min(1), payload / npayload.clamp_min(1)
        parts = dict(classification=cls)
        if self.hparams.execution_mode == "full":
            parts["payload"] = payload
        return self._objective_loss(cls, payload), parts

    def _objective_loss(self, classification, payload):
        # Omit disabled branches entirely so AdamW receives no gradients for
        # their private parameters and cannot decay or update those heads.
        if self.hparams.classification_weight == 0:
            return self.hparams.payload_weight * payload
        loss = self.hparams.classification_weight * classification
        if self.hparams.payload_weight > 0:
            loss = loss + self.hparams.payload_weight * payload
        return loss

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return batch.to(device, non_blocking=True)

    def on_fit_start(self):
        if self.hparams.ema_decay is not None:
            if self._ema is None:
                from .ema import ParameterEMA

                self._ema = ParameterEMA(self, self.hparams.ema_decay)
            self._ema.to_model(self)

    def on_train_epoch_start(self):
        if self.trainer.accumulate_grad_batches != 1:
            raise ValueError(
                "use data.effective_batch_events for objective-normalized accumulation"
            )
        self._training_states = {}
        self._training_coverage = {}
        self._expected_training_coverage = {
            key: recording.count
            for key, recording in self.trainer.datamodule.event_recordings.items()
            if recording.recording.role == "train_query"
        }
        self._training_totals = next(self.parameters()).new_zeros(
            4, dtype=torch.float64
        )
        self._epoch_complete = False

    def training_step(self, window, batch_idx):
        optimizer = self.optimizers()
        optimizer.zero_grad(set_to_none=True)
        update = (
            self.hparams.classification_weight > 0 and window.classification_targets > 0
        ) or (self.hparams.payload_weight > 0 and window.payload_targets > 0)
        cls_total = next(self.parameters()).new_zeros(())
        payload_total = cls_total.clone()
        for group_index, batches in enumerate(window.groups):
            incoming = [
                self._training_states.get(b.recording, EventGraphMambaState())
                for b in batches
            ]
            outputs, states = self.scan(batches, incoming, detach=True)
            for batch, state in zip(batches, states, strict=True):
                if batch.row_start != self._training_coverage.get(batch.recording, 0):
                    raise ValueError("duplicate/missing scored training rows")
                self._training_coverage[batch.recording] = state.next_row
                if batch.recording_end:
                    self._training_states.pop(batch.recording, None)
                else:
                    self._training_states[batch.recording] = state
            cls, nc, payload, npayload = self.batched_loss_sums(outputs, batches)
            self._training_totals += torch.stack((cls, nc, payload, npayload)).detach()
            nc_denom, np_denom = (
                window.loss_denominators[group_index]
                if window.loss_denominators is not None
                else (
                    max(1, window.classification_targets),
                    max(1, window.payload_targets),
                )
            )
            cls = cls / nc_denom
            payload = payload / np_denom
            cls_total += cls.detach()
            payload_total += payload.detach()
            if self._gradient_observer is not None:
                self._gradient_observer.observe(
                    self.hparams.classification_weight * cls,
                    self.hparams.payload_weight * payload,
                )
            if update:
                self.manual_backward(self._objective_loss(cls, payload))
        if self._gradient_observer is not None:
            self._gradient_observer.finish(
                self, window, batch_idx, cls_total, payload_total
            )
        # Preserve coverage/state traversal even on windows with no active
        # targets, without advancing Adam momentum or applying weight decay.
        if update:
            self.clip_gradients(
                optimizer, gradient_clip_val=1.0, gradient_clip_algorithm="norm"
            )
            optimizer.step()
            if self._ema is not None:
                self._ema.update(self)
        self._epoch_complete = (
            batch_idx + 1 == self.trainer.num_training_batches
            and self._training_coverage == self._expected_training_coverage
            and not self._training_states
        )
        # Publish before epoch-end checkpoint and reporting callbacks.
        if self._epoch_complete:
            cls, nc, payload, npayload = self._training_totals
            totals = {
                "train/classification": cls / nc.clamp_min(1),
                "train/classification_targets": nc,
            }
            if self.hparams.execution_mode == "full":
                totals.update(
                    {
                        "train/payload": payload / npayload.clamp_min(1),
                        "train/payload_targets": npayload,
                    }
                )
            self.log_dict(
                totals,
                on_step=False,
                on_epoch=True,
                batch_size=1,
            )
        return self._objective_loss(cls_total, payload_total)

    def on_train_epoch_end(self):
        if not self._epoch_complete:
            raise ValueError(
                "incomplete event training epoch; refusing an epoch checkpoint"
            )
        self._epoch_complete = True

    def _start_scores(self):
        self._stream_state, self._scores = None, None
        self._ema_stream_state, self._ema_scores = None, None

    def on_validation_epoch_start(self):
        self._start_scores()

    def on_test_epoch_start(self):
        self._start_scores()

    def _evaluate(self, batch, prefix):
        if batch.row_start == 0:
            self._stream_state = None
        output, self._stream_state = self.stream(batch, self._stream_state)
        self._publish_output(batch, output, prefix)
        if self.hparams.ema_decay is not None:
            if self._ema is None:
                raise ValueError("EMA evaluation requires fitted or restored EMA state")
            if batch.row_start == 0:
                self._ema_stream_state = None
            with self._ema.applied(self):
                output, self._ema_stream_state = self.stream(
                    batch, self._ema_stream_state
                )
            self._publish_output(batch, output, prefix, ema=True)

    def _publish_output(self, batch, output, prefix, *, ema=False):
        metric_prefix = f"{prefix}_ema" if ema else prefix
        publish = not self.trainer.sanity_checking and self.trainer.is_global_zero
        byte_losses = (
            [self._payload_nll(output["payload_logits"], batch.payload)]
            if publish and self.hparams.execution_mode == "full"
            else None
        )
        _, parts = self._normalize_loss_sums(
            self._loss_sums([output], [batch], payload_nll=byte_losses)
        )
        self.log_dict(
            {f"{metric_prefix}/{k}": v for k, v in parts.items()},
            batch_size=len(batch.ids),
        )
        if not publish:
            return
        scores = self._ema_scores if ema else self._scores
        if scores is None:
            artifacts = Path(self.trainer.default_root_dir) / "artifacts"
            scores = EventScores(
                (artifacts / "ema" if ema else artifacts)
                / f"{prefix}-events-epoch{self.current_epoch:04d}",
                heads=("classification",)
                if self.hparams.execution_mode == "classifier_only"
                else ("classification", "payload"),
            )
            if ema:
                self._ema_scores = scores
            else:
                self._scores = scores
        if byte_losses is None:
            anomaly = torch.full_like(output["classification_logits"], float("nan"))
            supported = torch.zeros_like(batch.ids, dtype=torch.bool)
        else:
            mask = (
                torch.arange(8, device=batch.ids.device)[None] < batch.lengths[:, None]
            )
            mask &= batch.payload_length_verified
            anomaly = (byte_losses[0] * mask).sum(-1) / mask.sum(-1).clamp_min(1)
            supported = mask.any(-1)
        values = (
            torch.stack(
                (
                    batch.timestamps,
                    batch.ids,
                    batch.labels,
                    output["classification_logits"].sigmoid(),
                    anomaly,
                    supported,
                ),
                -1,
            )
            .double()
            .cpu()
            .numpy()
        )
        scores.write(
            values,
            recording=batch.recording,
            source_digest=batch.source_digest,
            row_start=batch.row_start,
        )

    def validation_step(self, batch, batch_idx):
        self._evaluate(batch, "val")

    def test_step(self, batch, batch_idx):
        self._evaluate(batch, "test")

    def _finish_scores(self, prefix):
        if self._scores is None and self._ema_scores is None:
            return
        expected = {
            key: recording.count
            for key, recording in self.trainer.datamodule.event_recordings.items()
            if recording.recording.role == "val_query"
        }
        for attribute, metric_prefix in (
            ("_scores", prefix),
            ("_ema_scores", f"{prefix}_ema"),
        ):
            scores = getattr(self, attribute)
            if scores is not None:
                for name, value in scores.finish(expected).items():
                    self.log(
                        f"{metric_prefix}/{name}",
                        float("nan") if value is None else value,
                    )
                setattr(self, attribute, None)

    def on_validation_epoch_end(self):
        self._finish_scores("val")

    def on_test_epoch_end(self):
        self._finish_scores("test")

    def on_save_checkpoint(self, checkpoint):
        import random

        if self.hparams.ema_decay is not None:
            if self._ema is None:
                raise ValueError("cannot checkpoint missing EMA state")
            checkpoint["event_ema_state"] = self._ema.state_dict()

        if self.hparams.use_id_gap and not len(self.timing_statistics):
            raise ValueError("cannot checkpoint unfitted timing statistics")
        if not self._epoch_complete:
            raise ValueError(
                "mid-epoch checkpoint unsupported; save after complete recording coverage"
            )
        checkpoint["event_input_contract"] = dict(
            schema_version=self.hparams.schema_version,
            source_manifest_digest=self._source_manifest_digest,
            model_config=dict(self.hparams),
            epoch_boundary=True,
            data_config=self._data_identity() if self._trainer is not None else None,
        )
        if self.hparams.timing_scope == "vehicle":
            if not self._timing_vehicle_lookup:
                raise ValueError(
                    "cannot checkpoint unfitted vehicle timing normalizers"
                )
            checkpoint["event_input_contract"]["timing_vehicle_vocabulary_sha256"] = (
                hashlib.sha256(
                    bytes(self.vehicle_timing_names.detach().cpu().tolist())
                ).hexdigest()
            )
        numpy_state = np.random.get_state()
        checkpoint["event_rng_state"] = dict(
            python=random.getstate(),
            numpy=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        )

    def _data_identity(self):
        dm = self.trainer.datamodule
        identity = {
            name: getattr(dm, name)
            for name in (
                "chunk_events",
                "stream_batch_size",
                "effective_batch_events",
            )
        }
        if self.hparams.schema_version >= 2:
            identity["representation_schema"] = dm.representation_cfg.schema_version
        if dm.training_schedule != "recording":
            identity["training_schedule"] = dm.training_schedule
            identity["loss_weighting"] = "recording_window_reference_v1"
        return identity

    def on_train_start(self):
        contract = self._resume_contract
        if contract and contract.get("data_config") != self._data_identity():
            raise ValueError("checkpoint training data configuration differs")
        rng = self._resume_rng
        if rng:
            import random

            random.setstate(rng["python"])
            ns = rng["numpy"]
            np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), *ns[2:]))
            torch.set_rng_state(rng["torch"].cpu())
            if rng["cuda"]:
                torch.cuda.set_rng_state_all(rng["cuda"])

    def on_load_checkpoint(self, checkpoint):
        contract = checkpoint.get("event_input_contract", {})
        if contract.get("schema_version") != self.hparams.schema_version:
            raise ValueError(
                "checkpoint lacks event input identity; snapshot weights are incompatible"
            )
        if (
            self._source_manifest_digest is not None
            and self._source_manifest_digest != contract["source_manifest_digest"]
        ):
            raise ValueError(
                "event checkpoint source manifest differs from current data"
            )
        if not contract.get("epoch_boundary", False):
            raise ValueError(
                "mid-epoch/legacy resume unsupported; use an epoch-boundary event checkpoint"
            )
        saved_config = dict(contract.get("model_config", {}))
        if saved_config.get("execution_mode", "full") != self.hparams.execution_mode:
            raise ValueError(
                "checkpoint execution mode differs; cross-mode resume is unsupported"
            )
        saved_config = EventGraphMambaConfig.model_validate(saved_config).model_dump(
            exclude={"type"}
        )
        if saved_config != dict(self.hparams):
            raise ValueError("checkpoint model configuration differs")
        if self.hparams.ema_decay is not None:
            from .ema import ParameterEMA

            self._ema = ParameterEMA(self, self.hparams.ema_decay)
            self._ema.load_state_dict(checkpoint.get("event_ema_state"))
            if self._ema.updates != checkpoint.get("global_step"):
                raise ValueError("EMA update count differs from optimizer steps")
        elif "event_ema_state" in checkpoint:
            raise ValueError("EMA state supplied to EMA-disabled model")
        if self.hparams.timing_scope == "vehicle":
            digest = contract.get("timing_vehicle_vocabulary_sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("checkpoint lacks vehicle timing vocabulary identity")
            self._resume_vehicle_digest = digest
        self._resume_contract = contract
        self._resume_rng = checkpoint.get("event_rng_state")
        self._source_manifest_digest = contract["source_manifest_digest"]

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
