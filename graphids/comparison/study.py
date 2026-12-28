"""Configuration, immutable source studies and shared-model construction."""

from __future__ import annotations

import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from graphids._fs import atomic_write_json, file_hash
from graphids.artifacts import link, verify_link
from graphids.comparison.methods import SourceMethod
from graphids.data.recordings import CANRecordingManifest

METHODS = tuple(method.value for method in SourceMethod)


class SharedComparisonConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_manifest: str
    cache_root: str
    datasets: list[str] = Field(min_length=1)
    corpus_by_dataset: dict[str, str]
    methods: list[SourceMethod] = Field(
        default_factory=lambda: [
            SourceMethod.histogram,
            SourceMethod.gru,
            SourceMethod.graph_mamba,
        ],
        min_length=1,
    )
    seeds: list[int] = Field(default_factory=lambda: [42], min_length=1)
    epochs: int = Field(default=100, ge=1)
    chunk_events: int = Field(default=16384, ge=1, le=65536)
    effective_batch_events: int = Field(default=65536, ge=1)
    width: int = Field(default=128, ge=1)
    layers: int = Field(default=2, ge=1)
    dropout: float = Field(default=0.1, ge=0, lt=1)
    learning_rate: float = Field(default=1e-4, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    timing_min_support: int = Field(default=32, ge=1)
    graph_backend: Literal["official", "reference"] = "official"
    tree_iterations: int = Field(default=100, ge=1)
    tree_learning_rate: float = Field(default=0.1, gt=0)
    normal_fpr: float = Field(default=1e-4, ge=0, lt=1)

    @model_validator(mode="after")
    def validate_population(self):
        if len(self.seeds) != len(set(self.seeds)) or len(self.datasets) != len(
            set(self.datasets)
        ):
            raise ValueError("seeds and source datasets must be unique")
        if len(self.methods) != len(set(self.methods)):
            raise ValueError("comparison methods must be unique")
        if any(not self.corpus_by_dataset.get(dataset) for dataset in self.datasets):
            raise ValueError("source dataset corpus identities required")
        if self.chunk_events > self.effective_batch_events:
            raise ValueError("chunk exceeds optimizer accumulation window")
        return self


def prepare(config, output):
    from graphids.data.events import COLUMNS, recording_digest
    from graphids.exp.provenance import dependency_versions, snapshot_source

    cfg = SharedComparisonConfig.model_validate_json(config.read_text())
    raw = CANRecordingManifest.load(cfg.source_manifest, verify_files=False)
    source = CANRecordingManifest(
        tuple(
            r
            for r in raw.records
            if r.dataset in cfg.datasets and r.role.startswith(("train_", "val_"))
        ),
        provenance_reviewed=True,
    )
    source.validate(verify_files=False)
    train = [r for r in source.records if r.role == "train_query"]
    selection = [r for r in source.records if r.role == "val_query"]
    if len({r.vehicle for r in train}) < 2 or not selection:
        raise ValueError(
            "at least two source vehicles and selection recordings required"
        )
    if {r.vehicle for r in selection} - {r.vehicle for r in train}:
        raise ValueError(
            "source selection must not silently introduce held-out vehicles"
        )
    families = json.loads(Path(cfg.source_manifest).read_text())["attack_families"]
    inputs, caches, rows = [], {}, []
    for rec in train + selection:
        if not rec.labels_verified or not rec.payload_length_verified:
            raise ValueError(
                f"verified frame labels/payload lengths required: {rec.key}"
            )
        identity = link(rec.path)
        if identity["sha256"] != rec.sha256:
            raise ValueError(f"source recording changed: {rec.key}")
        inputs.append(identity)
        digest = recording_digest(rec)
        cache = Path(cfg.cache_root) / f"event-v1-{digest}"
        metadata = json.loads((cache / "metadata.json").read_text())
        if metadata["digest"] != digest or metadata["recording"] != json.loads(
            json.dumps(asdict(rec))
        ):
            raise ValueError(f"cache identity differs: {rec.key}")
        files = [
            link(cache / "metadata.json"),
            *[link(cache / f"{n}.npy") for n in COLUMNS],
        ]
        labels = np.load(cache / "labels.npy", mmap_mode="r", allow_pickle=False)
        if len(labels) != metadata["count"] or not np.isin(labels, (-1, 0, 1)).all():
            raise ValueError(f"invalid source coverage/labels: {rec.key}")
        if rec.verified_normal and np.any(labels != 0):
            raise ValueError("normal provenance conflicts with labels")
        caches[rec.key] = dict(
            path=str(cache), count=len(labels), digest=digest, artifacts=files
        )
        rows.append(
            dict(
                recording=rec.key,
                vehicle=rec.vehicle,
                dataset=rec.dataset,
                role=rec.role,
                family=families[rec.key],
                count=len(labels),
                positives=int((labels == 1).sum()),
                negatives=int((labels == 0).sum()),
            )
        )
    for role in ("train_query", "val_query"):
        role_rows = [r for r in rows if r["role"] == role]
        if not any(r.verified_normal and r.role == role for r in source.records):
            raise ValueError(
                "verified-normal training and selection recordings required"
            )
        if not sum(r["positives"] for r in role_rows) or not sum(
            r["negatives"] for r in role_rows
        ):
            raise ValueError("both classes required in training and source selection")
    output.mkdir(parents=True, exist_ok=False)
    snapshot = snapshot_source(output / "source")
    frozen_manifest = asdict(source) | dict(
        attack_families={r.key: families[r.key] for r in train + selection}
    )
    atomic_write_json(output / "source-manifest.json", frozen_manifest)
    cfg = cfg.model_copy(
        update={"source_manifest": str(output / "source-manifest.json")}
    )
    atomic_write_json(output / "config.json", cfg.model_dump(mode="json"))
    atomic_write_json(output / "dependencies.json", dependency_versions())
    protocol = dict(
        status="prepared",
        source_manifest_digest=source.digest,
        config=link(output / "config.json"),
        dependencies=link(output / "dependencies.json"),
        manifest=link(output / "source-manifest.json"),
        implementation=snapshot.hashes,
        inputs=inputs,
        caches=caches,
        population=rows,
        methods=cfg.methods,
        seeds=cfg.seeds,
        selection="Neural: earliest maximum aggregate source-selection AP. Histogram: fixed predeclared tree count, no internal random validation/early stopping.",
        feature_contract="51 identical per-frame fields; pooled timing fitted on verified-normal train_query only; no vehicle identity as a feature.",
        training="All known-label source frames; ordinary unweighted BCE/log loss; no class resampling. Neural history resets per recording/epoch and detaches per chunk.",
        endpoints="Non-DoS AP, family/recording/vehicle AP, recall and all-negative/verified-normal FP at source-normal-calibrated 0.01% FPR; frame endpoints only.",
        transfer="Separate frozen and target-normal-calibrated thresholds; neural weights and timing features never adapt. Held-out vehicle and held-out corpus assessed separately.",
        interpretation="Source development only until a separately reviewed acquisition roster is ready. One corpus is not a multi-corpus experiment.",
        approved_evaluation_recordings=0,
        storage="Shared read-only event cache; temporary tree feature matrices removed after fitting; only best neural scores/checkpoint plus latest checkpoint retained.",
    )
    atomic_write_json(output / "study.json", protocol)
    atomic_write_json(
        output / "assessment-roster-template.json",
        dict(
            schema_version=1,
            source_manifest_digest=source.digest,
            reviewer="",
            review_evidence=[],
            source_groups={},
            records=[],
        ),
    )
    return protocol


def load_study(root, *, verify_data=False):
    protocol = json.loads((root / "study.json").read_text())
    cfg = SharedComparisonConfig.model_validate_json(
        verify_link(protocol["config"]).read_text()
    )
    dependencies = json.loads(verify_link(protocol["dependencies"]).read_text())
    for package in ("numpy", "torch", "scikit-learn", "scipy", "lightning"):
        if importlib.metadata.version(package) != dependencies[package]:
            raise ValueError(f"frozen dependency version differs: {package}")
    source = CANRecordingManifest.load(
        verify_link(protocol["manifest"]), verify_files=False
    )
    if source.digest != protocol["source_manifest_digest"]:
        raise ValueError("frozen source manifest differs")
    for name, digest in protocol["implementation"].items():
        if file_hash(root / "source" / name) != digest:
            raise ValueError(f"frozen implementation differs: {name}")
    if verify_data:
        for entry in protocol["inputs"]:
            verify_link(entry)
        for cache in protocol["caches"].values():
            for entry in cache["artifacts"]:
                verify_link(entry)
    return cfg, source, protocol


def source_events(protocol):
    from graphids.data.events import EventRecording

    return {
        k: EventRecording(Path(v["path"]), local_context=True)
        for k, v in protocol["caches"].items()
    }


def build_neural(method, cfg, timing_ids, statistics, device):
    import torch

    if method == "gru":
        from graphids.models.causal_gru import CausalGRU

        net = CausalGRU(width=cfg.width, layers=cfg.layers, dropout=cfg.dropout)
    else:
        from graphids.models.event_graph_mamba import EventGraphMamba

        net = EventGraphMamba(
            width=cfg.width,
            layers=cfg.layers,
            dropout=cfg.dropout,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            backend=cfg.graph_backend,
            payload_weight=0,
            execution_mode="classifier_only",
            schema_version=2,
            use_id_gap=True,
            timing_min_support=cfg.timing_min_support,
            use_graph_context=method != "graph_mamba_no_graph",
        )
        net.timing_ids = torch.as_tensor(timing_ids)
        net.timing_statistics = torch.as_tensor(statistics)
    return net.to(device)


def load_model(method, cfg, model, timing, device):
    """Load hash-bound selected weights and their saved timing profile.

    The caller checks study/roster admission before this boundary. Loading never
    reconstructs or refits timing statistics. Execution-guard amendments remain
    owned by assessment.
    """
    with np.load(verify_link(timing), allow_pickle=False) as profile:
        ids, statistics = profile["ids"], profile["statistics"]
    path = verify_link(model)
    if method == "histogram":
        import pickle

        with path.open("rb") as handle:
            net = pickle.load(handle)
    else:
        import torch

        net = build_neural(method, cfg, ids, statistics, device)
        net.load_state_dict(
            torch.load(path, map_location=device, weights_only=False)["state_dict"]
        )
    return net, ids, statistics


def report_study(root):
    cfg, _, protocol = load_study(root)
    runs, missing = [], []
    for method in cfg.methods:
        for seed in cfg.seeds:
            path = root / f"{method}-seed{seed}" / "report.json"
            if path.exists():
                result = json.loads(path.read_text())
                if result["study"] != link(root / "study.json"):
                    raise ValueError("run study identity differs")
                runs.append(result)
            else:
                missing.append(dict(method=method, seed=seed))
    result = dict(
        status="complete" if not missing else "incomplete",
        phase="source_development",
        runs=runs,
        missing=missing,
        population=protocol["population"],
        independent_evaluation="not_ready; no approved roster in initial preparation",
    )
    atomic_write_json(root / "comparison.json", result)
    return result
