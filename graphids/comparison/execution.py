"""Shared causal execution, row-aligned scores and population measurements."""

from __future__ import annotations

import numpy as np

from graphids.artifacts import link, verify_link
from graphids.data.frame_features import frame_features
from graphids.metrics import frame_metrics


def forward_chunk(
    method,
    net,
    events,
    start,
    stop,
    timing_ids,
    statistics,
    device,
    state=None,
    *,
    detach=False,
):
    """Return neural logits and continuation state for one physical frame slice.

    Both training and inference carry state to recording end. Training detaches
    the continuation at chunk boundaries; inference uses the caller's no-grad
    context. The graph and GRU retain their distinct state representations.
    """
    import torch

    if method in ("graph_mamba", "graph_mamba_no_graph"):
        batch = events.batch(start, stop).to(device)
        outputs, states = net.scan(
            [batch], None if state is None else [state], detach=detach
        )
        return outputs[0]["classification_logits"], states[0]
    features = frame_features(events, start, stop, timing_ids, statistics)
    logits, state = net(torch.from_numpy(features)[None].to(device), state)
    return logits[0], state.detach() if detach else state


def save_scores(directory, events, scores):
    """Publish physical-row score vectors and their exact recording coverage."""
    directory.mkdir(exist_ok=True)
    coverage = []
    for number, (key, event) in enumerate(events.items()):
        path = directory / f"{number:03d}.npy"
        np.save(path, scores[key], allow_pickle=False)
        coverage.append(
            dict(
                recording=key,
                digest=event.digest,
                row_start=0,
                count=event.count,
                artifact=link(path),
            )
        )
    return coverage


def load_scores(coverage, events):
    """Open hash-bound float32 scores only for their exact physical recording."""
    if (
        coverage["recording"] != events.recording.key
        or coverage["row_start"] != 0
        or coverage["count"] != events.count
        or coverage["digest"] != events.digest
    ):
        raise ValueError("score row identity differs")
    values = np.load(
        verify_link(coverage["artifact"]), mmap_mode="r", allow_pickle=False
    )
    if (
        values.dtype != np.float32
        or values.shape != (events.count,)
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite aligned float32 score vector required")
    return values


def score_recording(
    method, net, events, cfg, timing_ids, statistics, device, *, row_limit=None
):
    """Score a recording or its bounded prefix with identical chunk/state rules."""
    import torch

    count = events.count if row_limit is None else min(events.count, row_limit)
    if count < 1:
        raise ValueError("model scoring requires positive exposure")
    score = np.empty(count, dtype=np.float32)
    state = None
    if method != "histogram":
        net.eval()
    with torch.no_grad():
        for start in range(0, count, cfg.chunk_events):
            stop = min(start + cfg.chunk_events, count)
            if method == "histogram":
                features = frame_features(events, start, stop, timing_ids, statistics)
                score[start:stop] = net.predict_proba(features)[:, 1]
            else:
                logits, state = forward_chunk(
                    method,
                    net,
                    events,
                    start,
                    stop,
                    timing_ids,
                    statistics,
                    device,
                    state,
                )
                score[start:stop] = logits.sigmoid().cpu().numpy()
    return score


def population_metrics(
    records, scores, families, *, thresholds=None, corpus_by_dataset=None
):
    labels = np.concatenate([e.arrays["labels"] for e in records.values()])
    values = np.concatenate([scores[k] for k in records])
    normal = np.concatenate(
        [np.full(e.count, e.recording.verified_normal) for e in records.values()]
    )
    family = np.concatenate(
        [np.full(e.count, families[k], dtype=object) for k, e in records.items()]
    )
    result = dict(
        aggregate=frame_metrics(values, labels),
        non_dos=frame_metrics(values[family != "dos"], labels[family != "dos"]),
        by_recording={},
        by_vehicle={},
        by_family={},
        normal_frames=int(normal.sum()),
    )
    for key, events in records.items():
        result["by_recording"][key] = frame_metrics(
            scores[key],
            events.arrays["labels"],
            threshold=thresholds[events.recording.vehicle]
            if thresholds is not None
            else None,
        )
    groupings = [
        ("by_vehicle", [e.recording.vehicle for e in records.values()]),
        ("by_family", [families[k] for k in records]),
    ]
    if corpus_by_dataset is not None:
        groupings.append(
            (
                "by_corpus",
                [corpus_by_dataset[e.recording.dataset] for e in records.values()],
            )
        )
        result["by_corpus"] = {}
    for name, grouping in groupings:
        for group in sorted(set(grouping)):
            selected = [k for k, g in zip(records, grouping, strict=True) if g == group]
            result[name][group] = frame_metrics(
                np.concatenate([scores[k] for k in selected]),
                np.concatenate([records[k].arrays["labels"] for k in selected]),
            )
            if name == "by_corpus":
                non_dos = [k for k in selected if families[k] != "dos"]
                result[name][group]["non_dos"] = frame_metrics(
                    np.concatenate([scores[k] for k in non_dos])
                    if non_dos
                    else np.array([]),
                    np.concatenate([records[k].arrays["labels"] for k in non_dos])
                    if non_dos
                    else np.array([], dtype=np.int8),
                )
    if thresholds is not None:
        decisions = np.concatenate(
            [scores[k] >= thresholds[e.recording.vehicle] for k, e in records.items()]
        )
        for key in ("aggregate", "non_dos", "verified_normal"):
            mask = (
                np.ones(len(labels), bool)
                if key == "aggregate"
                else (family != "dos" if key == "non_dos" else normal)
            )
            result[key + "_operating_point"] = frame_metrics(
                decisions[mask].astype(float), labels[mask], threshold=0.5
            )
        for name, grouping in groupings:
            groups = np.concatenate(
                [
                    np.full(e.count, g, dtype=object)
                    for e, g in zip(records.values(), grouping, strict=True)
                ]
            )
            for group in sorted(set(grouping)):
                mask = groups == group
                counts = frame_metrics(
                    decisions[mask].astype(float), labels[mask], threshold=0.5
                )
                result[name][group]["operating_point"] = {
                    k: v
                    for k, v in counts.items()
                    if k not in ("frame_ap", "frame_auroc")
                }
    for name in ("by_recording", *[name for name, _ in groupings]):
        values = [v["frame_ap"] for v in result[name].values() if "frame_ap" in v]
        result[name.removeprefix("by_") + "_macro_ap"] = (
            float(np.mean(values)) if values else None
        )
    result["normal_exposure_hours"] = (
        sum(
            float(e.arrays["times"][-1] - e.arrays["times"][0])
            for e in records.values()
            if e.recording.verified_normal
        )
        / 3600
    )
    result["exposure_limit"] = (
        "Summed recording spans, not independent driving hours or incident alarm rates."
    )
    return result
