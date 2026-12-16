"""Matched source fitting and bounded training-prefix resource gates."""

from __future__ import annotations

import json
import math
import os
import pickle
import resource
import shutil
import time

import numpy as np

from graphids._fs import atomic_write_json
from graphids.artifacts import link
from graphids.comparison.execution import (
    forward_chunk,
    population_metrics,
    save_scores,
    score_recording,
)
from graphids.comparison.study import build_neural, load_study, source_events
from graphids.data.frame_features import frame_features
from graphids.detection.policy import classifier_threshold


def benchmark(root, device):
    """Bounded training-prefix throughput and finite-gradient gate, no selection."""
    import torch
    from torch.nn import functional as F

    from graphids.data.context import fit_timing_statistics

    cfg, _, protocol = load_study(root, verify_data=True)
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("bounded CUDA gate required")
    events = source_events(protocol)
    ids, statistics = fit_timing_statistics(
        events.values(), min_support=cfg.timing_min_support
    )
    training = [e for e in events.values() if e.recording.role == "train_query"]
    selected = []
    for vehicle in sorted({e.recording.vehicle for e in training}):
        for normal in (True, False):
            selected.append(
                next(
                    e
                    for e in training
                    if e.recording.vehicle == vehicle
                    and e.recording.verified_normal == normal
                )
            )
    results = {}
    for method in (m for m in cfg.methods if m != "histogram"):
        torch.manual_seed(cfg.seeds[0])
        net = build_neural(method, cfg, ids, statistics, device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate)
        torch.cuda.reset_peak_memory_stats()
        frames = 0
        torch.cuda.synchronize()
        started = time.perf_counter()
        for event in selected:
            state = None
            for start in range(0, min(event.count, 65536), cfg.chunk_events):
                stop = min(start + cfg.chunk_events, event.count, 65536)
                optimizer.zero_grad(set_to_none=True)
                logits, state = forward_chunk(
                    method,
                    net,
                    event,
                    start,
                    stop,
                    ids,
                    statistics,
                    device,
                    state,
                    detach=True,
                )
                labels = torch.from_numpy(
                    np.array(event.arrays["labels"][start:stop])
                ).to(device)
                mask = labels >= 0
                loss = F.binary_cross_entropy_with_logits(
                    logits[mask], labels[mask].float()
                )
                loss.backward()
                if not torch.isfinite(loss) or any(
                    p.grad is not None and not torch.isfinite(p.grad).all()
                    for p in net.parameters()
                ):
                    raise ValueError("nonfinite bounded loss/gradient")
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                optimizer.step()
                frames += stop - start
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        full_frames = sum(e.count for e in training)
        results[method] = dict(
            frames=frames,
            train_seconds=elapsed,
            frames_per_second=frames / elapsed,
            approximate_full_training_hours=elapsed
            / frames
            * full_frames
            * cfg.epochs
            / 3600,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            limit="Prefix training estimate excludes full selection inference/metrics, I/O variance and later-epoch changes.",
        )
        print(json.dumps({method: results[method]}), flush=True)
        del net, optimizer
        torch.cuda.empty_cache()
    result = dict(status="passed", study=link(root / "study.json"), methods=results)
    atomic_write_json(root / "cuda-prefix-gate.json", result)
    return result


def train_histogram(events, cfg, ids, statistics, output, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier

    training = [e for e in events.values() if e.recording.role == "train_query"]
    known = sum(int((e.arrays["labels"] >= 0).sum()) for e in training)
    temporary = output / "temporary-features"
    temporary.mkdir()
    try:
        features = np.lib.format.open_memmap(
            temporary / "x.npy", mode="w+", dtype="float32", shape=(known, 51)
        )
        labels = np.lib.format.open_memmap(
            temporary / "y.npy", mode="w+", dtype="int8", shape=(known,)
        )
        offset = 0
        for event in training:
            for start in range(0, event.count, cfg.chunk_events):
                stop = min(start + cfg.chunk_events, event.count)
                y = event.arrays["labels"][start:stop]
                mask = y >= 0
                n = int(mask.sum())
                features[offset : offset + n] = frame_features(
                    event, start, stop, ids, statistics
                )[mask]
                labels[offset : offset + n] = y[mask]
                offset += n
        features.flush()
        labels.flush()
        model = HistGradientBoostingClassifier(
            max_iter=cfg.tree_iterations,
            learning_rate=cfg.tree_learning_rate,
            max_leaf_nodes=31,
            l2_regularization=0,
            early_stopping=False,
            random_state=seed,
        ).fit(features, labels)
        with (output / "model.pkl").open("wb") as handle:
            pickle.dump(model, handle)
        return model, known
    finally:
        shutil.rmtree(temporary)


def train_epoch(method, net, optimizer, training, cfg, ids, statistics, device):
    """One chronological pass with recording resets and matched update windows."""
    import torch
    from torch.nn import functional as F

    net.train()
    known = 0
    for event in training:
        state = None
        for window in range(0, event.count, cfg.effective_batch_events):
            end = min(window + cfg.effective_batch_events, event.count)
            denominator = int((event.arrays["labels"][window:end] >= 0).sum())
            optimizer.zero_grad(set_to_none=True)
            for start in range(window, end, cfg.chunk_events):
                stop = min(start + cfg.chunk_events, end)
                labels = torch.from_numpy(
                    np.array(event.arrays["labels"][start:stop])
                ).to(device)
                logits, state = forward_chunk(
                    method,
                    net,
                    event,
                    start,
                    stop,
                    ids,
                    statistics,
                    device,
                    state,
                    detach=True,
                )
                mask = labels >= 0
                if denominator and mask.any():
                    loss = (
                        F.binary_cross_entropy_with_logits(
                            logits[mask], labels[mask].float(), reduction="sum"
                        )
                        / denominator
                    )
                    loss.backward()
                known += int(mask.sum())
            if denominator:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                optimizer.step()
    return known


def train(root, method, seed, device):
    import torch

    from graphids.data.context import fit_timing_statistics

    started = time.perf_counter()
    cfg, source, protocol = load_study(root, verify_data=True)
    if method not in cfg.methods or seed not in cfg.seeds:
        raise ValueError("method/seed absent from frozen study")
    output = root / f"{method}-seed{seed}"
    output.mkdir(exist_ok=False)
    atomic_write_json(
        output / "status.json",
        dict(
            status="running",
            method=method,
            seed=seed,
            job_id=os.environ.get("SLURM_JOB_ID"),
        ),
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    events = source_events(protocol)
    ids, statistics = fit_timing_statistics(
        events.values(), min_support=cfg.timing_min_support
    )
    np.savez(output / "timing.npz", ids=ids, statistics=statistics)
    selection = {k: e for k, e in events.items() if e.recording.role == "val_query"}
    families = {r["recording"]: r["family"] for r in protocol["population"]}
    history, best_ap, best_epoch, best_scores = [], -1, None, None
    score_seconds = 0.0
    histogram_fit_seconds = None
    if method == "histogram":
        histogram_started = time.perf_counter()
        net, known = train_histogram(events, cfg, ids, statistics, output, seed)
        histogram_fit_seconds = time.perf_counter() - histogram_started
        epochs = 1
    else:
        net = build_neural(method, cfg, ids, statistics, device)
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        epochs = cfg.epochs
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
    training = [e for e in events.values() if e.recording.role == "train_query"]
    for epoch in range(epochs):
        fit_started = time.perf_counter()
        if method != "histogram":
            known = train_epoch(
                method, net, optimizer, training, cfg, ids, statistics, device
            )
        fit_seconds = (
            histogram_fit_seconds
            if method == "histogram"
            else time.perf_counter() - fit_started
        )
        score_started = time.perf_counter()
        scores = {
            k: score_recording(method, net, e, cfg, ids, statistics, device)
            for k, e in selection.items()
        }
        metrics = population_metrics(
            selection, scores, families, corpus_by_dataset=cfg.corpus_by_dataset
        )
        elapsed_score = time.perf_counter() - score_started
        score_seconds += elapsed_score
        ap = metrics["aggregate"]["frame_ap"]
        history.append(
            dict(
                epoch=epoch,
                training_known_frames=known,
                metrics=metrics,
                fit_seconds=fit_seconds,
                score_seconds=elapsed_score,
            )
        )
        if ap > best_ap:
            best_ap, best_epoch, best_scores = ap, epoch, scores
            entries = save_scores(output / "scores", selection, scores)
            atomic_write_json(
                output / "score-index.json",
                dict(prediction_unit="observed_frame", records=entries),
            )
            if method != "histogram":
                torch.save(
                    dict(
                        state_dict=net.state_dict(),
                        method=method,
                        seed=seed,
                        epoch=epoch,
                        source_manifest_digest=source.digest,
                    ),
                    output / "best.pt",
                )
        if method != "histogram":
            torch.save(
                dict(
                    state_dict=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                    epoch=epoch,
                ),
                output / "latest.pt",
            )
        atomic_write_json(output / "history.json", history)
        print(
            json.dumps(
                dict(
                    method=method,
                    seed=seed,
                    epoch=epoch,
                    ap=ap,
                    best_epoch=best_epoch,
                    fit_seconds=fit_seconds,
                    score_seconds=elapsed_score,
                )
            ),
            flush=True,
        )
    normal_scores = np.concatenate(
        [best_scores[k] for k, e in selection.items() if e.recording.verified_normal]
    )
    threshold = classifier_threshold(
        normal_scores, math.floor(cfg.normal_fpr * len(normal_scores))
    )
    if threshold is None:
        raise ValueError("normal exposure required for source threshold")
    if np.count_nonzero(normal_scores >= threshold) > math.floor(
        cfg.normal_fpr * len(normal_scores)
    ):
        raise ValueError("source-normal false-positive budget exceeded")
    report = dict(
        status="complete",
        phase="source_development",
        method=method,
        seed=seed,
        source_manifest_digest=source.digest,
        study=link(root / "study.json"),
        best_epoch=best_epoch,
        source_threshold=threshold,
        metrics=population_metrics(
            selection,
            best_scores,
            families,
            thresholds={e.recording.vehicle: threshold for e in selection.values()},
            corpus_by_dataset=cfg.corpus_by_dataset,
        ),
        history=link(output / "history.json"),
        timing=link(output / "timing.npz"),
        model=link(output / ("model.pkl" if method == "histogram" else "best.pt")),
        score_index=link(output / "score-index.json"),
        training_known_frames_per_epoch=known,
        neural_parameters=sum(p.numel() for p in net.parameters())
        if method != "histogram"
        else None,
        runtime_seconds=time.perf_counter() - started,
        scoring_seconds=score_seconds,
        peak_host_memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_cuda_bytes=torch.cuda.max_memory_allocated()
        if device.startswith("cuda")
        else None,
        interpretation="Reused source selection; no independent transfer or operational false-alarm guarantee.",
    )
    atomic_write_json(output / "report.json", report)
    atomic_write_json(
        output / "status.json", dict(status="complete", method=method, seed=seed)
    )
    return report
