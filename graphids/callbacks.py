"""graphids-specific Lightning callbacks."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import torch

from graphids._fs import atomic_write_json, file_hash

_MIB_PER_GIB = 1024.0


class Sha256ModelCheckpoint(pl.callbacks.ModelCheckpoint):
    """``ModelCheckpoint`` + ``<ckpt>.sha256`` sidecar after every save.

    Saved-score reports verify the sidecar before reading checkpoint metadata.
    """

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        super().on_train_epoch_end(trainer, pl_module)
        self._ensure_last_epoch(trainer, train_epoch_end=True)

    def on_validation_end(self, trainer, pl_module) -> None:
        super().on_validation_end(trainer, pl_module)
        self._ensure_last_epoch(trainer, train_epoch_end=False)

    def _ensure_last_epoch(self, trainer, *, train_epoch_end: bool) -> None:
        # Lightning can skip last.ckpt when this epoch did not enter top-k.
        if (
            self.save_last is True
            and not self._should_skip_saving_checkpoint(trainer)
            and self._should_save_on_train_epoch_end(trainer) == train_epoch_end
            and self._every_n_epochs >= 1
            and (trainer.current_epoch + 1) % self._every_n_epochs == 0
        ):
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))

    def _save_checkpoint(self, trainer: pl.Trainer, filepath: str) -> None:  # type: ignore[override]
        super()._save_checkpoint(trainer, filepath)
        if trainer.is_global_zero:
            p = Path(filepath)
            p.with_suffix(p.suffix + ".sha256").write_text(file_hash(p) + "\n")


class ObjectiveGradientLogger(pl.Callback):
    """Observe normalized task gradients without modifying training or RNG state.

    Sample shared-layer task gradients before backward; record the accumulated
    global norm before clipping on every optimizer window. JSONL is flushed at
    validation boundaries and remains readable if a run fails.
    """

    def __init__(self, every_n_steps: int = 8):
        if every_n_steps < 1:
            raise ValueError("every_n_steps must be positive")
        self.every_n_steps = every_n_steps
        self._stream = None

    def on_fit_start(self, trainer, pl_module):
        from graphids.models.event_graph_mamba import EventGraphMamba

        if not isinstance(pl_module, EventGraphMamba) or trainer.world_size != 1:
            raise ValueError(
                "objective gradient logging requires a single-device event model"
            )
        self._parameters = tuple(
            p
            for name, p in pl_module.named_parameters()
            if name.startswith(("input_proj.", "norms.", "temporal."))
        )
        path = (
            Path(trainer.default_root_dir) / ".graphids" / "objective-gradients.jsonl"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("a", encoding="utf-8")
        digest = hashlib.sha256()
        for name, tensor in pl_module.state_dict().items():
            digest.update(name.encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        atomic_write_json(
            path.with_name("objective-gradient-metadata.json"),
            dict(
                initial_state_sha256=digest.hexdigest(),
                every_n_steps=self.every_n_steps,
                shared_parameters=[
                    name
                    for name, _ in pl_module.named_parameters()
                    if name.startswith(("input_proj.", "norms.", "temporal."))
                ],
                loss_weighting="recording-window reference denominators; payload_weight applied before gradient measurement",
            ),
        )
        pl_module._gradient_observer = self

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._measure = (
            batch_idx % self.every_n_steps == 0
            or batch_idx + 1 == trainer.num_training_batches
        ) and pl_module.hparams.execution_mode == "full"
        self._classification = self._payload = None

    def _gradient(self, loss):
        gradients = torch.autograd.grad(
            loss, self._parameters, retain_graph=True, allow_unused=True
        )
        return torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).detach().flatten()
                for p, g in zip(self._parameters, gradients, strict=True)
            ]
        )

    def observe(self, classification, weighted_payload):
        if self._measure:
            c, p = self._gradient(classification), self._gradient(weighted_payload)
            self._classification = (
                c if self._classification is None else self._classification + c
            )
            self._payload = p if self._payload is None else self._payload + p

    def finish(self, model, window, batch_idx, classification_loss, payload_loss):
        norms = [
            p.grad.detach().norm() for p in model.parameters() if p.grad is not None
        ]
        norm = (
            torch.linalg.vector_norm(torch.stack(norms))
            if norms
            else classification_loss.new_zeros(())
        )
        tensors = [classification_loss, payload_loss, norm]
        if self._measure:
            c, p = self._classification.double(), self._payload.double()
            tensors += [c.norm(), p.norm(), torch.dot(c, p)]
        values = torch.stack([v.double() for v in tensors]).cpu().tolist()
        cl, pl, total = values[:3]
        update = (
            model.hparams.classification_weight > 0
            and window.classification_targets > 0
        ) or (model.hparams.payload_weight > 0 and window.payload_targets > 0)
        row = dict(
            epoch=model.current_epoch + 1,
            optimizer_step=model.global_step + int(update),
            optimizer_update=update,
            window=batch_idx + 1,
            classification_loss=cl,
            classification_weight=model.hparams.classification_weight,
            payload_loss=pl,
            payload_weight=model.hparams.payload_weight,
            classification_targets=window.classification_targets,
            payload_targets=window.payload_targets,
            reference_denominators=window.loss_denominators,
            chunks=[
                dict(
                    recording=b.recording,
                    row_start=b.row_start,
                    count=len(b.ids),
                    verified_normal=b.verified_normal,
                )
                for g in window.groups
                for b in g
            ],
            global_norm_before_clipping=total,
            clipping_scale=min(1.0, 1.0 / (total + 1e-6)),
            task_gradients_measured=self._measure,
        )
        if model.hparams.execution_mode == "classifier_only":
            # Keep physical exposure/update/clipping receipts without task-conflict work.
            for key in ("payload_loss", "payload_weight"):
                row.pop(key)
        if self._measure:
            cn, pn, dot = values[3:]
            row.update(
                shared_classification_norm=cn,
                shared_weighted_payload_norm=pn,
                shared_cosine=dot / (cn * pn) if cn > 0 and pn > 0 else None,
                shared_payload_to_classifier_ratio=pn / cn if cn > 0 else None,
            )
        self._stream.write(json.dumps(row, allow_nan=False) + "\n")

    def on_validation_epoch_end(self, trainer, pl_module):
        if self._stream is not None:
            self._stream.flush()

    def _close(self, model):
        model._gradient_observer = None
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def on_fit_end(self, trainer, pl_module):
        self._close(pl_module)

    def on_exception(self, trainer, pl_module, exception):
        self._close(pl_module)


class RetainSelectedEventScores(pl.Callback):
    """Keep exact classifier/payload winners and latest, plus every epoch index."""

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        from graphids.evaluation import retain_selected_event_scores

        heads = [
            name
            for name in ("classification", "payload")
            if getattr(pl_module.hparams, f"{name}_weight") > 0
        ]
        retain_selected_event_scores(
            Path(trainer.default_root_dir) / "artifacts", heads=heads
        )
        if pl_module.hparams.get("ema_decay") is not None:
            retain_selected_event_scores(
                Path(trainer.default_root_dir) / "artifacts" / "ema", heads=heads
            )


class MLflowSystemMetricsCallback(pl.Callback):
    """Start MLflow's system-metrics sampler for online Lightning-created runs.

    ``mlflow.enable_system_metrics_logging()`` only affects fluent
    ``mlflow.start_run()``. Lightning's ``MLFlowLogger`` creates runs through
    ``MlflowClient.create_run()``, so graphids has to start the monitor from a
    callback once the logger exposes the concrete run id. This callback keeps
    live MLflow system metrics flowing into online runs. Offline runs only
    publish phase summaries to the run directory.
    """

    def __init__(
        self,
        *,
        sampling_interval: int = 10,
        samples_before_logging: int = 1,
        phase_output: str | Path | None = None,
    ) -> None:
        self.sampling_interval = sampling_interval
        self.samples_before_logging = samples_before_logging
        self._monitor: Any | None = None
        self.phase_output = Path(phase_output) if phase_output else None
        self.phase_summaries: list[dict[str, Any]] = []
        self._phase: dict[str, Any] | None = None
        self._trainer: pl.Trainer | None = None

    def _sample_gpu(self) -> None:
        if self._phase is None:
            return
        now = time.monotonic()
        if (
            now - self._phase.get("last_sample_clock", float("-inf"))
            < self.sampling_interval
        ):
            return
        self._phase["last_sample_clock"] = now
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            )
            for line in result.stdout.splitlines():
                util, memory = (float(part.strip()) for part in line.split(",")[:2])
                self._phase["gpu_samples"].append((util, memory / _MIB_PER_GIB))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    def _begin_phase(self, name: str) -> None:
        self._end_phase()
        self._phase = {
            "phase": name,
            "started_at": datetime.now(UTC).isoformat(),
            "start_clock": time.monotonic(),
            "totals": {},
            "gpu_samples": [],
        }
        self._sample_gpu()

    def _batch_phase(self, batch: Any) -> None:
        if self._phase is None:
            return
        from graphids.data.events import EventTrainingWindow

        groups = batch.groups if isinstance(batch, EventTrainingWindow) else [[batch]]
        totals = self._phase["totals"]
        with torch.no_grad():
            for group in groups:
                for chunk in group:
                    mask = chunk.scored
                    count = mask.sum()
                    # Boolean indexing would synchronize CUDA to size its result.
                    seconds = (
                        chunk.times[:, 1].masked_fill(~mask, 0).sum(dtype=torch.float64)
                    )
                    device = mask.device
                    if device in totals:
                        totals[device][0].add_(count)
                        totals[device][1].add_(seconds)
                    else:
                        totals[device] = (count, seconds)
        self._sample_gpu()

    def _end_phase(self) -> None:
        if self._phase is None:
            return
        self._sample_gpu()
        phase = self._phase
        # Flush device work before recording wall time, once per phase/device.
        scored_events = sum(int(count.cpu()) for count, _ in phase["totals"].values())
        scored_seconds = sum(
            (float(seconds.cpu()) for _, seconds in phase["totals"].values()), 0.0
        )
        elapsed = time.monotonic() - phase["start_clock"]
        samples = phase["gpu_samples"]
        row = {
            "phase": phase["phase"],
            "started_at": phase["started_at"],
            "ended_at": datetime.now(UTC).isoformat(),
            "wall_seconds": elapsed,
            "scored_events": scored_events,
            "events_per_second": scored_events / elapsed if elapsed else None,
            "scored_seconds": scored_seconds,
            "gpu_sample_count": len(samples),
            "gpu_utilization_mean": sum(s[0] for s in samples) / len(samples)
            if samples
            else None,
            "gpu_utilization_max": max(s[0] for s in samples) if samples else None,
            "gpu_memory_gib_peak": max(s[1] for s in samples) if samples else None,
        }
        self.phase_summaries.append(row)
        self._phase = None
        logger = self._trainer.logger if self._trainer is not None else None
        if logger is not None:
            logger.log_metrics(
                {
                    f"phase/{row['phase']}/{key}": value
                    for key, value in row.items()
                    if key
                    in {
                        "wall_seconds",
                        "scored_events",
                        "events_per_second",
                        "scored_seconds",
                        "gpu_sample_count",
                        "gpu_utilization_mean",
                        "gpu_utilization_max",
                        "gpu_memory_gib_peak",
                    }
                    and value is not None
                },
                step=self._trainer.global_step,
            )
        if self.phase_output:
            atomic_write_json(self.phase_output, self.phase_summaries)

    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        self._begin_phase(f"train_epoch_{trainer.current_epoch + 1}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._batch_phase(batch)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        self._end_phase()

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking:
            self._begin_phase(f"source_validation_epoch_{trainer.current_epoch + 1}")

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ) -> None:
        if not trainer.sanity_checking:
            self._batch_phase(batch)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking:
            self._end_phase()

    def on_test_epoch_start(self, trainer, pl_module) -> None:
        self._end_phase()

    def on_test_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ) -> None:
        name = list(trainer.datamodule.test_data)
        if dataloader_idx < len(name):
            desired = name[dataloader_idx]
            if self._phase is None or self._phase["phase"] != desired:
                self._begin_phase(desired)
        elif self._phase is None:
            self._begin_phase("evaluation")

    def on_test_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ) -> None:
        self._batch_phase(batch)

    def on_test_epoch_end(self, trainer, pl_module) -> None:
        self._end_phase()

    def _start(self, trainer: pl.Trainer) -> None:
        self._trainer = trainer
        if self.phase_output is None:
            root = Path(os.environ.get("GRAPHIDS_RUN_DIR", trainer.default_root_dir))
            self.phase_output = root / ".graphids" / "phase_metrics.json"
        if self._monitor is not None:
            return
        logger = trainer.logger
        run_id = getattr(logger, "run_id", None)
        if not run_id:
            return
        try:
            from mlflow.system_metrics.system_metrics_monitor import (
                SystemMetricsMonitor,
            )
        except ImportError:
            return

        import mlflow

        tracking_uri = mlflow.get_tracking_uri()
        self._monitor = SystemMetricsMonitor(
            run_id,
            sampling_interval=self.sampling_interval,
            samples_before_logging=self.samples_before_logging,
            tracking_uri=tracking_uri,
        )
        self._monitor.start()

    def _stop(self) -> None:
        if self._monitor is None:
            return
        try:
            self._monitor.finish()
        finally:
            self._monitor = None

    def on_train_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        self._start(trainer)

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._end_phase()
        self.phase_summaries.append(
            {
                "phase": "fit_complete",
                "optimizer_steps": trainer.global_step,
                "ended_at": datetime.now(UTC).isoformat(),
            }
        )
        if self.phase_output:
            atomic_write_json(self.phase_output, self.phase_summaries)
        self._stop()

    def on_test_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._start(trainer)

    def on_test_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._end_phase()
        self._stop()

    def on_exception(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        exception: BaseException,
    ) -> None:
        self._phase = None
        self._stop()
