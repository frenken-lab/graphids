"""graphids-specific Lightning callbacks."""

from __future__ import annotations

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
