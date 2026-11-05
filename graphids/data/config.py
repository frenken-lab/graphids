"""Continuous event stream batching and pooled CAN data configuration."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from graphids import event_defaults as defaults
from graphids.data.representation import CANEventRepresentationConfig


class CANEventDataConfig(BaseModel):
    """Data settings; representation schema 2 enables causal per-ID context."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["can_event_dm"] = "can_event_dm"
    manifest_path: str
    datasets: list[str]
    cache_root: str
    representation_cfg: CANEventRepresentationConfig = Field(
        default_factory=CANEventRepresentationConfig
    )
    chunk_events: int = Field(default=defaults.CHUNK_EVENTS, ge=1)
    stream_batch_size: int = Field(default=defaults.STREAM_BATCH_SIZE, ge=1, le=16)
    max_microbatch_events: int = Field(
        default=defaults.MAX_MICROBATCH_EVENTS, ge=1, le=262144
    )
    effective_batch_events: int = Field(default=defaults.EFFECTIVE_BATCH_EVENTS, ge=1)
    training_schedule: Literal["recording", "interleaved"] = "recording"
    num_workers: int = Field(default=defaults.NUM_WORKERS, ge=0)
    pin_memory: bool = defaults.PIN_MEMORY
    prefetch_factor: int = Field(default=defaults.PREFETCH_FACTOR, ge=1)
    persistent_workers: bool = defaults.PERSISTENT_WORKERS
    cuda_prefetch: bool = defaults.CUDA_PREFETCH

    @model_validator(mode="after")
    def validate_microbatch(self):
        if self.training_schedule == "interleaved" and self.stream_batch_size != 1:
            raise ValueError("interleaved scheduling requires stream_batch_size=1")
        events = self.chunk_events * self.stream_batch_size
        if events > self.max_microbatch_events or events > self.effective_batch_events:
            raise ValueError(
                "microbatch must fit max_microbatch_events and effective_batch_events"
            )
        return self

    def build(self):
        from graphids.data.events import CANEventDataModule

        return CANEventDataModule(
            **self.model_dump(exclude={"type", "representation_cfg"}),
            representation_cfg=self.representation_cfg,
        )
