"""Typed configuration for the shared graph-Mamba detector."""

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from graphids import event_defaults as defaults


class EventGraphMambaConfig(BaseModel):
    """Validated settings shared by YAML construction and checkpoint loading."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["event_graph_mamba"] = "event_graph_mamba"
    width: int = Field(default=128, ge=1)
    layers: int = Field(default=2, ge=1)
    d_state: int = Field(default=16, ge=1)
    d_conv: Literal[2, 3, 4] = 4
    expand: int = Field(default=2, ge=1)
    dropout: float = Field(default=0.1, ge=0, lt=1)
    backend: Literal["official", "reference"] = "official"
    learning_rate: float = Field(default=0.001, ge=0)
    weight_decay: float = Field(default=0.01, ge=0)
    classification_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    payload_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    execution_mode: Literal["full", "classifier_only"] = "full"
    ema_decay: float | None = Field(default=None, gt=0, lt=1, allow_inf_nan=False)
    positive_weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    node_capacity: int = Field(default=512, ge=1)
    max_graph_tokens: int = Field(default=defaults.MAX_GRAPH_TOKENS, ge=1)
    use_graph_context: bool = True
    use_id_gap: bool = True
    timing_min_support: int = Field(default=32, ge=1)
    timing_scope: Literal["pooled", "vehicle"] = "pooled"
    schema_version: Literal[1, 2, 3] = 2

    @model_validator(mode="before")
    @classmethod
    def read_selected_and_legacy_checkpoints(cls, value):
        """Strip retired neutral flags; reject checkpoints for removed variants."""
        if not isinstance(value, Mapping):
            return value
        value = dict(value)
        for name, neutral in (
            ("use_elapsed_time", True),
            ("timing_mode", "raw"),
            ("payload_context", "none"),
            ("graph_age", False),
            ("graph_age_scale", 1.0),
        ):
            if name in value and value.pop(name) != neutral:
                raise ValueError(
                    f"{name} variant is retired; use its frozen source snapshot"
                )
        # Schema 1 predates per-ID context. Preserve historical checkpoint identity.
        if value.get("schema_version") == 1:
            value.setdefault("use_id_gap", False)
        return value

    @model_validator(mode="after")
    def validate_feature_schema(self):
        if self.ema_decay is not None and self.execution_mode != "classifier_only":
            raise ValueError("EMA requires classifier_only execution")
        if self.execution_mode == "classifier_only" and (
            self.classification_weight != 1 or self.payload_weight != 0
        ):
            raise ValueError("classifier_only execution requires objective weights 1/0")
        if self.classification_weight == 0 and self.payload_weight == 0:
            raise ValueError(
                "at least one training objective must have positive weight"
            )
        if self.use_id_gap != (self.schema_version >= 2):
            raise ValueError(
                "per-ID gap requires model schema_version=2 or 3; legacy baseline uses schema_version=1"
            )
        if (self.timing_scope == "vehicle") != (self.schema_version == 3):
            raise ValueError(
                "vehicle timing_scope requires model schema_version=3; pooled scope uses schema 1 or 2"
            )
        return self

    def build(self):
        from graphids.models.event_graph_mamba import EventGraphMamba

        return EventGraphMamba(**self.model_dump(exclude={"type"}))
