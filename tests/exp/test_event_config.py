"""Project-specific event configuration contracts."""

import pytest

from graphids.data.config import CANEventDataConfig


def test_microbatch_limits_agree_for_config_and_direct_construction():
    """Both construction paths enforce the same two coupled event budgets."""
    from graphids.data.events import CANEventDataModule

    for streams, cap, effective, accepted in (
        (1, 16384, 16384, True),
        (16, 262144, 262144, True),
        (2, 16384, 32768, False),
        (2, 32768, 16384, False),
    ):
        kwargs = dict(
            manifest_path="unused",
            datasets=["set_01"],
            cache_root="unused",
            chunk_events=16384,
            stream_batch_size=streams,
            max_microbatch_events=cap,
            effective_batch_events=effective,
        )
        if accepted:
            configured = CANEventDataConfig(**kwargs).build()
            direct = CANEventDataModule(**kwargs)
            assert configured.stream_batch_size == direct.stream_batch_size == streams
            assert (
                configured.max_microbatch_events == direct.max_microbatch_events == cap
            )
        else:
            for constructor in (CANEventDataConfig, CANEventDataModule):
                with pytest.raises(ValueError, match="microbatch"):
                    constructor(**kwargs)
