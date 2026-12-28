"""Causal CPU frame inputs shared by learned-model comparisons."""

from __future__ import annotations

import numpy as np


def frame_features(events, start, stop, timing_ids, timing_statistics):
    """The graph model's 51 inputs, in the same order, with CPU float32 output.

    Features include the current payload and only preceding timing history.
    Fitted statistics are passed explicitly; labels and vehicle names are absent.
    No query traffic updates a fitted quantity.
    """
    arrays = events.arrays
    ids = np.asarray(arrays["ids"][start:stop])
    times = np.asarray(arrays["times"][start:stop])
    elapsed = times - arrays["times"][0]
    bus_gap = times - arrays["times"][np.maximum(np.arange(start, stop) - 1, 0)]
    previous = events.previous_rows[start:stop]
    seen = previous >= 0
    gaps = np.where(seen, times - arrays["times"][previous.clip(min=0)], 0)
    supported = np.zeros(len(ids), dtype=bool)
    index = np.ones(len(ids), dtype=np.int64)
    if len(timing_ids):
        positions = np.searchsorted(timing_ids, ids).clip(max=len(timing_ids) - 1)
        supported = (timing_ids[positions] == ids) & seen
        index = np.where(supported, positions + 2, index)
    scale, center, spread, clip = timing_statistics[index].T
    gap = ((np.log1p(np.minimum(gaps, clip) / scale) - center) / spread).astype(
        np.float32
    )
    return np.column_stack(
        (
            arrays["payload"][start:stop].astype(np.float32) / 255,
            np.arange(8)[None] < arrays["lengths"][start:stop, None],
            (ids[:, None] >> np.arange(29)) & 1,
            arrays["lengths"][start:stop].astype(np.float32) / 8,
            elapsed,
            bus_gap,
            gap * seen,
            supported,
            ~seen,
        )
    ).astype(np.float32)
