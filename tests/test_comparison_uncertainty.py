"""Independent weighted-AP oracle and acquisition bootstrap support checks."""

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from graphids.comparison.uncertainty import (
    RankedAP,
    acquisition_units,
    paired_acquisition_ap,
)


def test_weighted_tied_ap_matches_independent_library_and_literal_repetition():
    labels = np.array([1, 0, 1, 0, 0, 1, -1])
    scores = np.array([0.9, 0.9, 0.6, 0.6, 0.3, 0.3, 100.0])
    units = np.array([0, 1, 1, 2, 2, 0, 3])
    ranked = RankedAP.prepare(scores, labels, units)
    known = labels >= 0
    for counts in ([1, 1, 1, 1], [0, 3, 2, 9], [4, 0, 2, 0]):
        weights = np.array(counts)[units[known]]
        expected = average_precision_score(
            labels[known], scores[known], sample_weight=weights
        )
        assert ranked.ap(counts) == pytest.approx(expected)
        assert ranked.ap(counts) == pytest.approx(
            average_precision_score(
                np.repeat(labels[known], weights), np.repeat(scores[known], weights)
            )
        )
    assert ranked.ap([0, 0, 0, 1]) is None
    assert RankedAP.prepare([0.5, 0.5], [1, 1], [0, 1]).ap([1, 1]) is None


def test_transitive_acquisition_groups_are_one_unit_and_cannot_cross_strata():
    def entry(key, groups, vehicle="v1"):
        return SimpleNamespace(
            recording=SimpleNamespace(key=key, vehicle=vehicle),
            acquisition_groups=groups,
        )

    entries = [
        entry("a", ["original"]),
        entry("b", ["replay", "derived"]),
        entry("c", ["original", "derived"]),
        entry("d", ["other"]),
    ]
    units, vehicles = acquisition_units(entries)
    assert units["a"] == units["b"] == units["c"]
    assert units["d"] != units["a"]
    assert len(vehicles) == 2
    with pytest.raises(ValueError, match="vehicle strata"):
        acquisition_units(entries + [entry("cross", ["original"], "v2")])


def test_paired_stratified_bootstrap_and_insufficient_support():
    # Six independent acquisitions; each has both classes. Every resample is valid.
    labels = np.tile([0, 1], 6)
    units = np.repeat([f"u{i}" for i in range(6)], 2)
    vehicles = {f"u{i}": "v1" if i < 3 else "v2" for i in range(6)}
    scores = dict(
        graph_mamba=np.tile([0.1, 0.9], 6),
        gru=np.tile([0.9, 0.1], 6),
        histogram=np.full(12, 0.5),
    )
    result = paired_acquisition_ap(
        scores, labels, units, vehicles, seed=42, resamples=100
    )
    assert result["status"] == "complete"
    assert result["valid_resamples"] == 100
    assert result["superiority_supported"]
    assert result["contrasts"]["gru"]["interval_97_5_percent"] == [0.5, 0.5]
    assert result == paired_acquisition_ap(
        scores, labels, units, vehicles, seed=42, resamples=100
    )
    small = paired_acquisition_ap(
        {m: x[:8] for m, x in scores.items()},
        labels[:8],
        units[:8],
        vehicles,
        seed=42,
        resamples=100,
    )
    assert small["status"] == "insufficient_acquisition_support"
    assert small["contrasts"] == {}
    # Only one positive acquisition makes many replicates invalid, despite six units.
    sparse = labels.copy()
    sparse[3::2] = 0
    result = paired_acquisition_ap(
        scores, sparse, units, vehicles, seed=42, resamples=100
    )
    assert result["status"] == "insufficient_acquisition_support"
    assert result["valid_resamples"] < 95
    assert result["contrasts"] == {}


def test_bootstrap_interval_matches_literal_paired_resampling_oracle():
    labels = np.tile([0, 1], 6)
    units = np.repeat([f"u{i}" for i in range(6)], 2)
    vehicles = {f"u{i}": "v1" if i < 3 else "v2" for i in range(6)}
    rng = np.random.default_rng(13)
    scores = {
        m: rng.integers(0, 5, 12) / 5 for m in ("graph_mamba", "gru", "histogram")
    }
    result = paired_acquisition_ap(
        scores, labels, units, vehicles, seed=7, resamples=100
    )
    rng = np.random.default_rng(7)
    differences = []
    for _ in range(100):
        sampled = np.r_[rng.choice(3, 3), rng.choice(np.arange(3, 6), 3)]
        # Explicitly repeat entire two-frame acquisitions, identically across methods.
        rows = np.ravel(np.column_stack((2 * sampled, 2 * sampled + 1)))
        aps = {
            m: average_precision_score(labels[rows], values[rows])
            for m, values in scores.items()
        }
        differences.append([aps["graph_mamba"] - aps[m] for m in ("gru", "histogram")])
    for column, method in enumerate(("gru", "histogram")):
        np.testing.assert_allclose(
            result["contrasts"][method]["interval_97_5_percent"],
            np.quantile(np.array(differences)[:, column], [0.0125, 0.9875]),
            atol=1e-15,
        )
