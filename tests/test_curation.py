"""
Tests for the duplicate check in automatic curation (ReportsMixin._remove_duplicate_units).

Runs with pytest, or without it: python tests/test_curation.py
"""

import logging
import os
import sys

import numpy as np
import pandas as pd
import spikeinterface.full as si

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mea_reports import ReportsMixin


class _Curation(ReportsMixin):
    def __init__(self, analyzer):
        self.analyzer = analyzer
        self.logger = logging.getLogger("test_curation")


def _analyzer_with_copies():
    """Five ground-truth units plus unit 5, a copy of unit 0 missing every tenth
    spike, and unit 6, which shares only half of unit 1's spikes."""
    recording, sorting = si.generate_ground_truth_recording(durations=[30.0], num_units=5, seed=7)
    trains = {i: sorting.get_unit_spike_train(u) for i, u in enumerate(sorting.unit_ids)}
    trains[5] = np.delete(trains[0], np.arange(0, len(trains[0]), 10))
    half = trains[1][::2]
    others = np.random.default_rng(0).integers(0, recording.get_num_samples(), len(half))
    trains[6] = np.unique(np.concatenate([half, others]))
    copies = si.NumpySorting.from_unit_dict(trains, sampling_frequency=sorting.sampling_frequency)
    analyzer = si.create_sorting_analyzer(copies, recording, sparse=False, format="memory")
    analyzer.compute(["random_spikes", "templates"])
    return analyzer


def _metrics(analyzer):
    return pd.DataFrame({"firing_rate": 1.0}, index=analyzer.unit_ids)


def test_a_copied_unit_is_rejected_and_its_original_kept():
    analyzer = _analyzer_with_copies()
    earlier = pd.DataFrame([{"unit_id": 9, "reasons": "Low FR"}])
    clean, log = _Curation(analyzer)._remove_duplicate_units(_metrics(analyzer), earlier, None)
    dropped = set(log["unit_id"]) - {9}
    assert len(dropped) == 1 and dropped <= {0, 5}, log
    kept = ({0, 5} - dropped).pop()
    assert log.iloc[-1]["reasons"] == f"Duplicate of unit {kept}"
    assert log.iloc[0].to_dict() == {"unit_id": 9, "reasons": "Low FR"}
    assert set(clean.index) == {1, 2, 3, 4, 6, kept}


def test_null_threshold_keeps_duplicates():
    analyzer = _analyzer_with_copies()
    metrics = _metrics(analyzer)
    clean, log = _Curation(analyzer)._remove_duplicate_units(metrics, pd.DataFrame(), {"duplicate_threshold": None})
    assert list(clean.index) == list(metrics.index) and log.empty


def test_only_units_that_passed_are_compared():
    analyzer = _analyzer_with_copies()
    metrics = _metrics(analyzer).drop(index=[0])          # unit 0 failed an earlier check
    clean, log = _Curation(analyzer)._remove_duplicate_units(metrics, pd.DataFrame(), None)
    assert 5 in clean.index and log.empty


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
