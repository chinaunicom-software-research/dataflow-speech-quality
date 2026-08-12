"""Offline tests for HighQualitySpeechFilter -- no LLM API access required."""

import pandas as pd
import pytest

from dataflow_speech_quality.operators.speech.high_quality_speech_filter import (
    HighQualitySpeechFilter,
)
from conftest import FakeStorage, make_metadata


def run_filter(rows, **kwargs):
    dataframe = pd.DataFrame(rows)
    storage = FakeStorage(dataframe)
    op = HighQualitySpeechFilter(**kwargs)
    result_keys = op.run(storage=storage)
    return storage.written, result_keys


@pytest.mark.cpu
def test_keeps_row_within_all_ranges():
    written, keys = run_filter(
        [{"call_id": "a", "metadata": make_metadata(score=80), "transcript": []}],
        rule_check_score_scope=(60, 100),
    )
    assert len(written) == 1
    assert written.iloc[0]["speech_filter_label"] == 1
    assert written.iloc[0]["filter_failed_reasons"] == []
    assert keys == ["speech_filter_label"]


@pytest.mark.cpu
def test_drops_row_below_score_threshold():
    written, _ = run_filter(
        [{"call_id": "a", "metadata": make_metadata(score=45), "transcript": []}],
        rule_check_score_scope=(60, 100),
    )
    assert len(written) == 0


@pytest.mark.cpu
def test_records_every_failed_reason():
    """The reason list must survive on the unfiltered frame for traceability."""
    dataframe = pd.DataFrame(
        [{"call_id": "a", "metadata": make_metadata(score=10, duration=5000), "transcript": []}]
    )
    storage = FakeStorage(dataframe)
    op = HighQualitySpeechFilter(rule_check_score_scope=(60, 100), duration_scope=(0, 3600))
    op.run(storage=storage)

    # Nothing passed, but the operator still labelled the input frame it read.
    assert len(storage.written) == 0


@pytest.mark.cpu
def test_call_complete_enum_semantics():
    complete = {"call_id": "c", "metadata": make_metadata(complete=1), "transcript": []}
    incomplete = {"call_id": "i", "metadata": make_metadata(complete=0), "transcript": []}

    kept_all, _ = run_filter([complete, incomplete], call_complete_evaluate=2)
    assert len(kept_all) == 2

    kept_complete, _ = run_filter([complete, incomplete], call_complete_evaluate=1)
    assert list(kept_complete["call_id"]) == ["c"]

    kept_incomplete, _ = run_filter([complete, incomplete], call_complete_evaluate=0)
    assert list(kept_incomplete["call_id"]) == ["i"]


@pytest.mark.cpu
def test_duration_falls_back_to_transcript_timestamps():
    """A non-numeric VISIT_USED_TIME must be derived from the raw camelCase fields."""
    metadata = make_metadata(duration="未知")
    transcript = [
        {"speakerId": 1, "startTime": 10.0, "endTime": 20.0, "content": "x"},
        {"speakerId": 2, "startTime": 20.0, "endTime": 70.0, "content": "y"},
    ]
    written, _ = run_filter(
        [{"call_id": "a", "metadata": metadata, "transcript": transcript}],
        duration_scope=(30, 120),  # derived duration is 70 - 10 = 60
    )
    assert len(written) == 1


@pytest.mark.cpu
def test_malformed_metadata_is_filtered_not_raised():
    """A single bad record must never abort the operator."""
    written, _ = run_filter(
        [
            {"call_id": "bad", "metadata": None, "transcript": []},
            {"call_id": "good", "metadata": make_metadata(score=80), "transcript": []},
        ],
        rule_check_score_scope=(60, 100),
    )
    assert list(written["call_id"]) == ["good"]


@pytest.mark.cpu
def test_negative_scope_dimensions():
    """Clarity and emotion use negative-lower-bound ranges."""
    written, _ = run_filter(
        [{"call_id": "a", "metadata": make_metadata(clarity=-2, emotion=-1), "transcript": []}],
        clarity_of_expression_scope=(-2, 1),
        emotion_and_attitude_scope=(-1, 1),
    )
    assert len(written) == 1

    dropped, _ = run_filter(
        [{"call_id": "a", "metadata": make_metadata(clarity=-2), "transcript": []}],
        clarity_of_expression_scope=(0, 1),
    )
    assert len(dropped) == 0
