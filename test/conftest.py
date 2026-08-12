"""Shared test helpers for the offline operator tests."""

import pytest


class FakeStorage:
    """Minimal DataFlowStorage stand-in that records what the operator wrote."""

    def __init__(self, dataframe):
        self._input = dataframe
        self.written = None

    def read(self, output_type="dataframe"):
        return self._input.copy()

    def write(self, data):
        self.written = data
        return "fake://written"


class FakeServing:
    """Returns canned outputs and records how many batches it was asked for.

    `outputs` may be a flat list (returned for every batch) or a list of lists,
    in which case the Nth call gets the Nth sub-list. The enhancer issues two
    distinct batches -- topic split, then summaries -- so it needs the latter.
    """

    def __init__(self, outputs=None, echo=False, fail=False):
        self.outputs = outputs
        self.echo = echo
        self.fail = fail
        self.calls = []

    def generate_from_input(self, user_inputs, system_prompt=None, json_schema=None, **kwargs):
        self.calls.append(list(user_inputs))
        if self.fail:
            raise RuntimeError("simulated LLM outage")
        if self.echo:
            return [f"cleaned::{text}" for text in user_inputs]

        # Per-batch scripted outputs.
        if self.outputs and all(isinstance(item, list) for item in self.outputs):
            index = len(self.calls) - 1
            return list(self.outputs[index]) if index < len(self.outputs) else []
        return list(self.outputs)


def make_metadata(score=80, duration=120, complete=1, level=4, clarity=0, emotion=1):
    """Build a metadata dict shaped like the real call records."""
    return {
        "ORDER_INFO": {"ORDER_ID": "ORD0001"},
        "VISIT_RECORD_INFO": {"CALL_ID": "C1", "VISIT_USED_TIME": duration},
        "VISIT_CHECK_INFO": {
            "RULE_CHECK_SCORE": score,
            "HUMAN_CHECK_RESULT": {
                "CALL_COMPLATE_EVALUATE": complete,
                "LEVEL_EVALUATE": level,
                "SKILL_EVALUATE": {
                    "OPENING_EVALUATION": 4,
                    "NEED_MINING_ABILITY": 4,
                    "OBJECTION_HANDLING_ABILITY": 3,
                    "CLARITY_OF_EXPRESSION": clarity,
                    "EMOTION_AND_ATTITUDE": emotion,
                },
            },
        },
    }


@pytest.fixture
def fake_storage():
    return FakeStorage


@pytest.fixture
def fake_serving():
    return FakeServing
