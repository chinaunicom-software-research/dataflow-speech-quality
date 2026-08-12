"""End-to-end pipeline test: real FileStorage + PipelineABC, offline LLM double.

This exercises the parts a unit test cannot reach: DataFlow's key-integrity
validation inside `compile()`, the step-by-step cache files produced by
FileStorage, and the row-count drop caused by the filter operator.
"""

import json

import pytest

from dataflow.pipeline import PipelineABC
from dataflow.utils.storage import FileStorage

from dataflow_speech_quality.operators.speech.high_quality_speech_filter import (
    HighQualitySpeechFilter,
)
from dataflow_speech_quality.operators.speech.speech_script_enhancer import (
    SpeechScriptEnhancer,
)
from dataflow_speech_quality.operators.speech.speech_transcript_cleaner import (
    SpeechTranscriptCleaner,
)

from conftest import FakeServing, make_metadata

DATA_DIR = "dataflow_speech_quality/data"


def _make_call(call_id: str, score: int, duration: int, turn_count: int) -> dict:
    transcript = [
        {
            "speakerId": 1 if index % 2 == 0 else 2,
            "startTime": index * 2000,
            "endTime": index * 2000 + 1500,
            "content": f"{call_id} turn {index}",
        }
        for index in range(turn_count)
    ]
    return {
        "call_id": call_id,
        "metadata": make_metadata(score=score, duration=duration),
        "transcript": transcript,
    }


class _OfflinePipeline(PipelineABC):
    """Same operator order as HighQualitySpeechPipeline, with a fake serving."""

    def __init__(self, entry_file: str, cache_path: str, serving):
        super().__init__()
        self.storage = FileStorage(
            first_entry_file_name=entry_file,
            file_name_prefix="speech_quality",
            cache_path=cache_path,
            cache_type="jsonl",
        )
        self.llm_serving = serving
        self.op1 = HighQualitySpeechFilter(
            rule_check_score_scope=(60, 100),
            duration_scope=(30, 1800),
        )
        self.op2 = SpeechTranscriptCleaner(llm_serving=serving)
        self.op3 = SpeechScriptEnhancer(llm_serving=serving)

    def forward(self):
        self.op1.run(
            storage=self.storage.step(),
            input_key="metadata",
            output_key="speech_filter_label",
        )
        self.op2.run(
            storage=self.storage.step(),
            input_key="transcript",
            output_key="cleaned_transcript",
        )
        self.op3.run(
            storage=self.storage.step(),
            input_key="cleaned_transcript",
            output_key="annotation",
        )


@pytest.mark.cpu
def test_pipeline_runs_end_to_end(tmp_path):
    entry_file = tmp_path / "calls.jsonl"
    calls = [
        _make_call("CALL_KEEP_A", score=88, duration=132, turn_count=4),
        _make_call("CALL_DROP", score=45, duration=96, turn_count=2),
        _make_call("CALL_KEEP_B", score=76, duration=210, turn_count=4),
    ]
    with entry_file.open("w", encoding="utf-8") as handle:
        for call in calls:
            handle.write(json.dumps(call, ensure_ascii=False) + "\n")

    # Batch 1: cleaning (4 + 4 surviving turns). Batch 2: topic split (one per
    # call). Batch 3: chapter summaries (one per chapter).
    split_json = json.dumps(
        [{"section_name": "整体", "start_turn": 0, "end_turn": 3}],
        ensure_ascii=False,
    )
    serving = FakeServing(
        outputs=[
            [f"cleaned-{index}" for index in range(8)],
            [split_json, split_json],
            ["摘要", "摘要"],
        ]
    )

    pipeline = _OfflinePipeline(
        entry_file=str(entry_file),
        cache_path=str(tmp_path / "cache"),
        serving=serving,
    )
    # compile() validates that every input_key is produced upstream or present
    # in the entry file; a naming mismatch would raise KeyError here.
    pipeline.compile()
    pipeline.forward()

    assert len(serving.calls) == 3

    final_file = tmp_path / "cache" / "speech_quality_step3.jsonl"
    assert final_file.exists(), "the third step must write its own cache file"

    rows = [json.loads(line) for line in final_file.read_text(encoding="utf-8").splitlines()]
    assert [row["call_id"] for row in rows] == ["CALL_KEEP_A", "CALL_KEEP_B"]

    for row in rows:
        # Cleaning renamed the raw camelCase fields.
        assert set(row["cleaned_transcript"][0]) == {
            "speaker",
            "start_time",
            "end_time",
            "text",
        }
        assert row["cleaned_transcript"][0]["speaker"] == "客服"
        chapters = row["chapters"]
        assert len(chapters) == 1
        assert chapters[0]["chapter_summary"] == "摘要"
        assert len(chapters[0]["dialogue"]) == 4
        annotation = row["annotation"]
        assert set(annotation) == {"session", "json", "query"}


@pytest.mark.cpu
def test_pipeline_compile_rejects_missing_key(tmp_path):
    entry_file = tmp_path / "calls.jsonl"
    entry_file.write_text(
        json.dumps(_make_call("CALL_X", 88, 132, 2), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    class _BrokenPipeline(_OfflinePipeline):
        def forward(self):
            # op3 reads a key that no upstream operator produces.
            self.op3.run(
                storage=self.storage.step(),
                input_key="does_not_exist",
                output_key="annotation",
            )

    pipeline = _BrokenPipeline(
        entry_file=str(entry_file),
        cache_path=str(tmp_path / "cache"),
        serving=FakeServing(outputs=[[]]),
    )
    with pytest.raises(KeyError, match="does_not_exist"):
        pipeline.compile()
