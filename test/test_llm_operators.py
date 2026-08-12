"""Offline tests for the two LLM-backed operators, using a fake serving object."""

import pandas as pd
import pytest

from dataflow_speech_quality.operators.speech.speech_script_enhancer import (
    SpeechScriptEnhancer,
)
from dataflow_speech_quality.operators.speech.speech_transcript_cleaner import (
    SpeechTranscriptCleaner,
)
from conftest import FakeServing, FakeStorage, make_metadata


RAW_TURNS = [
    {"speakerId": 1, "startTime": 0.0, "endTime": 4.2, "content": "嗯，您好，请问是本人吗？"},
    {"speakerId": 2, "startTime": 4.5, "endTime": 6.8, "content": "啊对对，是我。"},
]


@pytest.mark.cpu
def test_cleaner_batches_all_turns_in_one_request():
    """Every turn across every call must go out in a single batched call."""
    dataframe = pd.DataFrame(
        [
            {"call_id": "a", "transcript": RAW_TURNS},
            {"call_id": "b", "transcript": RAW_TURNS},
        ]
    )
    serving = FakeServing(echo=True)
    storage = FakeStorage(dataframe)
    SpeechTranscriptCleaner(llm_serving=serving).run(storage=storage)

    assert len(serving.calls) == 1, "cleaner should issue exactly one batch"
    assert len(serving.calls[0]) == 4, "batch should hold all 4 turns from both calls"
    assert len(storage.written) == 2


@pytest.mark.cpu
def test_cleaner_renames_fields_and_maps_speaker():
    dataframe = pd.DataFrame([{"call_id": "a", "transcript": RAW_TURNS}])
    serving = FakeServing(outputs=["客服文本", "用户文本"])
    storage = FakeStorage(dataframe)
    SpeechTranscriptCleaner(llm_serving=serving).run(storage=storage)

    cleaned = storage.written.iloc[0]["cleaned_transcript"]
    assert cleaned[0] == {
        "speaker": "客服",
        "start_time": 0.0,
        "end_time": 4.2,
        "text": "客服文本",
    }
    assert cleaned[1]["speaker"] == "用户"


@pytest.mark.cpu
def test_cleaner_drops_punctuation_only_turns():
    dataframe = pd.DataFrame([{"call_id": "a", "transcript": RAW_TURNS}])
    serving = FakeServing(outputs=["。。。", "有效内容"])
    storage = FakeStorage(dataframe)
    SpeechTranscriptCleaner(llm_serving=serving).run(storage=storage)

    cleaned = storage.written.iloc[0]["cleaned_transcript"]
    assert len(cleaned) == 1
    assert cleaned[0]["text"] == "有效内容"


@pytest.mark.cpu
def test_cleaner_falls_back_to_original_text_on_llm_failure():
    """An LLM outage must degrade to raw text, not abort the pipeline."""
    dataframe = pd.DataFrame([{"call_id": "a", "transcript": RAW_TURNS}])
    storage = FakeStorage(dataframe)
    SpeechTranscriptCleaner(llm_serving=FakeServing(fail=True)).run(storage=storage)

    cleaned = storage.written.iloc[0]["cleaned_transcript"]
    assert cleaned[0]["text"] == RAW_TURNS[0]["content"]


@pytest.mark.cpu
def test_cleaner_pads_short_llm_response():
    """Fewer results than inputs must not misalign turns."""
    dataframe = pd.DataFrame([{"call_id": "a", "transcript": RAW_TURNS}])
    storage = FakeStorage(dataframe)
    SpeechTranscriptCleaner(llm_serving=FakeServing(outputs=["只有一条"])).run(storage=storage)

    cleaned = storage.written.iloc[0]["cleaned_transcript"]
    assert cleaned[0]["text"] == "只有一条"
    assert cleaned[1]["text"] == RAW_TURNS[1]["content"]


CLEANED_TURNS = [
    {"speaker": "客服", "start_time": 0.0, "end_time": 4.2, "text": "您好，请问是本人吗？"},
    {"speaker": "用户", "start_time": 4.5, "end_time": 6.8, "text": "是我。"},
    {"speaker": "客服", "start_time": 7.0, "end_time": 15.4, "text": "为您推荐5G流量包。"},
    {"speaker": "用户", "start_time": 15.6, "end_time": 22.0, "text": "多少钱一个月？"},
]


@pytest.mark.cpu
def test_enhancer_locates_chapters_by_turn_index():
    """Chapters are sliced by index, so rewritten wording cannot drop turns."""
    dataframe = pd.DataFrame(
        [{"call_id": "a", "metadata": make_metadata(), "cleaned_transcript": CLEANED_TURNS}]
    )
    split = '[{"section_name": "身份确认", "start_turn": 0, "end_turn": 1}, ' \
            '{"section_name": "套餐推荐", "start_turn": 2, "end_turn": 3}]'
    serving = FakeServing(outputs=[[split], ["摘要一", "摘要二"]])
    storage = FakeStorage(dataframe)
    SpeechScriptEnhancer(llm_serving=serving).run(storage=storage)

    chapters = storage.written.iloc[0]["chapters"]
    assert [c["chapter_title"] for c in chapters] == ["身份确认", "套餐推荐"]
    assert [c["chapter_id"] for c in chapters] == ["CHAP_001", "CHAP_002"]
    # No turn is lost: 2 + 2 == 4
    assert sum(len(c["dialogue"]) for c in chapters) == len(CLEANED_TURNS)
    assert chapters[0]["chapter_summary"] == "摘要一"
    assert chapters[1]["chapter_summary"] == "摘要二"
    # Chapter timestamps come from the sliced turns, formatted as MM:SS.mmm.
    assert chapters[0]["chapter_start_time"] == "00:00.000"
    assert chapters[1]["chapter_end_time"] == "00:22.000"
    assert len(serving.calls) == 2, "one batch for splitting, one for summaries"


@pytest.mark.cpu
def test_enhancer_strips_markdown_fence():
    dataframe = pd.DataFrame(
        [{"call_id": "a", "metadata": make_metadata(), "cleaned_transcript": CLEANED_TURNS}]
    )
    fenced = '```json\n[{"section_name": "全部", "start_turn": 0, "end_turn": 3}]\n```'
    serving = FakeServing(outputs=[[fenced], ["摘要"]])
    storage = FakeStorage(dataframe)
    SpeechScriptEnhancer(llm_serving=serving).run(storage=storage)

    chapters = storage.written.iloc[0]["chapters"]
    assert len(chapters) == 1
    assert chapters[0]["chapter_title"] == "全部"


@pytest.mark.cpu
def test_enhancer_falls_back_to_single_chapter_on_bad_json():
    dataframe = pd.DataFrame(
        [{"call_id": "a", "metadata": make_metadata(), "cleaned_transcript": CLEANED_TURNS}]
    )
    serving = FakeServing(outputs=[["not json at all"], ["摘要"]])
    storage = FakeStorage(dataframe)
    SpeechScriptEnhancer(llm_serving=serving).run(storage=storage)

    chapters = storage.written.iloc[0]["chapters"]
    assert len(chapters) == 1
    assert chapters[0]["chapter_title"] == "默认章节"
    assert len(chapters[0]["dialogue"]) == len(CLEANED_TURNS)


@pytest.mark.cpu
def test_enhancer_clamps_out_of_range_indices():
    dataframe = pd.DataFrame(
        [{"call_id": "a", "metadata": make_metadata(), "cleaned_transcript": CLEANED_TURNS}]
    )
    split = '[{"section_name": "越界", "start_turn": -5, "end_turn": 99}]'
    serving = FakeServing(outputs=[[split], ["摘要"]])
    storage = FakeStorage(dataframe)
    SpeechScriptEnhancer(llm_serving=serving).run(storage=storage)

    chapters = storage.written.iloc[0]["chapters"]
    assert len(chapters[0]["dialogue"]) == len(CLEANED_TURNS)


@pytest.mark.cpu
def test_enhancer_builds_annotation_record():
    dataframe = pd.DataFrame(
        [{"call_id": "a", "metadata": make_metadata(score=88), "cleaned_transcript": CLEANED_TURNS}]
    )
    split = '[{"section_name": "全部", "start_turn": 0, "end_turn": 3}]'
    serving = FakeServing(outputs=[[split], ["摘要"]])
    storage = FakeStorage(dataframe)
    SpeechScriptEnhancer(llm_serving=serving).run(storage=storage)

    annotation = storage.written.iloc[0]["annotation"]
    assert set(annotation) == {"session", "json", "query"}
    assert annotation["session"] == "ORD000"  # first 6 chars of ORD0001
    assert annotation["json"]["call_id"] == "C1"
    assert annotation["json"]["VISIT_CHECK_INFO"] == 88
    assert annotation["query"] == storage.written.iloc[0]["chapters"]


@pytest.mark.cpu
@pytest.mark.parametrize(
    "seconds,expected",
    [(0, "00:00.000"), (6.8, "00:06.800"), (65.25, "01:05.250"), (600, "10:00.000"), ("bad", "00:00.000")],
)
def test_timestamp_format_uses_decimal_before_millis(seconds, expected):
    """MM:SS.mmm -- the legacy implementation wrongly used a colon before millis."""
    assert SpeechScriptEnhancer.seconds_to_mmssmmm(seconds) == expected
