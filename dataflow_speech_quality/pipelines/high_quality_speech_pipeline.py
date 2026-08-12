"""End-to-end pipeline for curating high-quality customer-service call scripts.

Operator order is fixed by the data contract, not by preference:

1. HighQualitySpeechFilter reads the raw camelCase transcript fields
   (startTime/endTime), so it must run before cleaning. Being rule-based, it also
   drops unqualified calls before any tokens are spent.
2. SpeechTranscriptCleaner renames fields to the cleaned schema
   (speaker/start_time/end_time/text).
3. SpeechScriptEnhancer consumes that cleaned schema, so it runs last.

Run it with:
    python -m dataflow_speech_quality.pipelines.high_quality_speech_pipeline
"""

import os

from dataflow.pipeline import PipelineABC
from dataflow.serving import APILLMServing_request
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

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


class HighQualitySpeechPipeline(PipelineABC):
    """Filter -> Clean -> Enhance over a jsonl file of one call per row."""

    def __init__(
        self,
        first_entry_file_name: str = None,
        cache_path: str = "./cache",
        api_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        model_name: str = "qwen-plus",
    ):
        super().__init__()
        self.storage = FileStorage(
            first_entry_file_name=first_entry_file_name
            or os.path.join(DATA_DIR, "example_calls.jsonl"),
            file_name_prefix="speech_quality",
            cache_path=cache_path,
            cache_type="jsonl",
        )
        # Reads the API key from the environment; see README for the variable name.
        self.llm_serving = APILLMServing_request(
            api_url=api_url,
            model_name=model_name,
        )
        self.op1 = HighQualitySpeechFilter(
            rule_check_score_scope=(60, 100),
            duration_scope=(30, 1800),
        )
        self.op2 = SpeechTranscriptCleaner(llm_serving=self.llm_serving)
        self.op3 = SpeechScriptEnhancer(llm_serving=self.llm_serving)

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


if __name__ == "__main__":
    pipeline = HighQualitySpeechPipeline()
    pipeline.compile()
    pipeline.forward()
