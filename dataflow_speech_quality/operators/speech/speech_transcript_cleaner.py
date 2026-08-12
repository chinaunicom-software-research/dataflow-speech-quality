"""LLM-based cleaning, normalization and de-identification of call transcripts."""

import unicodedata

from dataflow import get_logger
from dataflow.core import LLMServingABC, OperatorABC
from dataflow.core.prompt import PromptABC, prompt_restrict
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from dataflow_speech_quality.prompts.speech import SpeechCleaningPrompt

# Speaker id 1 is the agent; everything else is treated as the customer.
AGENT_SPEAKER_ID = 1


@prompt_restrict(SpeechCleaningPrompt)
@OPERATOR_REGISTRY.register()
class SpeechTranscriptCleaner(OperatorABC):
    """Clean every turn of a call transcript with one batched LLM request.

    Turns from all calls are flattened into a single batch and scattered back
    afterwards, instead of issuing one synchronous request per turn.
    """

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: PromptABC = None,
    ):
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or SpeechCleaningPrompt()
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return (
                "该算子调用大模型逐轮清洗通话转录文本，完成语气词去除、重复表述修正、"
                "数字/金额/时间标准化、同音错字与术语纠正，以及身份证号、手机号、银行卡号、"
                "地址等敏感信息脱敏；同时统一字段命名并丢弃纯标点或空白轮次。\n"
                "输入参数：\n"
                "- llm_serving：LLM服务对象，需实现LLMServingABC接口\n"
                "- prompt_template：清洗提示词模板，默认为SpeechCleaningPrompt\n"
                "- input_key：原始转录字段名，默认为'transcript'，元素含"
                "speakerId/startTime/endTime/content\n"
                "- output_key：清洗后转录字段名，默认为'cleaned_transcript'，元素含"
                "speaker/start_time/end_time/text\n"
                "输出参数：\n"
                "- 包含清洗后转录的DataFrame\n"
                "- 返回输出字段名，用于后续算子引用"
            )
        elif lang == "en":
            return (
                "This operator cleans each turn of a call transcript with an LLM: it removes "
                "filler words, fixes repetitions, normalizes numbers/amounts/times, corrects "
                "homophone and terminology errors, and de-identifies ID numbers, phone numbers, "
                "bank cards and addresses. Field names are normalized and blank or "
                "punctuation-only turns are dropped.\n"
                "Input Parameters:\n"
                "- llm_serving: LLM serving object implementing LLMServingABC interface\n"
                "- prompt_template: Cleaning prompt, default is SpeechCleaningPrompt\n"
                "- input_key: Raw transcript field, default is 'transcript', whose items carry "
                "speakerId/startTime/endTime/content\n"
                "- output_key: Cleaned transcript field, default is 'cleaned_transcript', whose "
                "items carry speaker/start_time/end_time/text\n"
                "Output Parameters:\n"
                "- DataFrame containing the cleaned transcript\n"
                "- Returns output field name for subsequent operator reference"
            )
        else:
            return (
                "SpeechTranscriptCleaner cleans, normalizes and de-identifies call "
                "transcripts turn by turn using an LLM."
            )

    def run(
        self,
        storage: DataFlowStorage,
        input_key: str = "transcript",
        output_key: str = "cleaned_transcript",
    ):
        self.input_key = input_key
        self.output_key = output_key

        dataframe = storage.read("dataframe")
        self.logger.info(
            f"Running {self.__class__.__name__} with input_key = {self.input_key} "
            f"and output_key = {self.output_key}..."
        )

        # Flatten every turn of every call into one batch, remembering where it came from.
        llm_inputs, index_map, originals = [], [], []
        for row_pos, turns in enumerate(dataframe[self.input_key]):
            if not turns:
                continue
            for turn_pos, turn in enumerate(turns):
                content = (turn or {}).get("content", "")
                llm_inputs.append(f"请清洗以下文本：{content}")
                index_map.append((row_pos, turn_pos))
                originals.append(content)

        self.logger.info(f"Loading, number of rows: {len(dataframe)}, turns: {len(llm_inputs)}")

        cleaned_texts = self._generate(llm_inputs, originals)

        # Scatter the results back into per-call transcripts.
        per_row_turns = {}
        for (row_pos, turn_pos), cleaned in zip(index_map, cleaned_texts):
            turn = dataframe[self.input_key].iloc[row_pos][turn_pos]
            processed = self._build_turn(turn, cleaned)
            if processed is not None:
                per_row_turns.setdefault(row_pos, []).append(processed)

        dataframe[self.output_key] = [
            per_row_turns.get(pos, []) for pos in range(len(dataframe))
        ]

        storage.write(dataframe)
        self.logger.info("Text cleaning completed.")
        return self.output_key

    def _generate(self, llm_inputs: list, originals: list) -> list:
        """Run the batch through the LLM, falling back to the original text on failure."""
        if not llm_inputs:
            return []
        try:
            self.logger.info("Generating text using the model...")
            outputs = self.llm_serving.generate_from_input(
                user_inputs=llm_inputs,
                system_prompt=self.prompt_template.build_prompt(),
            )
            self.logger.info("Text generation completed.")
        except Exception as e:
            # A failing LLM call must not abort the pipeline; keep the raw text.
            self.logger.error(f"Error during text cleaning: {e}. Keeping original content.")
            return list(originals)

        # Guard against a serving backend returning fewer results than requested.
        if outputs is None or len(outputs) != len(originals):
            self.logger.error(
                f"LLM returned {0 if outputs is None else len(outputs)} results for "
                f"{len(originals)} inputs; falling back to original content where missing."
            )
            outputs = list(outputs or [])
            outputs += originals[len(outputs):]
        return outputs

    def _build_turn(self, turn: dict, cleaned_text) -> dict:
        """Rename raw fields to the cleaned schema, dropping turns with no substance."""
        processed = {}
        if "speakerId" in turn:
            processed["speaker"] = "客服" if turn["speakerId"] == AGENT_SPEAKER_ID else "用户"
        if "startTime" in turn:
            processed["start_time"] = turn["startTime"]
        if "endTime" in turn:
            processed["end_time"] = turn["endTime"]

        if "content" in turn:
            final_text = str(cleaned_text if cleaned_text is not None else "").strip()
            if self.is_empty_or_punctuation(final_text):
                return None
            processed["text"] = final_text

        # Preserve any extra fields the source data carried.
        for key, value in turn.items():
            if key not in ("speakerId", "startTime", "endTime", "content"):
                processed[key] = value

        return processed

    @staticmethod
    def is_empty_or_punctuation(text) -> bool:
        """Return True when text is empty or contains no substantive characters."""
        if text is None:
            return True

        for char in str(text).strip():
            if char.isspace():
                continue

            # Ignore punctuation and invisible formatting/control characters.
            if unicodedata.category(char)[0] in ("P", "Z", "C"):
                continue

            return False

        return True
