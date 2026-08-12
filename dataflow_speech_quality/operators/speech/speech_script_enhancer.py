"""Topic segmentation, chapter summarization and annotation-dataset assembly."""

import json

from dataflow import get_logger
from dataflow.core import LLMServingABC, OperatorABC
from dataflow.core.prompt import PromptABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from dataflow_speech_quality.prompts.speech import (
    SpeechSectionSummaryPrompt,
    SpeechTopicSplitPrompt,
)

TOPIC_SPLIT_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "section_name": {"type": "string"},
            "start_turn": {"type": "integer"},
            "end_turn": {"type": "integer"},
        },
        "required": ["section_name", "start_turn", "end_turn"],
    },
}


@OPERATOR_REGISTRY.register()
class SpeechScriptEnhancer(OperatorABC):
    """Split a cleaned transcript into topic chapters and build the annotation record.

    Consumes `cleaned_transcript`, so it must run after SpeechTranscriptCleaner.
    Chapters are located by turn index rather than by matching quoted text, because
    the cleaning step rewrites wording and substring matching would silently drop turns.
    """

    def __init__(
        self,
        llm_serving: LLMServingABC,
        topic_split_prompt: PromptABC = None,
        section_summary_prompt: PromptABC = None,
    ):
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.topic_split_prompt = topic_split_prompt or SpeechTopicSplitPrompt()
        self.section_summary_prompt = section_summary_prompt or SpeechSectionSummaryPrompt()
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return (
                "该算子对清洗后的通话转录进行增强：调用大模型按主题拆分对话章节、为每个章节"
                "生成摘要、将章节与时间序列对话建立对应关系，并结合元数据生成标注数据集条目。"
                "章节定位采用轮次序号而非原文匹配，避免清洗改写导致对话丢失。\n"
                "输入参数：\n"
                "- llm_serving：LLM服务对象，需实现LLMServingABC接口\n"
                "- topic_split_prompt：主题拆分提示词，默认为SpeechTopicSplitPrompt\n"
                "- section_summary_prompt：章节摘要提示词，默认为SpeechSectionSummaryPrompt\n"
                "- input_key：清洗后转录字段名，默认为'cleaned_transcript'\n"
                "- output_key：标注数据字段名，默认为'annotation'\n"
                "- input_metadata_key：元数据字段名，默认为'metadata'\n"
                "- output_chapters_key：章节信息字段名，默认为'chapters'\n"
                "输出参数：\n"
                "- 包含章节信息与标注数据的DataFrame\n"
                "- 返回输出字段名，用于后续算子引用"
            )
        elif lang == "en":
            return (
                "This operator enriches a cleaned transcript: an LLM segments the dialogue "
                "into topic chapters, summarizes each chapter, aligns chapters with the "
                "dialogue timeline, and assembles an annotation record together with call "
                "metadata. Chapters are located by turn index rather than text matching, so "
                "rewritten wording cannot cause turns to be dropped.\n"
                "Input Parameters:\n"
                "- llm_serving: LLM serving object implementing LLMServingABC interface\n"
                "- topic_split_prompt: Topic segmentation prompt, default SpeechTopicSplitPrompt\n"
                "- section_summary_prompt: Chapter summary prompt, default SpeechSectionSummaryPrompt\n"
                "- input_key: Cleaned transcript field, default is 'cleaned_transcript'\n"
                "- output_key: Annotation field, default is 'annotation'\n"
                "- input_metadata_key: Metadata field, default is 'metadata'\n"
                "- output_chapters_key: Chapter field, default is 'chapters'\n"
                "Output Parameters:\n"
                "- DataFrame containing chapters and annotation records\n"
                "- Returns output field name for subsequent operator reference"
            )
        else:
            return (
                "SpeechScriptEnhancer segments cleaned transcripts into summarized topic "
                "chapters and builds annotation records."
            )

    def run(
        self,
        storage: DataFlowStorage,
        input_key: str = "cleaned_transcript",
        output_key: str = "annotation",
        input_metadata_key: str = "metadata",
        output_chapters_key: str = "chapters",
    ):
        self.input_key = input_key
        self.output_key = output_key
        self.metadata_key = input_metadata_key
        self.chapters_key = output_chapters_key

        dataframe = storage.read("dataframe")
        self.logger.info(
            f"Running {self.__class__.__name__} with input_key = {self.input_key} "
            f"and output_key = {self.output_key}..."
        )

        transcripts = list(dataframe[self.input_key])

        # Step 1: batch topic segmentation, one request per call.
        sections_per_row = self._split_topics(transcripts)

        # Step 2: batch chapter summaries, one request per chapter across all calls.
        self._summarize_sections(sections_per_row, transcripts)

        # Step 3: assemble chapters and annotation records.
        all_chapters, all_annotations = [], []
        for row_pos, sections in enumerate(sections_per_row):
            chapters = self._build_chapters(sections, transcripts[row_pos])
            metadata = dataframe[self.metadata_key].iloc[row_pos] if self.metadata_key in dataframe.columns else {}
            all_chapters.append(chapters)
            all_annotations.append(self._build_annotation(metadata or {}, chapters))

        dataframe[self.chapters_key] = all_chapters
        dataframe[self.output_key] = all_annotations

        storage.write(dataframe)
        self.logger.info("Script enhancement completed.")
        return self.output_key

    def _split_topics(self, transcripts: list) -> list:
        """Ask the LLM for chapter boundaries as turn index ranges."""
        llm_inputs, positions = [], []
        for row_pos, turns in enumerate(transcripts):
            if not turns:
                continue
            numbered = "\n".join(
                f"[{i}] {t.get('speaker', '')}：{t.get('text', '')}" for i, t in enumerate(turns)
            )
            llm_inputs.append(numbered)
            positions.append(row_pos)

        results = [None] * len(transcripts)
        if llm_inputs:
            try:
                outputs = self.llm_serving.generate_from_input(
                    user_inputs=llm_inputs,
                    system_prompt=self.topic_split_prompt.build_prompt(),
                    json_schema=TOPIC_SPLIT_SCHEMA,
                )
            except TypeError:
                # Not every serving backend accepts json_schema; retry without it.
                outputs = self.llm_serving.generate_from_input(
                    user_inputs=llm_inputs,
                    system_prompt=self.topic_split_prompt.build_prompt(),
                )
            except Exception as e:
                self.logger.error(f"Topic segmentation failed: {e}. Falling back to a single chapter.")
                outputs = [None] * len(llm_inputs)

            for pos, raw in zip(positions, outputs or []):
                results[pos] = self._parse_sections(raw, len(transcripts[pos]))

        # Any call without a usable segmentation becomes one whole-dialogue chapter.
        for row_pos, turns in enumerate(transcripts):
            if results[row_pos] is None:
                results[row_pos] = self._default_sections(turns)
        return results

    def _parse_sections(self, raw, turn_count: int) -> list:
        """Parse and sanity-check the LLM's chapter boundaries."""
        if raw is None:
            return None
        try:
            if isinstance(raw, (list, dict)):
                sections = raw
            else:
                text = str(raw).strip()
                # Strip markdown fences if the model added them despite instructions.
                if text.startswith("```json"):
                    text = text[7:]
                elif text.startswith("```"):
                    text = text[3:]
                if text.endswith("```"):
                    text = text[:-3]
                sections = json.loads(text.strip())

            if not isinstance(sections, list) or not sections:
                self.logger.error("主题拆分结果格式不符合要求")
                return None

            cleaned = []
            for sec in sections:
                if not isinstance(sec, dict) or "section_name" not in sec:
                    continue
                try:
                    start = max(0, int(sec.get("start_turn", 0)))
                    end = min(turn_count - 1, int(sec.get("end_turn", turn_count - 1)))
                except (TypeError, ValueError):
                    continue
                if start > end:
                    continue
                cleaned.append(
                    {"section_name": str(sec["section_name"]), "start_turn": start, "end_turn": end}
                )
            return cleaned or None
        except json.JSONDecodeError:
            self.logger.error(f"主题拆分结果不是有效JSON: {str(raw)[:100]}...")
            return None
        except Exception as e:
            self.logger.error(f"主题拆分解析异常: {e}")
            return None

    @staticmethod
    def _default_sections(turns) -> list:
        if not turns:
            return []
        return [{"section_name": "默认章节", "start_turn": 0, "end_turn": len(turns) - 1}]

    def _summarize_sections(self, sections_per_row: list, transcripts: list) -> None:
        """Summarize every chapter of every call in a single batch, in place."""
        llm_inputs, targets = [], []
        for row_pos, sections in enumerate(sections_per_row):
            for section in sections:
                turns = transcripts[row_pos][section["start_turn"]: section["end_turn"] + 1]
                content = "\n".join(
                    f"{t.get('speaker', '')}：{t.get('text', '')}" for t in turns
                )
                llm_inputs.append(content)
                targets.append(section)

        if not llm_inputs:
            return
        try:
            summaries = self.llm_serving.generate_from_input(
                user_inputs=llm_inputs,
                system_prompt=self.section_summary_prompt.build_prompt(),
            )
        except Exception as e:
            self.logger.error(f"章节摘要生成异常: {e}")
            summaries = None

        summaries = list(summaries or [])
        for idx, section in enumerate(targets):
            summary = summaries[idx] if idx < len(summaries) else None
            section["summary"] = str(summary).strip() if summary else "摘要生成失败"

    def _build_chapters(self, sections: list, turns: list) -> list:
        """Slice the transcript by turn index and attach timestamps to each chapter."""
        chapters = []
        for i, section in enumerate(sections, 1):
            span = turns[section["start_turn"]: section["end_turn"] + 1]
            dialogues = [
                {
                    "speaker": t.get("speaker", ""),
                    "text": str(t.get("text", "")).strip(),
                    "start_time": self.seconds_to_mmssmmm(t.get("start_time", 0)),
                    "end_time": self.seconds_to_mmssmmm(t.get("end_time", 0)),
                }
                for t in span
            ]
            chapters.append(
                {
                    "chapter_id": f"CHAP_{i:03d}",
                    "chapter_title": section.get("section_name", ""),
                    "chapter_summary": section.get("summary", ""),
                    "chapter_start_time": dialogues[0]["start_time"] if dialogues else "",
                    "chapter_end_time": dialogues[-1]["end_time"] if dialogues else "",
                    "dialogue": dialogues,
                    "chapter_evaluate": "章节评价",
                    "chapter_label": "chapter_label",
                    "answer_type": "answer_type1",
                }
            )
        return chapters

    @staticmethod
    def seconds_to_mmssmmm(seconds) -> str:
        """Format a second count as MM:SS.mmm."""
        try:
            total = float(seconds)
        except (TypeError, ValueError):
            total = 0.0
        minutes = int(total // 60)
        remaining = total % 60
        milliseconds = int(round((remaining - int(remaining)) * 1000))
        return f"{minutes:02d}:{int(remaining):02d}.{milliseconds:03d}"

    @staticmethod
    def _build_annotation(metadata: dict, chapters: list) -> dict:
        """Assemble one annotation record from call metadata and chapters."""
        order_info = metadata.get("ORDER_INFO", {}) or {}
        visit_record = metadata.get("VISIT_RECORD_INFO", {}) or {}
        check_info = metadata.get("VISIT_CHECK_INFO", {}) or {}
        human_check = check_info.get("HUMAN_CHECK_RESULT", {}) or {}
        skill = human_check.get("SKILL_EVALUATE", {}) or {}

        order_id = order_info.get("ORDER_ID", "")
        session_id = order_id[:6] if order_id else "1"

        json_field = {
            "call_id": visit_record.get("CALL_ID", ""),
            "PROVINCE_CODE": order_info.get("PROVINCE_CODE", "省分编码"),
            "NET_TYPE_CODE": order_info.get("NET_TYPE_CODE", "网别"),
            "SCENE_TYPE": order_info.get("SCENE_TYPE", "场景类型"),
            "ORDER_KIND": order_info.get("ORDER_KIND", "订单类型"),
            "VISIT_USED_TIME": visit_record.get("VISIT_USED_TIME", "外呼时长"),
            "CUSTOMER_PROFILE": metadata.get("CUSTOMER_PROFILE", "客户画像信息"),
            "IVR_URL": visit_record.get("IVR_URL", "通话录音URL"),
            "CANCEL_TAG": order_info.get("CANCEL_TAG", "退单标识编码"),
            "VISIT_CHECK_INFO": check_info.get("RULE_CHECK_SCORE", "质检得分"),
            "CALL_COMPLATE_EVALUATE": human_check.get("CALL_COMPLATE_EVALUATE", "外呼完整性"),
            "LEVEL_EVALUATE": human_check.get("LEVEL_EVALUATE", "外呼等级"),
            "OPENING_EVALUATION": skill.get("OPENING_EVALUATION", "开场白评分"),
            "NEED_MINING_ABILITY": skill.get("NEED_MINING_ABILITY", "需求挖掘能力评分"),
            "OBJECTION_HANDLING_ABILITY": skill.get(
                "OBJECTION_HANDLING_ABILITY", "异议处理能力评分"
            ),
            "CLARITY_OF_EXPRESSION": skill.get("CLARITY_OF_EXPRESSION", "表达清晰度评分"),
            "EMOTION_AND_ATTITUDE": skill.get("EMOTION_AND_ATTITUDE", "外呼情绪及态度评分"),
        }

        return {"session": session_id, "json": json_field, "query": chapters}
