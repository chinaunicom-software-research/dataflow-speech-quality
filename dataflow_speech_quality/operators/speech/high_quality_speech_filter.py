"""Rule-based filter for outbound customer-service call records."""

from tqdm import tqdm

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

# Enum values for the `call_complete_evaluate` option.
KEEP_INCOMPLETE_ONLY = 0
KEEP_COMPLETE_ONLY = 1
KEEP_ALL = 2


@OPERATOR_REGISTRY.register()
class HighQualitySpeechFilter(OperatorABC):
    """Keep only outbound calls whose QA scores and duration fall in the given ranges.

    Runs before the LLM-based operators: it needs the raw (camelCase) transcript
    fields, and dropping unqualified calls up front cuts the token cost of every
    downstream operator proportionally.
    """

    def __init__(
        self,
        rule_check_score_scope: tuple = (0, 100),
        duration_scope: tuple = (0, 3600),
        call_complete_evaluate: int = KEEP_ALL,
        level_evaluate_scope: tuple = (0, 5),
        opening_evaluate_scope: tuple = (0, 5),
        need_mining_ability_scope: tuple = (0, 5),
        objection_handling_ability_scope: tuple = (0, 5),
        clarity_of_expression_scope: tuple = (-2, 1),
        emotion_and_attitude_scope: tuple = (-1, 1),
    ):
        self.logger = get_logger()
        self.rule_check_score_scope = rule_check_score_scope
        self.duration_scope = duration_scope
        self.call_complete_evaluate = call_complete_evaluate
        self.level_evaluate_scope = level_evaluate_scope
        self.opening_evaluate_scope = opening_evaluate_scope
        self.need_mining_ability_scope = need_mining_ability_scope
        self.objection_handling_ability_scope = objection_handling_ability_scope
        self.clarity_of_expression_scope = clarity_of_expression_scope
        self.emotion_and_attitude_scope = emotion_and_attitude_scope
        self.logger.info(
            f"Initializing {self.__class__.__name__} with "
            f"rule_check_score_scope={rule_check_score_scope}, "
            f"duration_scope={duration_scope}, "
            f"call_complete_evaluate={call_complete_evaluate}..."
        )

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return (
                "该算子根据质检评分、通话时长、外呼完整性等 9 个维度过滤外呼通话记录，"
                "仅保留全部条件均满足的通话。\n"
                "输入参数：\n"
                "- input_key：元数据字段名，默认为'metadata'\n"
                "- rule_check_score_scope：质检评分范围 [min, max]，默认为 (0, 100)\n"
                "- duration_scope：通话时长范围（秒）[min, max]，默认为 (0, 3600)\n"
                "- call_complete_evaluate：外呼完整性，0=仅保留不完整，1=仅保留完整，2=全部保留，默认为 2\n"
                "- level_evaluate_scope：外呼等级评分范围，默认为 (0, 5)\n"
                "- opening_evaluate_scope：开场白评分范围，默认为 (0, 5)\n"
                "- need_mining_ability_scope：需求挖掘能力评分范围，默认为 (0, 5)\n"
                "- objection_handling_ability_scope：异议处理能力评分范围，默认为 (0, 5)\n"
                "- clarity_of_expression_scope：表达清晰度评分范围，默认为 (-2, 1)\n"
                "- emotion_and_attitude_scope：情绪态度评分范围，默认为 (-1, 1)\n"
                "输出参数：\n"
                "- 过滤后的DataFrame，仅保留通过全部条件的通话行\n"
                "- 新增'filter_failed_reasons'列记录未通过原因，便于回溯\n"
                "- 返回包含输出字段名的列表，用于后续算子引用"
            )
        elif lang == "en":
            return (
                "This operator filters outbound-call records across 9 QA dimensions, "
                "keeping only calls that satisfy every condition.\n"
                "Input Parameters:\n"
                "- input_key: Metadata field name, default is 'metadata'\n"
                "- rule_check_score_scope: QA score range [min, max], default is (0, 100)\n"
                "- duration_scope: Call duration range in seconds, default is (0, 3600)\n"
                "- call_complete_evaluate: 0=keep incomplete only, 1=keep complete only, "
                "2=keep all, default is 2\n"
                "- level_evaluate_scope: Call level score range, default is (0, 5)\n"
                "- opening_evaluate_scope: Opening score range, default is (0, 5)\n"
                "- need_mining_ability_scope: Need-mining score range, default is (0, 5)\n"
                "- objection_handling_ability_scope: Objection-handling score range, default is (0, 5)\n"
                "- clarity_of_expression_scope: Expression clarity score range, default is (-2, 1)\n"
                "- emotion_and_attitude_scope: Emotion and attitude score range, default is (-1, 1)\n"
                "Output Parameters:\n"
                "- Filtered DataFrame keeping only rows passing every condition\n"
                "- Adds a 'filter_failed_reasons' column recording why a call was dropped\n"
                "- List containing output field name for subsequent operator reference"
            )
        else:
            return (
                "HighQualitySpeechFilter keeps outbound calls whose QA scores and "
                "duration fall within the configured ranges."
            )

    def run(
        self,
        storage: DataFlowStorage,
        input_key: str = "metadata",
        output_key: str = "speech_filter_label",
        input_transcript_key: str = "transcript",
    ):
        self.input_key = input_key
        self.output_key = output_key
        self.transcript_key = input_transcript_key

        dataframe = storage.read("dataframe")
        self.logger.info(
            f"Running {self.__class__.__name__} with input_key = {self.input_key} "
            f"and output_key = {self.output_key}..."
        )

        labels, all_reasons = [], []
        for _, row in tqdm(
            dataframe.iterrows(),
            total=len(dataframe),
            desc=f"Implementing {self.__class__.__name__}",
        ):
            transcript = row.get(self.transcript_key) if self.transcript_key in dataframe.columns else None
            failed = self._check_one(row.get(self.input_key), transcript, row.get("call_id", ""))
            labels.append(0 if failed else 1)
            all_reasons.append(failed)

        dataframe[self.output_key] = labels
        dataframe["filter_failed_reasons"] = all_reasons
        filtered_dataframe = dataframe[dataframe[self.output_key] == 1]

        storage.write(filtered_dataframe)
        self.logger.info(
            f"Filtering completed. Total records passing filter: "
            f"{len(filtered_dataframe)}/{len(dataframe)}."
        )
        return [self.output_key]

    def _check_one(self, metadata, transcript, call_id: str) -> list:
        """Return a list of human-readable reasons; an empty list means the call passes.

        A single malformed record must never abort the whole operator, so any
        unexpected error is recorded as a filtering reason instead of being raised.
        """
        if not isinstance(metadata, dict):
            return ["元数据缺失或格式非法"]

        failed = []
        try:
            check_info = metadata.get("VISIT_CHECK_INFO", {}) or {}
            human_check = check_info.get("HUMAN_CHECK_RESULT", {}) or {}
            skill = human_check.get("SKILL_EVALUATE", {}) or {}

            # QA rule score.
            self._check_range(
                failed, "质检评分", check_info.get("RULE_CHECK_SCORE", 0), self.rule_check_score_scope
            )

            # Call completeness is an enum, not a range.
            complete_val = human_check.get("CALL_COMPLATE_EVALUATE", 0)
            if self.call_complete_evaluate == KEEP_INCOMPLETE_ONLY and complete_val != 0:
                failed.append(f"外呼完整性={complete_val}（要求0=不完整）")
            elif self.call_complete_evaluate == KEEP_COMPLETE_ONLY and complete_val != 1:
                failed.append(f"外呼完整性={complete_val}（要求1=完整）")

            self._check_range(
                failed, "外呼等级", human_check.get("LEVEL_EVALUATE", 0), self.level_evaluate_scope
            )
            self._check_range(
                failed, "开场白评价", skill.get("OPENING_EVALUATION", 0), self.opening_evaluate_scope
            )
            self._check_range(
                failed, "需求挖掘能力", skill.get("NEED_MINING_ABILITY", 0),
                self.need_mining_ability_scope,
            )
            self._check_range(
                failed, "异议处理能力", skill.get("OBJECTION_HANDLING_ABILITY", 0),
                self.objection_handling_ability_scope,
            )
            self._check_range(
                failed, "表达清晰度", skill.get("CLARITY_OF_EXPRESSION", 0),
                self.clarity_of_expression_scope,
            )
            self._check_range(
                failed, "情绪态度", skill.get("EMOTION_AND_ATTITUDE", 0),
                self.emotion_and_attitude_scope,
            )

            duration = self._resolve_duration(metadata, transcript)
            self._check_range(failed, "通话时长", duration, self.duration_scope, unit="秒")

        except Exception as e:
            self.logger.error(f"通话[{call_id}]：过滤核心逻辑执行异常：{e}", exc_info=True)
            return [f"过滤逻辑异常：{e}"]

        if failed:
            self.logger.warning(f"通话[{call_id}]：因以下条件不满足被过滤：{'; '.join(failed)}")
        return failed

    @staticmethod
    def _check_range(failed: list, name: str, value, scope: tuple, unit: str = "") -> None:
        low, high = scope[0], scope[1]
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            failed.append(f"{name}={value!r}（无法解析为数值）")
            return
        if not (low <= numeric <= high):
            failed.append(f"{name}={value}{unit}（要求[{low}, {high}]{unit}）")

    def _resolve_duration(self, metadata: dict, transcript) -> int:
        """Prefer the metadata duration, else derive it from transcript timestamps.

        Reads the raw camelCase keys, so this operator must run before cleaning.
        """
        visit_used_time = (metadata.get("VISIT_RECORD_INFO", {}) or {}).get("VISIT_USED_TIME", 0)
        try:
            return int(visit_used_time)
        except (ValueError, TypeError):
            pass

        if not transcript:
            return 0
        try:
            start = min(float(item.get("startTime", 0)) for item in transcript)
            end = max(float(item.get("endTime", 0)) for item in transcript)
            return round(end - start)
        except (TypeError, ValueError, AttributeError):
            return 0
