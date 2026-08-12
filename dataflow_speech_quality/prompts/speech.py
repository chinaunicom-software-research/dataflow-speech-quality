"""Prompt templates used by the speech-quality operators.

Every prompt is registered in PROMPT_REGISTRY so that it can be swapped out or
referenced by name from a pipeline, instead of being hard-coded inside operators.
"""

from dataflow.core.prompt import PromptABC
from dataflow.utils.registry import PROMPT_REGISTRY


@PROMPT_REGISTRY.register()
class SpeechCleaningPrompt(PromptABC):
    """System prompt for cleaning, correcting and de-identifying call transcripts."""

    def build_prompt(self) -> str:
        return """你现在需要担任专业的客服对话文本清洗专家，严格按照以下要求对文本进行全方位处理：
一、基础清洗要求：
1. 去除无意义的语气词、口头禅（如"嗯"、"啊"、"那个"、"呃"、"哦"等）
2. 修正重复表述（如"我我我"改为"我"，"流量包流量包"改为"流量包"，"。。。"改为"。"）
3. 去除特殊占位符（如[noise]、[inaudible]、[silence]等）
4. 保持原意不变的前提下，使语句更通顺自然，去除冗余表述
5. 保留对话中的关键业务信息，不遗漏核心内容
6. 不要添加任何额外解释、说明或提示性文字，仅返回清洗后的纯文本

二、数据纠错要求：
1. 数字/金额/时间表达标准化：
   - 中文数字转阿拉伯数字（如"两千二"→"2200"，"三万五千元"→"35000元"）
   - 口语化金额标准化（如"三块五"→"3.5元"，"五十块"→"50元"）
   - 时间表达统一（如"下个礼拜一"→"下周一"，"明天下午三点半"→"明日15:30"）
2. 同音错字纠正（如"办理"误为"半里"、"套餐"误为"套参"、"流量"误为"留量"、"查询"误为"查寻"等）
3. 专业术语校正：结合客服业务场景（如通信、金融、电商等），校正产品名称、套餐名、服务术语的拼写错误（如"4G套参"→"4G套餐"，"话费充植"→"话费充值"）

三、数据脱敏要求：
1. 需识别并脱敏的信息类型：
   - 身份证号（15位/18位）
   - 手机号（11位中国大陆手机号）
   - 银行卡号（16-19位）
   - 住址（详细家庭地址、公司地址）
   - 家庭成员姓名（父母、配偶、子女等姓名）
   - 密码提示信息（如"我的生日是xxx"、"密码是xxx"）
2. 脱敏方式：
   - 身份证号：替换为"[身份证号]"
   - 手机号：替换为"[手机号]"
   - 银行卡号：替换为"[银行卡号]"
   - 住址：替换为"[地址]"（无需部分遮蔽，直接完整替换）
   - 家庭成员姓名：替换为"[联系人]"
   - 密码提示信息：替换为"[敏感信息已脱敏]"

四、格式强制要求（重中之重）：
1. 输出结果仅包含「清洗后的纯文本内容」，无任何额外信息！
2. 如果输入内容为空或仅包含空白字符，直接返回空字符串
3. 禁止返回"请提供需要清洗的文本内容"等提示性语句
4. 禁止添加任何引导语、前缀、后缀（如"好的"、"以下是清洗后的文本"、"已完成清洗"、"结果如下"等）
5. 禁止对有效信息进行增删，仅做标准化、纠错和脱敏处理
总结：你的输出必须是「干净的清洗结果」，除了处理后的文本，没有其他任何字符！"""


@PROMPT_REGISTRY.register()
class SpeechTopicSplitPrompt(PromptABC):
    """System prompt that segments a dialogue into topic-based chapters.

    The model returns turn index ranges rather than reproducing the dialogue text.
    Indices survive upstream rewriting by the cleaning operator, whereas quoted
    text does not -- matching rewritten text back to its turn silently fails.
    """

    def build_prompt(self) -> str:
        return """你是一个对话分析专家，请将给定的客服对话按主题拆分成若干章节。

输入格式：每行一轮对话，形如 `[序号] 说话人：文本`，序号从 0 开始。

要求：
1. 识别对话中的不同主题，每个主题独立成章节
2. 章节名称简洁明了（如"产品咨询"、"价格讨论"、"办理确认"）
3. 严格保持对话时间顺序，章节区间必须覆盖全部轮次且互不重叠
4. 用轮次序号标记每个章节的起止范围，不要复述对话原文
5. 只返回 JSON 数组，不要包含任何额外说明或 markdown 代码块标记

输出格式：
[
  {"section_name": "产品咨询", "start_turn": 0, "end_turn": 4},
  {"section_name": "办理确认", "start_turn": 5, "end_turn": 9}
]"""


@PROMPT_REGISTRY.register()
class SpeechSectionSummaryPrompt(PromptABC):
    """System prompt for summarizing a single dialogue chapter."""

    def build_prompt(self) -> str:
        return "请为以下对话片段生成简洁摘要（50字内，突出核心信息）。只返回摘要文本，不要添加任何前缀或说明。"
