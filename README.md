# DataFlow Speech Quality

> A [DataFlow](https://github.com/OpenDCAI/DataFlow) extension for curating high-quality customer-service call scripts.

本仓库是一个 **DataFlow Extension**：安装后只要 `import dataflow_speech_quality`，其中的算子就会自动注册进 DataFlow 的算子注册机，可与主仓库算子自由组合使用。

三个算子覆盖从原始外呼录音转录到可用于训练的标注数据集的完整链路：规则过滤 → 大模型清洗脱敏 → 主题章节化与标注数据生成。

## 安装

从 GitHub 安装：

```bash
pip install git+https://github.com/chinaunicom-software-research/dataflow-speech-quality.git
```

从源码安装（开发模式）：

```bash
git clone https://github.com/chinaunicom-software-research/dataflow-speech-quality.git
cd dataflow-speech-quality
pip install -e .
```

> 要求 Python 3.10–3.12。DataFlow 依赖 `torch`，Python 3.13 目前没有匹配的发行版。

## 快速开始

```python
from dataflow.utils.registry import OPERATOR_REGISTRY

# 这一行触发本包全部算子与 Prompt 的注册
import dataflow_speech_quality

print("HighQualitySpeechFilter" in OPERATOR_REGISTRY._obj_map)  # True
```

跑通内置示例流水线（3 通合成通话，其中 1 通会被过滤）：

```bash
export DF_API_KEY="your-api-key"
python -m dataflow_speech_quality.pipelines.high_quality_speech_pipeline
```

## 算子

### HighQualitySpeechFilter

按 9 个质检维度过滤外呼通话，仅保留全部条件均满足的通话。纯规则实现，不调用大模型，因此放在流水线最前端可显著降低下游 token 成本。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `rule_check_score_scope` | `(0, 100)` | 质检评分范围 |
| `duration_scope` | `(0, 3600)` | 通话时长范围（秒） |
| `call_complete_evaluate` | `2` | `0`=仅保留不完整，`1`=仅保留完整，`2`=全部保留 |
| `level_evaluate_scope` | `(0, 5)` | 外呼等级评分范围 |
| `opening_evaluate_scope` | `(0, 5)` | 开场白评分范围 |
| `need_mining_ability_scope` | `(0, 5)` | 需求挖掘能力评分范围 |
| `objection_handling_ability_scope` | `(0, 5)` | 异议处理能力评分范围 |
| `clarity_of_expression_scope` | `(-2, 1)` | 表达清晰度评分范围 |
| `emotion_and_attitude_scope` | `(-1, 1)` | 情绪态度评分范围 |

`run()` 参数：`input_key="metadata"`、`output_key="speech_filter_label"`、`input_transcript_key="transcript"`。

未通过的原因会写入 `filter_failed_reasons` 列，便于回溯具体是哪个维度不达标。通话时长优先取元数据 `VISIT_USED_TIME`，取不到则从转录首尾时间戳倒算。

### SpeechTranscriptCleaner

调用大模型逐轮清洗转录文本，一次性完成四类处理：

- **基础清洗**：去语气词、修正重复表述、去除 `[noise]` 等占位符
- **数据纠错**：中文数字转阿拉伯数字、口语金额与时间标准化、同音错字与业务术语校正
- **数据脱敏**：身份证号、手机号、银行卡号、地址、家庭成员姓名、密码提示信息
- **字段规整**：`speakerId`→`speaker`（`1` 映射为「客服」）、`startTime`→`start_time`、`endTime`→`end_time`、`content`→`text`；丢弃纯标点或空白轮次

| 参数 | 默认值 | 说明 |
|---|---|---|
| `llm_serving` | 必填 | 实现 `LLMServingABC` 的服务对象 |
| `prompt_template` | `SpeechCleaningPrompt` | 清洗提示词，可替换 |

`run()` 参数：`input_key="transcript"`、`output_key="cleaned_transcript"`。

所有通话的所有轮次会展平成**单个批次**发送，而非逐条串行请求。大模型调用失败时回退原文，不中断流水线。

### SpeechScriptEnhancer

对清洗后的转录做主题章节化，并生成标注数据集条目：

1. 大模型按主题拆分章节，**返回轮次序号区间**而非复述原文
2. 批量生成各章节摘要
3. 按序号切片回填时间戳，组装 `chapters`
4. 结合元数据生成 `annotation`（`session` / `json` / `query` 三字段结构）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `llm_serving` | 必填 | 实现 `LLMServingABC` 的服务对象 |
| `topic_split_prompt` | `SpeechTopicSplitPrompt` | 主题拆分提示词 |
| `section_summary_prompt` | `SpeechSectionSummaryPrompt` | 章节摘要提示词 |

`run()` 参数：`input_key="cleaned_transcript"`、`output_key="annotation"`、`input_metadata_key="metadata"`、`output_chapters_key="chapters"`。

依赖 `cleaned_transcript`，必须排在清洗算子之后。

## 算子顺序

顺序由数据契约锁定，不可调整：

```
HighQualitySpeechFilter → SpeechTranscriptCleaner → SpeechScriptEnhancer
```

- Filter 读取原始驼峰字段（`startTime`/`endTime`），必须在清洗**之前**
- Enhance 读取清洗后的下划线字段（`speaker`/`text`/`start_time`），必须在清洗**之后**

## 数据格式

一行一通通话的 jsonl。列约定如下：

| 列 | 类型 | 含义 | 生产者 |
|---|---|---|---|
| `call_id` | str | 通话唯一标识 | 数据准备 |
| `metadata` | dict | 订单信息、质检评分等原始元数据 | 数据准备 |
| `transcript` | list[dict] | 原始转录，元素含 `speakerId`/`startTime`/`endTime`/`content` | 数据准备 |
| `speech_filter_label` | int | `1` 表示通过过滤 | Filter |
| `filter_failed_reasons` | list[str] | 未通过的具体原因 | Filter |
| `cleaned_transcript` | list[dict] | 清洗后，元素含 `speaker`/`start_time`/`end_time`/`text` | Clean |
| `chapters` | list[dict] | 章节 + 摘要 + 时间区间 | Enhance |
| `annotation` | dict | 标注数据集条目 | Enhance |

如果原始数据是按文件名前缀配对的目录（`{prefix}_metadata.json` + `{prefix}_transcription_script_0.json`），用附带脚本转换：

```bash
python scripts/prepare_calls.py /path/to/raw_dir output.jsonl
```

## Pipeline

```python
from dataflow.pipeline import PipelineABC
from dataflow.serving import APILLMServing_request
from dataflow.utils.storage import FileStorage

from dataflow_speech_quality.operators.speech.high_quality_speech_filter import HighQualitySpeechFilter
from dataflow_speech_quality.operators.speech.speech_transcript_cleaner import SpeechTranscriptCleaner
from dataflow_speech_quality.operators.speech.speech_script_enhancer import SpeechScriptEnhancer


class HighQualitySpeechPipeline(PipelineABC):
    def __init__(self):
        super().__init__()
        self.storage = FileStorage(
            first_entry_file_name="example_calls.jsonl",
            file_name_prefix="speech_quality",
            cache_path="./cache",
            cache_type="jsonl",
        )
        self.llm_serving = APILLMServing_request(
            api_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            model_name="qwen-plus",
        )
        self.op1 = HighQualitySpeechFilter(rule_check_score_scope=(60, 100))
        self.op2 = SpeechTranscriptCleaner(llm_serving=self.llm_serving)
        self.op3 = SpeechScriptEnhancer(llm_serving=self.llm_serving)

    def forward(self):
        self.op1.run(storage=self.storage.step(), input_key="metadata",
                     output_key="speech_filter_label")
        self.op2.run(storage=self.storage.step(), input_key="transcript",
                     output_key="cleaned_transcript")
        self.op3.run(storage=self.storage.step(), input_key="cleaned_transcript",
                     output_key="annotation")


pipeline = HighQualitySpeechPipeline()
pipeline.compile()
pipeline.forward()
```

每个算子都要传 `self.storage.step()`——它返回浅拷贝并递增步进计数，step N 的输出即 step N+1 的输入，缓存落在 `{cache_path}/speech_quality_step{n}.jsonl`。必须先 `compile()` 再 `forward()`：`compile()` 会构建算子依赖图并校验字段完整性。

## LLM 配置

算子只依赖 `LLMServingABC` 接口，任何 DataFlow serving 实现都可以用：

```python
from dataflow.serving import APILLMServing_request, LocalModelLLMServing_vllm

# 云端 API
serving = APILLMServing_request(
    api_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    model_name="qwen-plus",
)

# 本地推理
serving = LocalModelLLMServing_vllm(hf_model_name_or_path="Qwen/Qwen2.5-7B-Instruct")
```

API key 通过环境变量提供，具体变量名以 DataFlow 主仓库 serving 实现为准（`APILLMServing_request` 默认读 `DF_API_KEY`）。

## Prompt

三个 Prompt 均注册在 `PROMPT_REGISTRY`，可整体替换：

| 类 | 用途 |
|---|---|
| `SpeechCleaningPrompt` | 清洗 + 纠错 + 脱敏的系统提示词 |
| `SpeechTopicSplitPrompt` | 主题章节拆分（输出轮次序号区间） |
| `SpeechSectionSummaryPrompt` | 章节摘要 |

```python
from dataflow.core.prompt import DIYPromptABC

class MyCleaningPrompt(DIYPromptABC):
    def build_prompt(self) -> str:
        return "你的自定义清洗要求..."

op = SpeechTranscriptCleaner(llm_serving=serving, prompt_template=MyCleaningPrompt())
```

## 测试

```bash
pytest test/ -v -m cpu
```

全部测试均为离线用例（用 fake serving 替代大模型），不需要 API key，可直接进 CI：

| 文件 | 覆盖内容 |
| --- | --- |
| `test/test_high_quality_speech_filter.py` | 9 个维度的区间判定、过滤原因记录、通话完整性枚举语义、时长回退、异常元数据不中断 |
| `test/test_llm_operators.py` | 清洗算子的单次批量调用与字段改名、标点轮次丢弃、大模型故障回退；增强算子的轮次序号定位、围栏剥离、坏 JSON 回退、序号越界收敛、时间戳格式 |
| `test/test_pipeline.py` | 真实 `FileStorage` + `PipelineABC.compile()` 端到端：字段完整性校验、分步缓存文件、过滤后行数下降；并验证 `input_key` 拼错时 `compile()` 抛 `KeyError` |
| `test/test_registed_op.py` | 三个算子与三个 Prompt 均已进入主仓库注册表，且 `get_desc` 中英文均可用 |

## License

Apache-2.0，与 DataFlow 主仓库一致。
