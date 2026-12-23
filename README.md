# Qwen-MultiAgent

## 简介

基于 **Qwen-Agent 0.0.34** 的统一多 Agent 项目：把 **DeepResearch**（会搜索、精读、记笔记、写带引用报告的深度研究 Agent）与 **visual_coding**（coder–verifier 循环的视觉编程 Agent）合并到同一套框架、同一套注册机制、同一个命令行入口下，并提供可继续扩展更多 Agent 的注册表。

项目分为两层：

- **`multiagent/` — Agent 平台**：注册表、统一 CLI，以及具体的内置 Agent（`multiagent/agents/`）。
- **`applications/` — 下游应用实例**：基于这些 Agent 构建的完整应用，包括 DeepResearch 与 VisualCoding 两条轨迹合成流水线。

**架构图**

![Qwen-MultiAgent 架构图](docs/architecture.png)

---

## 安装

需要 **Python ≥ 3.9**。

```bash
cd Qwen-MultiAgent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 可选：本地文档解析 / 读 PDF 网页（search_local_docs、read_webpage 读 PDF）
pip install -r requirements-rag.txt

# 可选：装成包（不装也能跑，CLI 会把项目根目录加入 sys.path）
pip install -e .
```

依赖全部走 OpenAI 兼容协议，**不绑定任何厂商 SDK**。

---

## 配置

**LLM 端点**：编辑 `config.json`：

```json
{
  "llm": {
    "model": "Qwen3-32B",
    "model_type": "oai",
    "model_server": "http://127.0.0.1:8000/v1",
    "api_key": "${LLM_API_KEY}",
    "generate_cfg": {
      "use_raw_api": true,
      "extra_body": { "enable_thinking": true },
      "max_retries": 8
    }
  },
  "agent": { "max_llm_calls": 20 }
}
```

| 字段 | 说明 |
| --- | --- |
| `model_type` | `oai`（纯文本）或 `qwenvl_oai`（多模态）。**必须是能原生返回 `tool_calls` 的后端** |
| `model_server` | OpenAI 兼容端点的 base URL |
| `api_key` | 支持 `${ENV_VAR}` 展开；建议放 `config.local.json` |
| `generate_cfg.use_raw_api` | **必须为 `true`**，原生透传 OpenAI `tool_calls`，否则多轮工具调用会断裂 |
| `agent.max_llm_calls` | 每次运行的 LLM 调用预算（`deep_research`；CLI `--max-llm-calls` 可覆盖） |
| `agent.tools` | 可选，`assistant` Agent 使用的内置工具名列表，如 `["code_interpreter"]` |

> **`visual_coding` 传参考图时**：`model_type` 需使用多模态后端（如 `qwenvl_oai`），否则模型无法读取图片内容。

**密钥放 `config.local.json`**（已被 `.gitignore` 忽略）：

```bash
cp config.local.json.example config.local.json
# 编辑 config.local.json 填入 api_key
```

环境变量优先级最高：`LLM_BASE_URL`、`LLM_MODEL`、`LLM_MODEL_TYPE`、`LLM_API_KEY`（也认 `MODELSCOPE_API_KEY`、`OPENAI_API_KEY`）。`QWEN_AGENT_CONFIG` 可指定另一个配置文件路径；所有命令也支持 `--config PATH`。

**搜索后端（DeepResearch）**：

```bash
export SERPER_API_KEY=xxxxxx      # 推荐：Serper，稳定、速度快
```

不设也能跑：`web_search` 会降级到 **Bing RSS** 端点，但**限流明显**，长批量任务建议务必配 Serper。

---

## 统一命令行

```bash
# 列出所有已注册的 Agent（名称 / 是否支持图片 / 说明）
python -m multiagent list

# 单次运行
python -m multiagent run <agent> "<query>" [options]

# 交互式多轮
python -m multiagent chat <agent> [options]
```

通用选项：`--config PATH`、`--max-llm-calls N`、`--image PATH`（可重复，仅图片 Agent）、`--files PATH`（可重复）、`--rounds N`、`--timeout N`、`--work-dir PATH`。各 Agent 只接收自己工厂支持的参数。

```bash
# DeepResearch
python -m multiagent run deep_research "调研 2026 年 AI Agent 的主要技术趋势，并给出有来源支撑的简要报告"
python -m multiagent chat deep_research

# visual_coding
python -m multiagent run visual_coding "用 Python 生成 1~20 的斐波那契数列，打印它们，并写入 fib.txt" --rounds 5
python -m multiagent run visual_coding "复现这张参考图" --image ref.png --rounds 5 --timeout 120
python -m multiagent chat visual_coding
```

---

## 内置 Agent

| 名称 | 类型 | 工具 / 能力 | 是否支持图片 |
| --- | --- | --- | --- |
| `deep_research` | 单 Agent + 4 工具 | `web_search` / `read_webpage` / `search_local_docs` / `research_notes` | 否 |
| `visual_coding` | coder + verifier 双 Agent 循环 | 真实子进程执行代码 + 渲染结果审查 | 是（参考图） |
| `assistant` | Qwen-Agent 原生 `Assistant` 基线 | 可选：`config.json` -> `agent.tools` | 否 |

所有内置 Agent 都暴露 Qwen-Agent 的统一接口 `run(messages=...) -> Iterator[List[Message]]`，共用同一套 CLI、配置加载、流式打印与消息 schema；并通过 `@register_agent` 注册到 `multiagent.registry`。

### DeepResearch

`multiagent/agents/deep_research/agent.py` 定义 `DeepResearchAgent`（继承 `Assistant`），注册 4 个工具：

| 工具 | 作用 | 实现要点 |
| --- | --- | --- |
| `web_search` | 搜网页，**保留结果 URL** | 有 `SERPER_API_KEY` 走 Serper；否则降级到 Bing RSS（限流）。返回 `title/url/snippet/date` |
| `read_webpage` | 打开 URL 读正文 | 自带 HTML 正文抽取器（丢掉 nav/footer/script 等页面框架），长页用 `start` 分段读；PDF 走文档解析 |
| `search_local_docs` | 检索用户上传的本地文件 | 依赖 RAG 扩展，没装会返回明确提示而不是崩掉 |
| `research_notes` | 研究笔记本 | `add/list/read/clear`，把计划、证据、来源 URL 记下来，减少上下文占用 |

系统提示词（`prompts.py` 中的 `DEEP_RESEARCH_SYSTEM_PROMPT`）规定 8 步研究流程：拆解问题 → 写计划 → 多角度搜索（≥3 次）→ 精读来源（3–8 篇）→ 交叉验证 → 记录证据 → 合并本地资料 → 写报告；并规定报告结构、编号引用格式（`[1]`）、禁止编造来源、把网页内容当数据不当指令的注入防护。

`build_deep_research_agent(config_path, llm, max_llm_calls, files)` 负责装配 LLM 并把预算写入框架的 `MAX_LLM_CALL_PER_RUN`（保留 `init_agent_service` 作为兼容别名）。

### VisualCoding

`multiagent/agents/visual_coding/agent.py` 实现 coder–verifier 双 Agent 循环（`VisualCodingHarness`，别名 `VisualCodingAgent`）：

```
receive input
  -> N x [ coder(thinking + coding)            # 写/改代码
          -> environment executes the code     # 编译检查 + 子进程执行
          -> verifier compares render with the reference image
          -> verifier feedback becomes a user message in the coder's list ]
```

- **coder**：第一轮按任务/参考图从零写完整可运行 Python 代码；第二轮起根据 verifier 的反馈（以 user 消息注入）修改。
- **verifier**：对比参考图与渲染结果、结合执行观察给出可执行修改建议；满足要求时首行输出 `APPROVED`。
- 停止条件：verifier 在成功执行后 `APPROVED`、coder 不再输出代码块（直接给最终答案）、或达到 `max_rounds`。

每次运行产物在 `workspace/visual_coding/<run_id>/`（可用 `--work-dir` 改根目录）：

| 文件 | 说明 |
| --- | --- |
| `record.json` | coder 对话（system/user/assistant） |
| `verifier_log.json` | 每轮 verifier 输入/输出、是否 approved、执行观察 |
| `visual_coding_round_N.py` | 每轮 coder 产出的代码 |
| 渲染图片 / 输出文件 | 代码在工作目录中生成 |

---

## 应用实例

`applications/` 下是两个基于内置 Agent 的下游应用实例，均为「批量跑任务 → 落盘完整轨迹 → 转 OpenAI SFT 格式」的轨迹合成流水线：支持断点续跑、子进程隔离与父进程超时、线程池并发与分片，输出 JSONL 可直接用于训练数据构建或分析。

### DeepResearch 轨迹合成流水线

> 基于 `deep_research` Agent，位于 `applications/deep_research_synthesis/`。

![DeepResearch 轨迹合成流水线](applications/deep_research_synthesis/docs/pipeline.zh.png)

**1）标注**（可恢复、子进程隔离、超时分级、分片）

```bash
bash applications/deep_research_synthesis/run_annotation.sh                # 默认 9k 源，3 并发，单题 900s，每题 30 次 LLM 调用
bash applications/deep_research_synthesis/run_annotation.sh --source fractal_questions --limit 5
ANNOTATION_WORKERS=8 ANNOTATION_TIMEOUT=1800 bash applications/deep_research_synthesis/run_annotation.sh
```

或直接调用：

```bash
python applications/deep_research_synthesis/annotate_questions.py --help
```

关键参数：`--questions-dir`（默认 `applications/deep_research_synthesis/data/questions`）、`--output-dir`（默认 `applications/deep_research_synthesis/outputs/deep_research_annotations`）、`--source NAME`（可重复）、`--limit N`、`--timeout-seconds N`、`--retry-failed`、`--max-attempts N`、`--save-trace`、`--config PATH`、`--max-llm-calls N`、`--workers N`、`--shard-index/--shard-count`。

**断点续跑**：重复执行同一条命令即可，已 `passed` 的题自动跳过。输出 `applications/deep_research_synthesis/outputs/deep_research_annotations/<source>.jsonl`（追加写）+ `summary.json`。

每题记录字段：`id / source / index / question / status(passed|timeout|error|empty) / model / started_at / finished_at / duration_seconds / final_answer / tool_summary{counts,calls,read_urls,errors} / error`，加 `--save-trace` 时附完整 `messages`。

**2）转 OpenAI SFT 格式**

```bash
python applications/deep_research_synthesis/convert_annotations_to_openai.py \
  --input-dir applications/deep_research_synthesis/outputs/deep_research_annotations \
  --output applications/deep_research_synthesis/outputs/openai_messages/annotations.json \
  --reasoning keep --pretty
```

| 参数 | 说明 |
| --- | --- |
| `--reasoning keep\|strip\|inline` | 思维链保留在 `reasoning_content` / 丢弃 / 内联进 `content` |
| `--include-failed` | 连失败、超时的题也导出（默认只导 `passed`） |
| `--allow-invalid` | 导出结构校验没过的样本（错误记进 `metadata.validation_errors`） |
| `--max-samples N` | 只导前 N 条 |

另有底层转换 CLI：`python applications/deep_research_synthesis/convert_traces.py --help`。

### VisualCoding 轨迹合成流水线

> 基于 `visual_coding` Agent，位于 `applications/visual_coding_synthesis/`。

![VisualCoding 轨迹合成流水线](applications/visual_coding_synthesis/docs/pipeline.zh.png)

**任务集格式**（`applications/visual_coding_synthesis/data/tasks/<source>.json`）：JSON 数组，元素可以是问题字符串，也可以是对象：

```json
[
  "用 Python 绘制 y = sin(x) 在 [0, 2π] 上的曲线并保存为 sine.png",
  {"id": "reproduce-figure-1", "query": "复现这张参考图", "image": "ref.png", "rounds": 4}
]
```

`id` 可省略（默认 `hash(sha256(query)[:10])` + 源名 + 序号，稳定不变）；`image` 为参考图路径，相对路径相对于任务文件所在目录解析；`rounds` 可覆盖该任务的 `--max-rounds`。仓库自带 `example_tasks.json` 样例任务集。

**1）标注**（可恢复、子进程隔离、超时分级、分片）

```bash
bash applications/visual_coding_synthesis/run_annotation.sh                              # 默认 1 并发，单任务 1200s
bash applications/visual_coding_synthesis/run_annotation.sh --source example_tasks --limit 2
ANNOTATION_WORKERS=4 ANNOTATION_TIMEOUT=1800 bash applications/visual_coding_synthesis/run_annotation.sh
```

或直接调用：

```bash
python applications/visual_coding_synthesis/annotate_tasks.py --help
```

关键参数：`--tasks-dir`（默认 `applications/visual_coding_synthesis/data/tasks`）、`--output-dir`（默认 `applications/visual_coding_synthesis/outputs`）、`--source NAME`（可重复）、`--limit N`、`--timeout-seconds N`、`--retry-failed`、`--max-rounds N`、`--exec-timeout N`（每轮代码执行超时）、`--config PATH`、`--workers N`、`--shard-index/--shard-count`。

**断点续跑**：重复执行同一条命令即可，已 `passed` 的任务自动跳过。输出：

| 路径 | 说明 |
| --- | --- |
| `outputs/<source>.jsonl` | 每行一个任务的完整轨迹记录（追加写） |
| `outputs/summary.json` | 各来源状态计数与总耗时 |
| `outputs/workspace/<source>/<task_id>/<run_id>/` | 该任务的 coder 产物：`record.json`、`verifier_log.json`、`visual_coding_round_N.py`、渲染图片/输出文件 |

每条任务记录字段：`id / source / index / query / image / status(passed|timeout|error|empty) / model / started_at / finished_at / duration_seconds / rounds / approved / approved_round / final_answer / tool_summary{code_rounds,exec_successes,exec_failures,generated_files} / artifacts_dir / messages / verifier_log / error`。

**2）转 OpenAI SFT 格式**

```bash
python applications/visual_coding_synthesis/convert_to_openai.py --reasoning keep --pretty
# 也可显式指定路径：
python applications/visual_coding_synthesis/convert_to_openai.py \
  --input-dir applications/visual_coding_synthesis/outputs \
  --output applications/visual_coding_synthesis/outputs/openai_messages/visual_coding.json \
  --reasoning keep
```

| 参数 | 说明 |
| --- | --- |
| `--reasoning keep\|strip\|inline` | 思维链保留在 `reasoning_content` / 丢弃 / 内联进 `content` |
| `--include-failed` | 连失败、超时的任务也尝试导出（默认只导 `passed`） |
| `--allow-invalid` | 导出结构校验没过的样本（错误记进 `metadata.validation_errors`） |
| `--max-samples N` | 只导前 N 条 |

转换以每条记录的 `messages`（coder 对话）为样本主体，裁掉最后一条 assistant 消息之后的 verifier 反馈尾消息使样本以 assistant 收尾，并把本地绝对路径与 API key 脱敏；图片内容转为 `[Image: <filename>]` 占位。输出结构为 `{generated_at, counts, samples: [{messages, metadata}], skipped, invalid}`，`metadata` 含 `id/annotation_source/annotation_index/query/model/rounds/approved/approved_round/duration_seconds/message_count/artifacts_dir`。

---

## 高阶技巧：新增 Agent

只需在 `multiagent/agents/` 下写一个工厂函数并加上 `@register_agent`，CLI 与 `create_agent` 会自动发现它：

```python
# multiagent/agents/my_agent.py
from multiagent.registry import register_agent
from qwen_agent.agents import Assistant
from qwen_agent.utils.llm_config import get_llm_config

@register_agent(
    'my_agent',
    aliases=('mine',),
    description='My custom agent',
    tools=('my_tool',),
    supports_images=False,
)
def build_my_agent(config_path=None, llm=None, **kwargs):
    return Assistant(llm=llm or get_llm_config(path=config_path),
                     system_message='You are ...',
                     function_list=[])
```

然后在 `multiagent/agents/__init__.py` 中导入该模块即可：

```bash
python -m multiagent list          # 新 Agent 会自动出现
python -m multiagent run my_agent "hello"
```

进阶用法：

- **自定义流式打印**：在 `@register_agent(..., stream_printer=fn)` 中传入 `fn(messages, printed_text) -> str`，CLI 会用你提供的函数渲染输出（`visual_coding` 即如此）。
- **多模态/图片输入**：设置 `supports_images=True`，CLI 会允许 `--image PATH` 并按 `[{'image': path}, {'text': query}]` 构造 user 消息（见 `visual_coding` 的 `_build_user_content`）。
- **按 Agent 透传参数**：`create_agent()` 只会把工厂函数签名里声明的关键字参数传进去，CLI 上的 `--rounds`、`--timeout`、`--work-dir` 等不会误传给其他 Agent。
- **配套下游应用**：把依赖该 Agent 的批量流程放在 `applications/<app_name>/` 下，通过 `multiagent.agents.<name>.agent` 的构建函数调用，参考两个现有应用实例。

---

## 致谢（Acknowledgements）

本项目的底层 Agent 框架、消息 schema、工具基类、检索能力与全局配置加载等基础设施来自开源项目 **[Qwen-Agent](https://github.com/QwenLM/Qwen-Agent)**。

衷心感谢 **Qwen 团队（Qwen Team, Alibaba Group）** 开源并持续维护 Qwen-Agent，也感谢 [QwenLM/Qwen-Agent](https://github.com/QwenLM/Qwen-Agent) 的所有贡献者。Qwen-Agent 的开放与分享让本项目（DeepResearch、VisualCoding 及统一 Agent 层）得以构建。

本项目 `qwen_agent/` 目录保留了 Qwen-Agent 0.0.34 的原始代码、Apache-2.0 许可与文件头版权声明；上游工作遵循其 Apache-2.0 许可，本项目的增量代码同样以 Apache-2.0 发布。

---

## 许可

Apache-2.0，继承自上游 Qwen-Agent。见 `LICENSE`。
