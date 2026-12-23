"""visual_coding: a two-agent (coder + verifier) visual coding harness.

Flow:

    receive input
      -> N x [ coder(thinking + coding)            # writes/revises code
              -> environment executes the code     # compile check + subprocess
              -> verifier compares render with the reference image
              -> verifier feedback becomes a user message in the coder's list ]

- coder: writes code from the task/reference image in round 1, and revises it
  according to the verifier's feedback from round 2 onward.
- verifier: compares the rendered output against the reference image (and the
  execution observation), then returns concrete revision advice. From round 2
  its reply plays the **user** role in the coder's message list.
- The loop stops when the verifier answers APPROVED on a successful execution,
  when the coder replies without a code block, or when max rounds are reached.

Artifacts per run (``workspace/visual_coding/<run_id>/``):

- ``record.json``: coder conversation (system/user/assistant), same shape as
  the Vis2Codes record.json
- ``verifier_log.json``: every verifier input/output pair
- ``visual_coding_round_N.py``: code produced in each round
- rendered images / output files created by the code

Run it through the unified CLI:
    python -m multiagent chat visual_coding
    python -m multiagent run visual_coding "..." --rounds 5
    python -m multiagent run visual_coding "复现这张图" --image ref.png
"""
import copy
import json
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_agent.agents import Assistant  # noqa: E402
from qwen_agent.llm.schema import ASSISTANT, SYSTEM, USER, Message  # noqa: E402
from qwen_agent.log import logger  # noqa: E402
from qwen_agent.utils.llm_config import get_llm_config  # noqa: E402

from multiagent.registry import register_agent  # noqa: E402
from .prompts import CODER_SYSTEM_PROMPT, VERIFIER_SYSTEM_PROMPT  # noqa: E402

DEFAULT_MAX_ROUNDS = 5
DEFAULT_EXEC_TIMEOUT = 120
DEFAULT_WORK_DIR = ROOT / 'workspace' / 'visual_coding'
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp'}
MAX_OBS_CHARS = 3000
CODE_PATTERN = re.compile(r'```(?:python|py)?\s*\n(.*?)```', re.DOTALL)

def _item_field(item: Any, key: str) -> Any:
    """Read a field from a content item, which may be a dict or a `ContentItem` model."""
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def _content_text(content: Union[str, List[Any], None]) -> str:
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        text = _item_field(item, 'text')
        if text:
            parts.append(str(text))
    return '\n'.join(parts)


def _extract_python_code(text: str) -> str:
    blocks = [block.strip() for block in CODE_PATTERN.findall(text)]
    blocks = [block for block in blocks if block]
    return blocks[-1] if blocks else ''


def _extract_images(messages: List[Message]) -> List[str]:
    images = []
    for msg in messages:
        content = msg.get('content')
        if isinstance(content, list):
            for item in content:
                image = _item_field(item, 'image')
                if image:
                    images.append(str(image))
    return images


def _is_approved(text: str) -> bool:
    for line in text.strip().splitlines():
        line = line.strip().strip('`*#_ ').upper()
        if line:
            return line.startswith('APPROVED')
    return False


class CodeEnvironment:
    """Execute generated code and produce environment observations."""

    def __init__(self, work_dir: Union[str, Path], exec_timeout: int = DEFAULT_EXEC_TIMEOUT):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.exec_timeout = exec_timeout

    def execute(self, code: str, round_idx: int) -> Dict[str, Any]:
        code_file = self.work_dir / f'visual_coding_round_{round_idx}.py'
        files_before = {path.name for path in self.work_dir.iterdir() if path.is_file()}
        code_file.write_text(code, encoding='utf-8')

        result: Dict[str, Any] = {
            'round': round_idx,
            'code_file': code_file.name,
            'phase': 'run',
            'success': False,
            'exit_code': None,
            'stdout': '',
            'error': '',
            'duration_seconds': 0.0,
            'new_files': [],
            'started_at': time.time(),
        }

        try:
            compile(code, str(code_file), 'exec')
        except (SyntaxError, ValueError) as ex:
            result['phase'] = 'compile'
            result['error'] = f'{type(ex).__name__}: {ex}'
            return result

        started = time.time()
        result['started_at'] = started
        try:
            completed = subprocess.run([sys.executable, str(code_file)],
                                       cwd=str(self.work_dir),
                                       capture_output=True,
                                       text=True,
                                       timeout=self.exec_timeout)
        except subprocess.TimeoutExpired as ex:
            result['phase'] = 'timeout'
            result['duration_seconds'] = round(time.time() - started, 2)
            result['error'] = f'执行超过 {self.exec_timeout}s 被终止'
            if isinstance(ex.stdout, str) and ex.stdout:
                result['stdout'] = ex.stdout[-MAX_OBS_CHARS:]
            return result
        result['duration_seconds'] = round(time.time() - started, 2)
        result['exit_code'] = completed.returncode
        result['stdout'] = (completed.stdout or '')[-MAX_OBS_CHARS:]
        if completed.returncode != 0:
            result['phase'] = 'run'
            result['error'] = (completed.stderr or 'unknown error')[-MAX_OBS_CHARS:]
            return result
        result['success'] = True
        result['new_files'] = sorted({path.name for path in self.work_dir.iterdir() if path.is_file()} - files_before)
        return result

    def collect_images(self, since_ts: float) -> List[str]:
        images = []
        for path in sorted(self.work_dir.iterdir(), key=lambda p: p.stat().st_mtime):
            if path.suffix.lower() in IMAGE_EXTS and path.stat().st_mtime >= since_ts:
                images.append(str(path))
        return images


def describe_observation(result: Dict[str, Any]) -> str:
    if result['phase'] == 'compile':
        return f"编译失败：\n{result['error']}"
    if result['phase'] == 'timeout':
        return f"执行超时：{result['error']}"
    if not result['success']:
        return f"执行失败（exit code {result['exit_code']}）：\n{result['error']}"
    files = ', '.join(result['new_files']) if result['new_files'] else '（无新生成文件）'
    return (f"执行成功（耗时 {result['duration_seconds']}s）\n"
            f"stdout：\n{result['stdout'] or '（无输出）'}\n"
            f"生成/更新的文件：{files}")


def build_env_feedback(result: Dict[str, Any]) -> Message:
    """Fallback environment observation used when the verifier call fails."""
    if result['success']:
        return Message(role=USER,
                       content=f"环境观察：\n{describe_observation(result)}\n\n"
                       '请检查执行结果是否满足任务要求；如需优化，请先列出改进点，再给出完整新代码；'
                       '如果任务已完成，请直接输出最终答案，不要再输出代码。')
    return Message(role=USER,
                   content=f"环境观察：\n{describe_observation(result)}\n\n"
                   '请分析错误原因并提供修正后的完整代码。')


def build_verifier_input(task: str, code: str, result: Dict[str, Any], reference_images: List[str],
                         render_images: List[str], round_idx: int, max_rounds: int) -> List[Message]:
    content: List[Dict[str, Any]] = []
    if reference_images:
        content.append({'text': '参考图片：'})
        content.extend({'image': path} for path in reference_images)
    else:
        content.append({'text': '参考图片：（无，本任务为文本任务）'})
    if render_images:
        content.append({'text': '代码渲染结果：'})
        content.extend({'image': path} for path in render_images)
    else:
        content.append({'text': '代码渲染结果：（本轮未生成图片文件）'})
    content.append({
        'text': f"""任务：{task}
当前轮次：{round_idx}/{max_rounds}

环境观察：
{describe_observation(result)}

coder 本轮代码：
```python
{code}
```

请审查：对比参考图片与渲染结果（若无参考图则按任务要求审查输出），指出具体差异并给出修改建议；若已满足要求，第一行输出 APPROVED。"""
    })
    return [Message(role=USER, content=content)]


def _stream_print(messages: List[Message], printed_text: str) -> str:
    """Print the growing coder-conversation messages incrementally."""
    parts = []
    for msg in messages:
        role = msg['role']
        if role == ASSISTANT:
            if msg.get('reasoning_content'):
                parts.append(f"[THINK]\n{msg['reasoning_content']}")
            if msg.get('content'):
                parts.append(f"[CODER]\n{_content_text(msg['content'])}")
        elif role == USER:
            parts.append(f"[VERIFIER -> USER]\n{_content_text(msg['content'])}")
        else:
            raise TypeError(f'Unsupported role: {role}')
    full_text = '\n\n'.join(parts)
    new_text = full_text[len(printed_text):]
    if new_text:
        print(new_text, end='', flush=True)
    return full_text


class VisualCodingHarness:
    """Coder writes/revises code; verifier reviews the render and plays user from round 2."""

    def __init__(self,
                 coder_llm: Dict[str, Any],
                 verifier_llm: Optional[Dict[str, Any]] = None,
                 max_rounds: int = DEFAULT_MAX_ROUNDS,
                 work_dir: Union[str, Path] = DEFAULT_WORK_DIR,
                 exec_timeout: int = DEFAULT_EXEC_TIMEOUT):
        self.coder = Assistant(llm=coder_llm, system_message=CODER_SYSTEM_PROMPT)
        self.verifier = Assistant(llm=verifier_llm or copy.deepcopy(coder_llm),
                                  system_message=VERIFIER_SYSTEM_PROMPT)
        self.max_rounds = max(1, int(max_rounds))
        self.work_dir_root = Path(work_dir)
        self.exec_timeout = exec_timeout

    def run(self, messages: List[Message], **kwargs) -> Iterator[List[Message]]:
        run_dir = self.work_dir_root / f'{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}'
        environment = CodeEnvironment(run_dir, exec_timeout=self.exec_timeout)
        logger.info(f'[VisualCoding] work dir: {run_dir}')

        coder_messages: List[Message] = [
            Message(**msg) if isinstance(msg, dict) else copy.deepcopy(msg) for msg in messages
        ]
        last_user = [msg for msg in coder_messages if msg['role'] == USER]
        task = _content_text(last_user[-1]['content']) if last_user else ''
        reference_images = _extract_images(last_user[-1:])

        new_messages: List[Message] = []
        verifier_log: List[Dict[str, Any]] = []
        try:
            for round_idx in range(1, self.max_rounds + 1):
                logger.info(f'[VisualCoding] round {round_idx}/{self.max_rounds}: coder thinking + coding')
                coder_out: List[Message] = []
                for coder_out in self.coder.run(messages=coder_messages):
                    yield new_messages + coder_out
                if not coder_out:
                    break
                coder_messages.extend(coder_out)
                new_messages.extend(coder_out)

                code = _extract_python_code(_content_text(coder_out[-1]['content']))
                if not code:
                    logger.info('[VisualCoding] coder returned no code block; task finished')
                    break

                result = environment.execute(code, round_idx)
                logger.info(f"[VisualCoding] env observation: phase={result['phase']} "
                            f"success={result['success']} duration={result['duration_seconds']}s")
                render_images = environment.collect_images(result['started_at']) if result['success'] else []

                logger.info(f'[VisualCoding] round {round_idx}/{self.max_rounds}: verifier review')
                verifier_input = build_verifier_input(task, code, result, reference_images, render_images, round_idx,
                                                      self.max_rounds)
                verifier_text = ''
                try:
                    verifier_out: List[Message] = []
                    for verifier_out in self.verifier.run(messages=verifier_input):
                        pass
                    if verifier_out:
                        verifier_text = _content_text(verifier_out[-1]['content']).strip()
                except Exception as ex:  # keep the loop alive if the verifier call fails
                    logger.warning(f'[VisualCoding] verifier failed: {ex}; falling back to env feedback')
                    verifier_text = _content_text(build_env_feedback(result)['content'])

                approved = result['success'] and _is_approved(verifier_text)
                verifier_log.append({
                    'round': round_idx,
                    'input': [msg.model_dump() for msg in verifier_input],
                    'output': verifier_text,
                    'approved': approved,
                    'observation': result,
                })

                feedback = verifier_text
                if not result['success']:
                    feedback += f"\n\n[环境观察] 本轮执行失败（{result['phase']}）：\n{result['error']}"
                feedback_msg = Message(role=USER, content=feedback)
                coder_messages.append(feedback_msg)
                new_messages.append(feedback_msg)
                yield new_messages
                if approved:
                    logger.info(f'[VisualCoding] verifier approved at round {round_idx}')
                    break
        finally:
            self._save_record(run_dir, coder_messages, verifier_log)
            logger.info(f'[VisualCoding] record saved to {run_dir / "record.json"}')

    def _save_record(self, run_dir: Path, coder_messages: List[Message], verifier_log: List[Dict[str, Any]]) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        record: List[Dict[str, Any]] = [{'role': SYSTEM, 'content': CODER_SYSTEM_PROMPT}]
        record.extend(msg.model_dump() for msg in coder_messages)
        (run_dir / 'record.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        (run_dir / 'verifier_log.json').write_text(json.dumps(verifier_log, ensure_ascii=False, indent=2),
                                                   encoding='utf-8')


@register_agent(
    'visual_coding',
    description='Visual coding agent: coder writes code, environment executes it, verifier reviews the render.',
    tools=('python_executor',),
    supports_images=True,
)
def build_visual_coding_agent(config_path: Optional[str] = None,
                              llm: Optional[dict] = None,
                              verifier_llm: Optional[dict] = None,
                              max_rounds: int = DEFAULT_MAX_ROUNDS,
                              work_dir: Optional[Union[str, Path]] = None,
                              exec_timeout: int = DEFAULT_EXEC_TIMEOUT,
                              **kwargs) -> 'VisualCodingHarness':
    """Construct the visual_coding harness from ``config.json`` (or explicit LLM configs)."""
    if llm is None:
        llm = get_llm_config(path=config_path)
    if verifier_llm is None and config_path is not None:
        verifier_llm = get_llm_config(path=config_path)
    return VisualCodingHarness(coder_llm=llm,
                               verifier_llm=verifier_llm,
                               max_rounds=max_rounds,
                               work_dir=work_dir or DEFAULT_WORK_DIR,
                               exec_timeout=exec_timeout)


VisualCodingAgent = VisualCodingHarness


def init_agent_service(max_rounds: int = DEFAULT_MAX_ROUNDS,
                       work_dir: Union[str, Path] = DEFAULT_WORK_DIR,
                       exec_timeout: int = DEFAULT_EXEC_TIMEOUT,
                       coder_llm: Optional[dict] = None,
                       verifier_llm: Optional[dict] = None,
                       config_path: Optional[str] = None) -> VisualCodingHarness:
    return build_visual_coding_agent(config_path=config_path,
                                     llm=coder_llm,
                                     verifier_llm=verifier_llm,
                                     max_rounds=max_rounds,
                                     work_dir=work_dir,
                                     exec_timeout=exec_timeout)


def _build_user_content(query: str, image_paths: Optional[List[str]]) -> Union[str, List[Dict[str, Any]]]:
    if not image_paths:
        return query
    content: List[Dict[str, Any]] = [{'image': path} for path in image_paths]
    content.append({'text': query})
    return content


__all__ = [
    'CodeEnvironment',
    'VisualCodingAgent',
    'VisualCodingHarness',
    '_build_user_content',
    '_stream_print',
    'build_visual_coding_agent',
    'init_agent_service',
]
