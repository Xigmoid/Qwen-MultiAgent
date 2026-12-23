#!/usr/bin/env python
"""Run the visual_coding agent over task files and persist full trajectories.

Each task is one visual coding problem. The coder-verifier loop runs to
completion; the runner stores the coder conversation, the verifier log and the
artifact directory in one JSONL record per task.

The runner is resumable: tasks whose record has ``status == "passed"`` are
skipped on the next invocation. Every task runs in a child process so a stuck
LLM call or code execution can be killed by the parent timeout.

Task file format (``<tasks-dir>/<source>.json``): a JSON array whose items are
either a query string or an object::

    [
      "用 Python 绘制 y = sin(x) 并保存为 sine.png",
      {"id": "custom-task", "query": "复现这张参考图", "image": "ref.png", "rounds": 3}
    ]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiagent.agents.visual_coding.agent import _build_user_content, build_visual_coding_agent  # noqa: E402
from qwen_agent.utils.llm_config import load_config  # noqa: E402

DEFAULT_TASKS_DIR = APP_DIR / 'data' / 'tasks'
DEFAULT_OUTPUT_DIR = APP_DIR / 'outputs'
DEFAULT_MAX_ROUNDS = 5
DEFAULT_EXEC_TIMEOUT = 120
SUCCESS_STATUSES = {'passed'}
RESERVED_ARTIFACTS = {'record.json', 'verifier_log.json'}


class TaskTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TaskTimeout('task timed out')


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _content_text(content: Any) -> str:
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        if isinstance(item, dict):
            text = item.get('text')
            image = item.get('image')
        else:
            text = getattr(item, 'text', None)
            image = getattr(item, 'image', None)
        if text:
            parts.append(str(text))
        elif image:
            parts.append(f'[Image: {Path(str(image)).name}]')
    return '\n'.join(parts)


def _task_id(source: str, index: int, query: str) -> str:
    digest = hashlib.sha256(query.encode('utf-8')).hexdigest()[:10]
    return f'{source}-{index:06d}-{digest}'


def _load_tasks(tasks_dir: Path, source: str) -> List[Dict[str, Any]]:
    path = tasks_dir / f'{source}.json'
    if not path.exists():
        raise FileNotFoundError(path)
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f'Expected a non-empty JSON array of tasks: {path}')
    tasks: List[Dict[str, Any]] = []
    for i, item in enumerate(raw, 1):
        if isinstance(item, str):
            item = {'query': item}
        if not isinstance(item, dict) or not str(item.get('query', '')).strip():
            raise ValueError(f'Task #{i} in {path} must be a string or an object with a non-empty "query".')
        query = str(item['query']).strip()
        task: Dict[str, Any] = {
            'id': str(item.get('id') or _task_id(source, i, query)),
            'source': source,
            'index': i,
            'query': query,
        }
        image = item.get('image')
        if image:
            image_path = Path(str(image))
            if not image_path.is_absolute():
                image_path = (path.parent / image_path).resolve()
            task['image'] = str(image_path)
        if item.get('rounds'):
            task['rounds'] = int(item['rounds'])
        tasks.append(task)
    return tasks


def _completed_ids(path: Path) -> set:
    completed = set()
    if not path.exists():
        return completed
    with path.open(encoding='utf-8') as fin:
        for line in fin:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get('status') in SUCCESS_STATUSES:
                completed.add(record.get('id'))
    return completed


def _model_name(config_path: Optional[str]) -> str:
    try:
        cfg = load_config(config_path)
    except Exception:
        return ''
    llm = cfg.get('llm')
    if isinstance(llm, dict):
        return str(llm.get('model') or '')
    return ''


def _extract_final_answer(record: List[Any]) -> str:
    """Return the content of the last assistant message in the coder conversation."""
    for msg in reversed(record):
        role = msg.get('role') if isinstance(msg, dict) else getattr(msg, 'role', None)
        if role != 'assistant':
            continue
        content = msg.get('content') if isinstance(msg, dict) else getattr(msg, 'content', None)
        text = _content_text(content).strip()
        if text:
            return text
    return ''


def _run_task(task: Dict[str, Any], config_path: Optional[str], timeout_seconds: int,
              max_rounds: int, exec_timeout: int, output_dir: Path) -> Dict[str, Any]:
    started_at = _now()
    started = time.time()
    status = 'failed'
    error = ''
    error_trace = ''
    coder_record: List[Any] = []
    verifier_log: List[Any] = []
    run_dir: Optional[Path] = None
    work_root = output_dir / 'workspace' / task['source'] / task['id']

    if timeout_seconds > 0 and hasattr(signal, 'SIGALRM'):
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)
    try:
        harness = build_visual_coding_agent(
            config_path=config_path,
            max_rounds=task.get('rounds') or max_rounds,
            work_dir=work_root,
            exec_timeout=exec_timeout,
        )
        image_paths = [task['image']] if task.get('image') else None
        messages = [{'role': 'user', 'content': _build_user_content(task['query'], image_paths)}]
        for _ in harness.run(messages=messages):
            pass
        status = 'passed'
    except TaskTimeout as ex:
        status = 'timeout'
        error = str(ex)
    except Exception as ex:
        status = 'error'
        error = f'{type(ex).__name__}: {ex}'
        error_trace = traceback.format_exc()
    finally:
        if timeout_seconds > 0 and hasattr(signal, 'SIGALRM'):
            signal.alarm(0)

    if work_root.exists():
        run_dirs = sorted((p for p in work_root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        if run_dirs:
            run_dir = run_dirs[-1]
            record_path = run_dir / 'record.json'
            verifier_path = run_dir / 'verifier_log.json'
            if record_path.exists():
                try:
                    coder_record = json.loads(record_path.read_text(encoding='utf-8'))
                except json.JSONDecodeError:
                    coder_record = []
            if verifier_path.exists():
                try:
                    verifier_log = json.loads(verifier_path.read_text(encoding='utf-8'))
                except json.JSONDecodeError:
                    verifier_log = []

    final_answer = _extract_final_answer(coder_record)
    if status == 'passed' and not final_answer:
        status = 'empty'
    approved_rounds = [int(item.get('round') or 0) for item in verifier_log if item.get('approved')]
    exec_successes = sum(1 for item in verifier_log if (item.get('observation') or {}).get('success'))
    code_rounds = len(verifier_log)
    generated_files: List[str] = []
    if run_dir is not None and run_dir.exists():
        generated_files = sorted(
            p.name for p in run_dir.iterdir()
            if p.is_file() and p.name not in RESERVED_ARTIFACTS and not p.name.startswith('visual_coding_round_')
        )

    record: Dict[str, Any] = {
        'id': task['id'],
        'source': task['source'],
        'index': task['index'],
        'query': task['query'],
        'image': task.get('image', ''),
        'status': status,
        'model': _model_name(config_path),
        'started_at': started_at,
        'finished_at': _now(),
        'duration_seconds': round(time.time() - started, 2),
        'rounds': code_rounds,
        'approved': bool(approved_rounds),
        'approved_round': approved_rounds[0] if approved_rounds else None,
        'final_answer': final_answer,
        'tool_summary': {
            'code_rounds': code_rounds,
            'exec_successes': exec_successes,
            'exec_failures': code_rounds - exec_successes,
            'generated_files': generated_files,
        },
        'artifacts_dir': str(run_dir.relative_to(output_dir)) if run_dir is not None else '',
        'messages': coder_record,
        'verifier_log': verifier_log,
        'error': error,
    }
    if error_trace:
        record['error_trace'] = error_trace
    return record


def _timeout_record(task: Dict[str, Any], started_at: str, started: float, timeout_seconds: int,
                    message: str = 'task timed out', model: str = '') -> Dict[str, Any]:
    return {
        'id': task['id'],
        'source': task['source'],
        'index': task['index'],
        'query': task['query'],
        'image': task.get('image', ''),
        'status': 'timeout',
        'model': model,
        'started_at': started_at,
        'finished_at': _now(),
        'duration_seconds': round(time.time() - started, 2),
        'rounds': 0,
        'approved': False,
        'approved_round': None,
        'final_answer': '',
        'tool_summary': {'code_rounds': 0, 'exec_successes': 0, 'exec_failures': 0, 'generated_files': []},
        'artifacts_dir': '',
        'messages': [],
        'verifier_log': [],
        'error': message,
        'timeout_seconds': timeout_seconds,
    }


def _run_task_subprocess(task: Dict[str, Any], output_dir: Path, config_path: Optional[str],
                         timeout_seconds: int, max_rounds: int, exec_timeout: int) -> Dict[str, Any]:
    """Run one task in a child process so a blocked LLM call can be killed."""
    started_at = _now()
    started = time.time()
    model_name = _model_name(config_path)
    with tempfile.TemporaryDirectory(prefix='vc-task-', dir=output_dir) as tmp:
        tmp_dir = Path(tmp)
        input_path = tmp_dir / 'input.json'
        output_path = tmp_dir / 'output.json'
        input_path.write_text(json.dumps(task, ensure_ascii=False), encoding='utf-8')
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()), '--worker',
            '--worker-input', str(input_path),
            '--worker-output', str(output_path),
            '--output-dir', str(output_dir),
            '--timeout-seconds', '0',
            '--max-rounds', str(max_rounds),
            '--exec-timeout', str(exec_timeout),
        ]
        if config_path:
            cmd.extend(['--config', config_path])
        try:
            completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
        except subprocess.TimeoutExpired as ex:
            stdout = (ex.stdout or '') if isinstance(ex.stdout, str) else ''
            stderr = (ex.stderr or '') if isinstance(ex.stderr, str) else ''
            detail = (stdout + '\n' + stderr).strip()
            return _timeout_record(task, started_at, started, timeout_seconds,
                                   f'task timed out after {timeout_seconds}s' +
                                   (f'\n{detail[-2000:]}' if detail else ''), model=model_name)
        if not output_path.exists():
            detail = (completed.stdout + '\n' + completed.stderr).strip()
            record = _timeout_record(task, started_at, started, timeout_seconds,
                                     f'worker exited without output (code {completed.returncode})', model=model_name)
            record['status'] = 'error'
            record['error'] = (f'worker exited without output (code {completed.returncode})' +
                               (f'\n{detail[-2000:]}' if detail else ''))
            return record
        try:
            record = json.loads(output_path.read_text(encoding='utf-8'))
        except Exception as ex:
            record = _timeout_record(task, started_at, started, timeout_seconds,
                                     f'could not read worker output: {ex}', model=model_name)
            record['status'] = 'error'
            return record
        record.setdefault('model', model_name)
        record['duration_seconds'] = round(time.time() - started, 2)
        return record


def _write_summary(output_dir: Path, records: List[Dict[str, Any]]) -> None:
    by_source = defaultdict(Counter)
    durations = defaultdict(float)
    for record in records:
        by_source[record['source']][record['status']] += 1
        durations[record['source']] += float(record.get('duration_seconds') or 0)
    summary = {
        'finished_at': _now(),
        'total': len(records),
        'sources': {source: dict(counts) for source, counts in by_source.items()},
        'duration_seconds': {source: round(value, 2) for source, value in durations.items()},
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                             encoding='utf-8')


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Annotate visual coding task sets with the visual_coding agent.')
    parser.add_argument('--tasks-dir', default=str(DEFAULT_TASKS_DIR))
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--source', action='append', default=[],
                        help='Source JSON basename without .json; repeatable. Default: all files.')
    parser.add_argument('--limit', type=int, default=0,
                        help='Only run the first N tasks per source (0 means all).')
    parser.add_argument('--timeout-seconds', type=int, default=1200,
                        help='Per-task timeout in seconds, enforced by the parent process (default: 1200).')
    parser.add_argument('--retry-failed', action='store_true',
                        help='Retry tasks that previously ended in failed/timeout/error.')
    parser.add_argument('--max-rounds', type=int, default=DEFAULT_MAX_ROUNDS,
                        help=f'Max coder-verifier rounds per task (default: {DEFAULT_MAX_ROUNDS}).')
    parser.add_argument('--exec-timeout', type=int, default=DEFAULT_EXEC_TIMEOUT,
                        help=f'Per-round code execution timeout in seconds (default: {DEFAULT_EXEC_TIMEOUT}).')
    parser.add_argument('--config', default='', help='Path to a global config JSON.')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of concurrent task worker processes.')
    parser.add_argument('--shard-index', type=int, default=0,
                        help='0-based index of this runner within a sharded fleet.')
    parser.add_argument('--shard-count', type=int, default=1,
                        help='Total number of runners sharing this output file; '
                             'each runner only processes its hash shard of pending tasks.')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker-input', default='', help=argparse.SUPPRESS)
    parser.add_argument('--worker-output', default='', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker:
        task = json.loads(Path(args.worker_input).read_text(encoding='utf-8'))
        record = _run_task(task, args.config or None, 0, args.max_rounds, args.exec_timeout,
                           Path(args.output_dir))
        Path(args.worker_output).write_text(json.dumps(record, ensure_ascii=False) + '\n', encoding='utf-8')
        return

    tasks_dir = Path(args.tasks_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = args.source or sorted(path.stem for path in tasks_dir.glob('*.json'))
    if not sources:
        raise SystemExit(f'No task JSON files found in {tasks_dir}')

    all_records: List[Dict[str, Any]] = []
    for source in sources:
        tasks = _load_tasks(tasks_dir, source)
        if args.limit:
            tasks = tasks[:args.limit]
        output_path = output_dir / f'{source}.jsonl'
        completed = set() if args.retry_failed else _completed_ids(output_path)
        pending = [task for task in tasks if task['id'] not in completed]
        print(f'[{source}] {len(tasks)} tasks, {len(completed)} completed, {len(pending)} pending', flush=True)
        if args.shard_count > 1:
            shard = [task for task in pending
                     if int(hashlib.md5(task['id'].encode('utf-8')).hexdigest(), 16) % args.shard_count
                     == args.shard_index]
            print(f'[{source}] shard {args.shard_index}/{args.shard_count}: {len(shard)} task(s)', flush=True)
            pending = shard
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {
                executor.submit(_run_task_subprocess, task, output_dir, args.config or None,
                                args.timeout_seconds, args.max_rounds, args.exec_timeout): task
                for task in pending
            }
            for future in as_completed(futures):
                task = futures[future]
                try:
                    record = future.result()
                except Exception as ex:
                    record = _timeout_record(task, _now(), time.time(), args.timeout_seconds,
                                             f'parent worker failed: {type(ex).__name__}: {ex}')
                    record['status'] = 'error'
                with output_path.open('a', encoding='utf-8') as fout:
                    fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                print(f'[{source}] {task["id"]} {record["status"]} in {record["duration_seconds"]}s, '
                      f'rounds={record["rounds"]}, approved={record["approved"]}', flush=True)
                all_records.append(record)

    records = []
    for source in sources:
        path = output_dir / f'{source}.jsonl'
        if path.exists():
            with path.open(encoding='utf-8') as fin:
                for line in fin:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    _write_summary(output_dir, records)
    print(f'Trajectories saved to {output_dir}', flush=True)


if __name__ == '__main__':
    main()
