#!/usr/bin/env python
"""Convert visual_coding trajectory JSONL records into an OpenAI-compatible chat JSON file.

Each passed record becomes one sample::

    {"messages": [...], "metadata": {...}}

The messages are the coder conversation from ``record.json`` (system / user /
assistant). Trailing verifier-feedback user messages after the last assistant
message are trimmed so each sample ends with an assistant turn. Absolute local
paths and API keys are redacted.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUCCESS_STATUSES = {'passed'}
_ABS_PATH_RE = re.compile(r'/(?:Users|home|root|private|var|tmp)/[^\s"\'\]\)>,]+')
_LOCAL_FILE_RE = re.compile(r'file:///(?:Users|home|root|private|var|tmp)/[^\s"\'\]\)>,]+')
_API_KEY_RE = re.compile(r'(?:ms-[0-9a-fA-F-]{20,}|sk-[A-Za-z0-9_-]{20,})')


def _basename(path: str) -> str:
    value = path[len('file://'):] if path.startswith('file://') else path
    try:
        return Path(value).name or value
    except Exception:
        return value


def _item_field(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def _content_text(content: Any) -> str:
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        text = _item_field(item, 'text')
        if text:
            parts.append(str(text))
            continue
        image = _item_field(item, 'image')
        if image:
            parts.append(f'[Image: {_basename(str(image))}]')
            continue
        file = _item_field(item, 'file')
        if file:
            parts.append(f'[Attached local file: {_basename(str(file))}]')
    return '\n'.join(parts)


def _sanitize_text(text: str) -> str:
    if not isinstance(text, str):
        return text
    text = _LOCAL_FILE_RE.sub('<LOCAL_FILE>', text)
    text = _ABS_PATH_RE.sub('<ABS_PATH>', text)
    return _API_KEY_RE.sub('<API_KEY>', text)


def _normalize_messages(raw_messages: List[Any], reasoning: str) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    for msg in raw_messages or []:
        role = _item_field(msg, 'role')
        content = _content_text(_item_field(msg, 'content'))
        reasoning_content = _content_text(_item_field(msg, 'reasoning_content'))
        if reasoning == 'inline' and reasoning_content:
            content = f'[THINK]\n{reasoning_content}\n\n{content}'.strip()
        item: Dict[str, Any] = {'role': role, 'content': _sanitize_text(content)}
        if reasoning == 'keep' and reasoning_content:
            item['reasoning_content'] = _sanitize_text(reasoning_content)
        messages.append(item)
    # Trim trailing feedback after the last assistant message.
    while messages and messages[-1]['role'] != 'assistant':
        messages.pop()
    return messages


def _validate_sample(sample: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    messages = sample.get('messages') or []
    if not messages:
        return ['no messages']
    roles = [msg.get('role') for msg in messages]
    if roles[0] != 'system':
        errors.append('first message is not system')
    if 'user' not in roles:
        errors.append('no user message')
    if 'assistant' not in roles:
        errors.append('no assistant message')
    if roles[-1] != 'assistant':
        errors.append('last message is not assistant')
    for i, msg in enumerate(messages):
        if msg.get('role') not in ('system', 'user', 'assistant'):
            errors.append(f'invalid role at index {i}: {msg.get("role")}')
        if not isinstance(msg.get('content'), str) or not msg['content'].strip():
            errors.append(f'empty content at index {i}')
    return errors


def _convert_record(record: Dict[str, Any], source: str, reasoning: str,
                    include_failed: bool = False) -> Tuple[Optional[Dict[str, Any]], str]:
    if record.get('status') not in SUCCESS_STATUSES and not include_failed:
        return None, f"status={record.get('status')}"
    messages = _normalize_messages(record.get('messages') or [], reasoning)
    if not messages:
        return None, 'no messages'
    sample = {
        'messages': messages,
        'metadata': {
            'id': record.get('id', ''),
            'annotation_source': source,
            'annotation_index': record.get('index'),
            'query': _sanitize_text(str(record.get('query', ''))),
            'model': record.get('model', ''),
            'rounds': record.get('rounds'),
            'approved': record.get('approved'),
            'approved_round': record.get('approved_round'),
            'duration_seconds': record.get('duration_seconds'),
            'started_at': record.get('started_at', ''),
            'message_count': len(messages),
            'artifacts_dir': _sanitize_text(str(record.get('artifacts_dir', ''))),
        },
    }
    return sample, ''


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open(encoding='utf-8') as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description='Convert visual_coding trajectory JSONL records to one OpenAI-compatible JSON file.')
    parser.add_argument('--input-dir', default=str(APP_DIR / 'outputs'))
    parser.add_argument('--output', default=str(APP_DIR / 'outputs' / 'openai_messages' / 'visual_coding.json'))
    parser.add_argument('--reasoning', choices=['keep', 'strip', 'inline'], default='keep')
    parser.add_argument('--include-failed', action='store_true')
    parser.add_argument('--allow-invalid', action='store_true')
    parser.add_argument('--max-samples', type=int, default=0)
    parser.add_argument('--pretty', action='store_true')
    args = parser.parse_args(argv)

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    if not input_dir.exists():
        raise SystemExit(f'Input directory not found: {input_dir}')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    skipped: List[Dict[str, Any]] = []
    invalid: List[Dict[str, Any]] = []
    samples_by_id: Dict[str, Dict[str, Any]] = {}

    for path in sorted(input_dir.glob('*.jsonl')):
        for record in _read_jsonl(path):
            counts['records'] += 1
            if record.get('status') not in SUCCESS_STATUSES and not args.include_failed:
                skipped.append({'id': record.get('id'), 'source': path.stem, 'reason': f"status={record.get('status')}"})
                continue
            sample, reason = _convert_record(record, path.stem, args.reasoning, include_failed=args.include_failed)
            if sample is None:
                skipped.append({'id': record.get('id'), 'source': path.stem, 'reason': reason})
                continue
            errors = _validate_sample(sample)
            if errors and not args.allow_invalid:
                invalid.append({'id': record.get('id'), 'source': path.stem, 'errors': errors})
                continue
            if errors:
                sample['metadata']['validation_errors'] = errors
            sample['metadata']['source_file'] = path.name
            samples_by_id[sample['metadata']['id']] = sample
            counts['samples'] += 1

    samples = sorted(samples_by_id.values(),
                     key=lambda item: (item['metadata'].get('annotation_source', ''),
                                       item['metadata'].get('annotation_index') or 0))
    if args.max_samples:
        samples = samples[:args.max_samples]

    result = {
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'input_dir': str(input_dir),
        'output': str(output_path),
        'reasoning_policy': args.reasoning,
        'counts': {
            'records': counts['records'],
            'samples': len(samples),
            'unique_ids': len(samples_by_id),
            'skipped': len(skipped),
            'invalid': len(invalid),
        },
        'samples': samples,
        'skipped': skipped,
        'invalid': invalid,
    }
    kwargs = {'ensure_ascii': False, 'indent': 2} if args.pretty else {'ensure_ascii': False}
    output_path.write_text(json.dumps(result, **kwargs) + '\n', encoding='utf-8')
    print(f'Samples: {len(samples)}, records: {counts["records"]}, '
          f'skipped: {len(skipped)}, invalid: {len(invalid)}')
    print(f'Output: {output_path}')


if __name__ == '__main__':
    main()
