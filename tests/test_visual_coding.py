import json

import pytest

from qwen_agent.llm.schema import ASSISTANT, Message
from multiagent.agents.visual_coding.agent import (
    CodeEnvironment,
    VisualCodingHarness,
    _build_user_content,
    _content_text,
    _extract_images,
    _extract_python_code,
    _is_approved,
    _stream_print,
)

FAKE_LLM = {
    'model': 'fake-model',
    'model_server': 'http://127.0.0.1:9/v1',
    'api_key': 'EMPTY',
    'model_type': 'oai',
}


class ScriptedAssistant:
    """Minimal stand-in for a Qwen-Agent Assistant used by the harness."""

    def __init__(self, replies):
        self.replies = [reply if isinstance(reply, list) else [reply] for reply in replies]
        self.calls = []

    def run(self, messages):
        self.calls.append(list(messages))
        yield self.replies.pop(0) if self.replies else [Message(role=ASSISTANT, content='done')]


class FailingAssistant:

    def run(self, messages):
        raise RuntimeError('verifier endpoint down')
        yield  # pragma: no cover


def _assistant_msg(content):
    return Message(role=ASSISTANT, content=content)


def test_extract_python_code_picks_last_block():
    text = 'plan\n```python\nprint(1)\n```\nnotes\n```\nprint(2)\n```'
    assert _extract_python_code(text) == 'print(2)'
    assert _extract_python_code('no code here') == ''


def test_is_approved_checks_first_non_empty_line():
    assert _is_approved('APPROVED')
    assert _is_approved('**APPROVED** looks identical to the reference.')
    assert _is_approved('```\nAPPROVED\ndone\n```')
    assert not _is_approved('Not approved yet: axis labels differ')
    assert not _is_approved('')


def test_content_helpers():
    assert _content_text(None) == ''
    assert _content_text('hello') == 'hello'
    assert _content_text([{'text': 'a'}, {'image': 'x.png'}, {'text': 'b'}]) == 'a\nb'
    messages = [
        {'role': 'user', 'content': [{'image': 'ref.png'}, {'text': 'reproduce'}]},
        {'role': 'user', 'content': 'plain'},
    ]
    assert _extract_images(messages) == ['ref.png']
    assert _build_user_content('q', None) == 'q'
    assert _build_user_content('q', ['a.png']) == [{'image': 'a.png'}, {'text': 'q'}]


def test_stream_print_handles_coder_and_verifier_roles(capsys):
    messages = [
        Message(role=ASSISTANT, content='```python\nprint(1)\n```', reasoning_content='think'),
        Message(role='user', content='[Verifier] fix labels'),
    ]
    printed = _stream_print(messages, '')
    out = capsys.readouterr().out
    assert '[THINK]' in printed
    assert '[CODER]' in printed
    assert '[VERIFIER -> USER]' in printed
    assert 'fix labels' in out


def test_code_environment_compile_error(tmp_path):
    env = CodeEnvironment(tmp_path)
    result = env.execute('def broken(:', 1)
    assert result['phase'] == 'compile'
    assert result['success'] is False
    assert 'SyntaxError' in result['error']


def test_code_environment_run_success_and_collects_images(tmp_path):
    env = CodeEnvironment(tmp_path)
    code = ("from pathlib import Path\n"
            "Path('out.png').write_bytes(b'fake-image')\n"
            "print('done')\n")
    result = env.execute(code, 1)
    assert result['success'] is True
    assert result['phase'] == 'run'
    assert result['exit_code'] == 0
    assert 'done' in result['stdout']
    assert 'out.png' in result['new_files']
    assert env.collect_images(result['started_at']) == [str(tmp_path / 'out.png')]


def test_code_environment_run_failure_reports_stderr(tmp_path):
    env = CodeEnvironment(tmp_path)
    result = env.execute("raise ValueError('bad input')", 1)
    assert result['success'] is False
    assert result['exit_code'] != 0
    assert 'ValueError' in result['error']


def test_code_environment_timeout(tmp_path):
    env = CodeEnvironment(tmp_path, exec_timeout=1)
    result = env.execute('import time\ntime.sleep(5)\n', 1)
    assert result['phase'] == 'timeout'
    assert result['success'] is False
    assert '1s' in result['error']


def test_harness_approval_saves_records(tmp_path):
    coder = ScriptedAssistant([[_assistant_msg('```python\nprint("hello")\n```')]])
    verifier = ScriptedAssistant([[_assistant_msg('APPROVED\nRender matches the task.')]])
    harness = VisualCodingHarness(coder_llm=FAKE_LLM, work_dir=tmp_path, max_rounds=3)
    harness.coder = coder
    harness.verifier = verifier

    chunks = list(harness.run(messages=[{'role': 'user', 'content': 'print hello'}]))

    assert chunks
    assert len(coder.calls) == 1
    assert len(verifier.calls) == 1
    run_dirs = list(tmp_path.iterdir())
    assert len(run_dirs) == 1
    record = json.loads((run_dirs[0] / 'record.json').read_text(encoding='utf-8'))
    assert record[0]['role'] == 'system'
    assert record[1] == {'role': 'user', 'content': 'print hello'}
    assert any('APPROVED' in str(msg.get('content', '')) for msg in record)
    verifier_log = json.loads((run_dirs[0] / 'verifier_log.json').read_text(encoding='utf-8'))
    assert len(verifier_log) == 1
    assert verifier_log[0]['approved'] is True
    assert verifier_log[0]['round'] == 1
    assert (run_dirs[0] / 'visual_coding_round_1.py').exists()


def test_harness_revision_loop_keeps_feedback(tmp_path):
    coder = ScriptedAssistant([
        [_assistant_msg('```python\nprint("v1")\n```')],
        [_assistant_msg('Task finished, the chart is saved as out.png.')],
    ])
    verifier = ScriptedAssistant([[_assistant_msg('- Axis labels are missing.\n- Fix the title.')]])
    harness = VisualCodingHarness(coder_llm=FAKE_LLM, work_dir=tmp_path, max_rounds=4)
    harness.coder = coder
    harness.verifier = verifier

    list(harness.run(messages=[{'role': 'user', 'content': 'draw a chart'}]))

    assert len(coder.calls) == 2
    assert len(verifier.calls) == 1
    second_coder_messages = coder.calls[1]
    assert second_coder_messages[-1]['role'] == 'user'
    assert 'Axis labels are missing' in second_coder_messages[-1]['content']


def test_harness_falls_back_to_env_feedback_when_verifier_fails(tmp_path):
    coder = ScriptedAssistant([
        [_assistant_msg('```python\nprint("ok")\n```')],
        [_assistant_msg('finished')],
    ])
    harness = VisualCodingHarness(coder_llm=FAKE_LLM, work_dir=tmp_path, max_rounds=3)
    harness.coder = coder
    harness.verifier = FailingAssistant()

    list(harness.run(messages=[{'role': 'user', 'content': 'say ok'}]))

    assert len(coder.calls) == 2
    run_dir = next(tmp_path.iterdir())
    verifier_log = json.loads((run_dir / 'verifier_log.json').read_text(encoding='utf-8'))
    assert verifier_log[0]['approved'] is False
    assert '环境观察' in verifier_log[0]['output']
    assert verifier_log[0]['observation']['success'] is True


def test_harness_records_reference_images_in_verifier_input(tmp_path):
    coder = ScriptedAssistant([[_assistant_msg('```python\nprint(1)\n```')]])
    verifier = ScriptedAssistant([[_assistant_msg('APPROVED')]])
    harness = VisualCodingHarness(coder_llm=FAKE_LLM, work_dir=tmp_path, max_rounds=1)
    harness.coder = coder
    harness.verifier = verifier
    content = _build_user_content('reproduce this figure', ['ref.png'])

    list(harness.run(messages=[{'role': 'user', 'content': content}]))

    run_dir = next(tmp_path.iterdir())
    verifier_log = json.loads((run_dir / 'verifier_log.json').read_text(encoding='utf-8'))
    verifier_content = verifier_log[0]['input'][0]['content']
    assert {'image': 'ref.png'} in verifier_content


def test_content_helpers_work_on_message_content_items():
    content = _build_user_content('reproduce this figure', ['ref.png'])
    msg = Message(role='user', content=content)
    assert _content_text(msg['content']) == 'reproduce this figure'
    assert _extract_images([msg]) == ['ref.png']
