import subprocess
import sys
from pathlib import Path

import pytest

import multiagent
from multiagent import registry as registry_module
from multiagent.registry import (
    AGENT_REGISTRY,
    create_agent,
    get_agent_spec,
    list_agents,
    register_agent,
    resolve_agent_name,
)
from qwen_agent.llm.schema import ASSISTANT, Message

ROOT = Path(__file__).resolve().parents[1]

FAKE_LLM = {
    'model': 'fake-model',
    'model_server': 'http://127.0.0.1:9/v1',
    'api_key': 'EMPTY',
    'model_type': 'oai',
}


def _run_cli(*args):
    return subprocess.run([sys.executable, '-m', 'multiagent', *args],
                          cwd=ROOT,
                          capture_output=True,
                          text=True,
                          timeout=120)


def test_builtin_agents_are_registered():
    names = {spec.name for spec in list_agents()}
    assert {'deep_research', 'visual_coding', 'assistant'} <= names
    assert resolve_agent_name('dr') == 'deep_research'
    assert resolve_agent_name('DeepResearch') == 'deep_research'
    assert resolve_agent_name('visual_coding') == 'visual_coding'
    assert resolve_agent_name('chat') == 'assistant'

    dr = get_agent_spec('deep_research')
    assert set(dr.tools) == {'web_search', 'read_webpage', 'search_local_docs', 'research_notes'}
    assert dr.supports_images is False
    visual_coding = get_agent_spec('visual_coding')
    assert visual_coding.supports_images is True


def test_unknown_agent_raises_key_error():
    with pytest.raises(KeyError):
        resolve_agent_name('does_not_exist')


def test_register_custom_agent_and_create_agent_filters_kwargs():
    @register_agent('_test_echo', aliases=('_echo',), description='test-only agent')
    def _factory(config_path=None, llm=None):
        return {'config_path': config_path, 'llm': llm}

    try:
        assert resolve_agent_name('_echo') == '_test_echo'
        created = create_agent('_echo', config_path='x.json', max_rounds=9, unknown=True)
        assert created == {'config_path': 'x.json', 'llm': None}
        with pytest.raises(ValueError):
            register_agent('_test_echo', description='duplicate')(lambda: None)
    finally:
        AGENT_REGISTRY.pop('_test_echo', None)
        registry_module._ALIAS_TO_NAME.pop('_test_echo', None)
        registry_module._ALIAS_TO_NAME.pop('_echo', None)


def test_create_builtin_agents_from_explicit_llm_config():
    dr = create_agent('deep_research', llm=FAKE_LLM)
    visual_coding = create_agent('visual_coding', llm=FAKE_LLM, max_rounds=2)
    assistant = create_agent('assistant', llm=FAKE_LLM)

    assert isinstance(dr, multiagent.DeepResearchAgent)
    assert isinstance(visual_coding, multiagent.VisualCodingHarness)
    assert visual_coding.max_rounds == 2
    assert assistant.name == 'Assistant'


def test_cli_list():
    result = _run_cli('list')
    assert result.returncode == 0
    for name in ('deep_research', 'visual_coding', 'assistant'):
        assert name in result.stdout
    assert 'deepresearch' in result.stdout
    assert 'visual_coding' in result.stdout


def test_cli_run_requires_query_and_rejects_unknown_agent():
    result = _run_cli('run', 'visual_coding')
    assert result.returncode == 2
    assert 'requires a query' in result.stdout

    result = _run_cli('run', 'no_such_agent', 'hello')
    assert result.returncode == 2
    assert 'Unknown agent' in result.stdout


def test_cli_rejects_image_for_non_image_agent():
    result = _run_cli('run', 'deep_research', 'hello', '--image', 'a.png')
    assert result.returncode == 2
    assert 'does not support --image' in result.stdout


def test_cli_help():
    assert _run_cli('--help').returncode == 0
    assert _run_cli('run', '--help').returncode == 0
    assert _run_cli('chat', '--help').returncode == 0


def test_cmd_run_streams_with_mocked_agent(monkeypatch, capsys):
    from multiagent import cli

    captured = {}

    class FakeBot:

        def run(self, messages):
            captured['messages'] = messages
            yield [Message(role=ASSISTANT, content='mock answer')]

    monkeypatch.setattr(cli, 'create_agent', lambda name, **kwargs: FakeBot())
    rc = cli.main(['run', 'deep_research', 'hello', 'world'])
    out = capsys.readouterr().out
    assert rc == 0
    assert '[multiagent] agent=deep_research' in out
    assert 'mock answer' in out
    assert captured['messages'] == [{'role': 'user', 'content': 'hello world'}]


def test_cmd_chat_loop_with_mocked_agent(monkeypatch, capsys):
    from multiagent import cli

    class FakeBot:

        def __init__(self):
            self.calls = []

        def run(self, messages):
            self.calls.append(list(messages))
            yield [Message(role=ASSISTANT, content=f'reply #{len(self.calls)}')]

    bot = FakeBot()
    monkeypatch.setattr(cli, 'create_agent', lambda name, **kwargs: bot)
    monkeypatch.setattr('builtins.input', lambda prompt='': 'first question')
    # Stop after the first turn by raising EOFError on the second input() call.
    inputs = iter(['first question', 'quit'])
    monkeypatch.setattr('builtins.input', lambda prompt='': next(inputs))
    rc = cli.main(['chat', 'assistant'])
    out = capsys.readouterr().out
    assert rc == 0
    assert len(bot.calls) == 1
    assert 'reply #1' in out
