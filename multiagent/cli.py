# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unified command-line interface for every agent in the project.

Usage:
    python -m multiagent list
    python -m multiagent run deep_research "调研 2026 年 AI Agent 的主要技术趋势"
    python -m multiagent chat deep_research
    python -m multiagent run visual_coding "用 Python 画一个正弦曲线并保存为 png"
    python -m multiagent run visual_coding "复现这张图" --image ref.png --rounds 5
    python -m multiagent chat visual_coding
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Union

from qwen_agent.utils.output_beautify import typewriter_print

import multiagent  # noqa: F401  (importing the package registers built-in agents)
from multiagent.registry import AgentSpec, create_agent, get_agent_spec, list_agents


def _build_user_content(query: str, image_paths: Optional[List[str]]) -> Union[str, List[Dict[str, Any]]]:
    if not image_paths:
        return query
    content: List[Dict[str, Any]] = [{'image': path} for path in image_paths]
    content.append({'text': query})
    return content


def _stream(bot: Any, spec: AgentSpec, messages: List[Any]) -> List[Any]:
    """Run the agent, stream output to the terminal, and return the final messages."""
    printer = spec.stream_printer or typewriter_print
    printed = ''
    response: List[Any] = []
    for response in bot.run(messages=messages):
        printed = printer(response, printed)
    return response


def _agent_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    """Translate CLI flags into factory keyword arguments (filtered per factory)."""
    kwargs: Dict[str, Any] = {}
    if args.config:
        kwargs['config_path'] = args.config
    if args.max_llm_calls is not None:
        kwargs['max_llm_calls'] = args.max_llm_calls
    if args.rounds is not None:
        kwargs['max_rounds'] = args.rounds
    if args.timeout is not None:
        kwargs['exec_timeout'] = args.timeout
    if args.work_dir:
        kwargs['work_dir'] = args.work_dir
    if args.files:
        kwargs['files'] = args.files
    return kwargs


def _add_agent_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--config', default=None,
                        help='Path to the global config JSON (default: config.json at project root).')
    parser.add_argument('--max-llm-calls', type=int, default=None,
                        help='Override the per-run LLM call budget (deep_research).')
    parser.add_argument('--image', action='append', default=[],
                        help='Reference image path; repeatable (image-capable agents such as visual_coding).')
    parser.add_argument('--files', action='append', default=[],
                        help='Local file path(s) attached to the conversation; repeatable.')
    parser.add_argument('--rounds', type=int, default=None,
                        help='Max coder-verifier rounds (visual_coding).')
    parser.add_argument('--timeout', type=int, default=None,
                        help='Per-round code execution timeout in seconds (visual_coding).')
    parser.add_argument('--work-dir', default=None,
                        help='Root directory for run artifacts (visual_coding).')


def cmd_list(_: argparse.Namespace) -> int:
    specs = list_agents()
    name_width = max([len('name')] + [len(spec.name) for spec in specs])
    alias_width = max([len('aliases')] + [len(', '.join(spec.aliases)) for spec in specs])
    print(f'{"name":<{name_width}}  {"aliases":<{alias_width}}  {"images":<6}  description')
    for spec in specs:
        aliases = ', '.join(spec.aliases) or '-'
        images = 'yes' if spec.supports_images else 'no'
        print(f'{spec.name:<{name_width}}  {aliases:<{alias_width}}  {images:<6}  {spec.description}')
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    spec = get_agent_spec(args.agent)
    query = ' '.join(args.query).strip()
    if not query:
        print('Error: `run` requires a query. Use `chat` for interactive mode.')
        return 2
    if args.image and not spec.supports_images:
        print(f'Error: agent `{spec.name}` does not support --image.')
        return 2
    bot = create_agent(spec.name, **_agent_kwargs(args))
    messages = [{'role': 'user', 'content': _build_user_content(query, args.image or None)}]
    print(f'[multiagent] agent={spec.name}')
    _stream(bot, spec, messages)
    print()
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    spec = get_agent_spec(args.agent)
    if args.image and not spec.supports_images:
        print(f'Error: agent `{spec.name}` does not support --image.')
        return 2
    bot = create_agent(spec.name, **_agent_kwargs(args))
    messages: List[Any] = []
    print(f'[multiagent] agent={spec.name} (interactive; type exit/quit/q to leave)')
    while True:
        try:
            query = input('\nuser query: ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in ('exit', 'quit', 'q'):
            break
        images = list(args.image or [])
        if spec.supports_images and not images:
            try:
                image_input = input('reference image path (press enter to skip): ').strip()
            except (EOFError, KeyboardInterrupt):
                image_input = ''
            if image_input:
                images.append(image_input)
        messages.append({'role': 'user', 'content': _build_user_content(query, images or None)})
        print('bot response:')
        response = _stream(bot, spec, messages)
        messages.extend(response)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m multiagent',
        description='Unified CLI for the Qwen Multi-Agent project (DeepResearch, visual_coding, ...).',
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    subparsers.add_parser('list', help='List registered agents.')

    run_parser = subparsers.add_parser('run', help='Run one query (one-shot).')
    run_parser.add_argument('agent', help='Agent name or alias (see `list`).')
    run_parser.add_argument('query', nargs='*', help='Task / research question text.')
    _add_agent_options(run_parser)
    run_parser.set_defaults(func=cmd_run)

    chat_parser = subparsers.add_parser('chat', help='Interactive multi-turn session.')
    chat_parser.add_argument('agent', help='Agent name or alias (see `list`).')
    _add_agent_options(chat_parser)
    chat_parser.set_defaults(func=cmd_chat)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'list':
        return cmd_list(args)
    try:
        return args.func(args)
    except KeyError as ex:
        print(f'Error: {ex.args[0] if ex.args else ex}')
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
