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
"""Agent registry: one place to register and construct every agent in the project.

Every agent factory is declared with ``@register_agent(...)`` and returns an
object exposing the Qwen-Agent ``run(messages=...) -> Iterator[List[Message]]``
interface.  Both the unified CLI (``python -m multiagent``) and user code construct
agents through :func:`create_agent`, so adding a new agent only means writing a
factory and applying the decorator.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class AgentSpec:
    """Metadata + factory for one registered agent."""

    name: str
    factory: Callable[..., Any]
    description: str
    aliases: Tuple[str, ...] = ()
    tools: Tuple[str, ...] = ()
    supports_images: bool = False
    stream_printer: Optional[Callable[[List[Any], str], str]] = None


AGENT_REGISTRY: Dict[str, AgentSpec] = {}
_ALIAS_TO_NAME: Dict[str, str] = {}


def register_agent(name: str,
                   *,
                   description: str,
                   aliases: Tuple[str, ...] = (),
                   tools: Tuple[str, ...] = (),
                   supports_images: bool = False,
                   stream_printer: Optional[Callable[[List[Any], str], str]] = None):
    """Decorator registering an agent factory under ``name`` and its aliases."""

    key = name.strip().lower()
    if not key:
        raise ValueError('Agent name must not be empty.')
    if key in AGENT_REGISTRY:
        raise ValueError(f'Agent `{key}` is already registered.')
    alias_keys = tuple(alias.strip().lower() for alias in aliases if alias.strip())
    for alias in alias_keys:
        if alias in _ALIAS_TO_NAME or alias in AGENT_REGISTRY:
            raise ValueError(f'Alias `{alias}` is already taken.')

    def decorator(factory: Callable[..., Any]) -> Callable[..., Any]:
        spec = AgentSpec(
            name=key,
            factory=factory,
            description=description,
            aliases=alias_keys,
            tools=tuple(tools),
            supports_images=supports_images,
            stream_printer=stream_printer,
        )
        AGENT_REGISTRY[key] = spec
        _ALIAS_TO_NAME[key] = key
        for alias in alias_keys:
            _ALIAS_TO_NAME[alias] = key
        return factory

    return decorator


def resolve_agent_name(name: str) -> str:
    """Map an agent name or alias to its canonical registry name."""
    key = (name or '').strip().lower()
    if key not in _ALIAS_TO_NAME:
        available = ', '.join(sorted(AGENT_REGISTRY))
        raise KeyError(f'Unknown agent `{name}`. Available agents: {available}')
    return _ALIAS_TO_NAME[key]


def get_agent_spec(name: str) -> AgentSpec:
    return AGENT_REGISTRY[resolve_agent_name(name)]


def list_agents() -> List[AgentSpec]:
    return [AGENT_REGISTRY[name] for name in sorted(AGENT_REGISTRY)]


def _filter_kwargs(factory: Callable[..., Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Pass through only the kwargs the factory declares (or all if it takes **kwargs)."""
    parameters = inspect.signature(factory).parameters
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in parameters}


def create_agent(name: str, **kwargs: Any) -> Any:
    """Construct an agent by name/alias, forwarding only supported keyword arguments."""
    spec = get_agent_spec(name)
    return spec.factory(**_filter_kwargs(spec.factory, kwargs))


__all__ = [
    'AGENT_REGISTRY',
    'AgentSpec',
    'create_agent',
    'get_agent_spec',
    'list_agents',
    'register_agent',
    'resolve_agent_name',
]
