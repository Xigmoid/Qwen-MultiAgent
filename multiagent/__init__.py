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
"""Qwen Multi-Agent: DeepResearch, visual_coding and more, built on Qwen-Agent.

Importing this package registers every built-in agent in the registry.  Use
``list_agents()`` to inspect them and ``create_agent(name, ...)`` to build one.
"""

from .registry import (  # noqa: F401
    AGENT_REGISTRY,
    AgentSpec,
    create_agent,
    get_agent_spec,
    list_agents,
    register_agent,
    resolve_agent_name,
)
from . import agents  # noqa: F401  (registers all built-in agents)
from .agents.deep_research import DeepResearchAgent  # noqa: F401
from .agents.visual_coding import VisualCodingAgent, VisualCodingHarness  # noqa: F401

__all__ = [
    'AGENT_REGISTRY',
    'AgentSpec',
    'DeepResearchAgent',
    'VisualCodingAgent',
    'VisualCodingHarness',
    'create_agent',
    'get_agent_spec',
    'list_agents',
    'register_agent',
    'resolve_agent_name',
]
