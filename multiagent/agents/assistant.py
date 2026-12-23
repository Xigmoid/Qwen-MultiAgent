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
"""General-purpose assistant built on Qwen-Agent's ``Assistant``.

A minimal baseline agent: it answers directly, and optionally uses whatever
built-in tools are listed in ``config.json`` -> ``agent.tools``
(e.g. ``["code_interpreter"]``).  It also serves as the smallest template for
adding new agents to the registry.
"""

from typing import Any, Dict, List, Optional, Union

from qwen_agent.agents import Assistant
from qwen_agent.llm import BaseChatModel
from qwen_agent.utils.llm_config import get_agent_config, get_llm_config, load_config
from multiagent.registry import register_agent

ASSISTANT_SYSTEM_PROMPT = '''你是一个乐于助人的通用 AI 助手。请使用与用户相同的语言，准确、简洁、直接地回答问题。'''


@register_agent(
    'assistant',
    aliases=('chat',),
    description='General-purpose Qwen-Agent Assistant (optional tools via config.json -> agent.tools).',
)
def build_assistant_agent(llm: Optional[Union[dict, BaseChatModel]] = None,
                          config_path: Optional[str] = None,
                          files: Optional[List[str]] = None,
                          **kwargs) -> Assistant:
    if llm is None:
        config = load_config(config_path)
        llm = get_llm_config(config)
        agent_cfg: Dict[str, Any] = get_agent_config(config)
    else:
        agent_cfg = {}
    tools = kwargs.pop('tools', None)
    if tools is None:
        tools = agent_cfg.get('tools') or []
    return Assistant(
        llm=llm,
        system_message=ASSISTANT_SYSTEM_PROMPT,
        function_list=list(tools),
        files=files,
        name='Assistant',
        description='General-purpose assistant.',
    )
