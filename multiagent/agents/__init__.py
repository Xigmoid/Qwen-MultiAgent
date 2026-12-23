"""Built-in agents.

Importing this package registers every built-in agent in ``multiagent.registry``.
Each agent lives in its own module/subpackage and self-registers with
``@register_agent``:

- ``assistant``: general-purpose baseline Assistant
- ``deep_research``: DeepResearch agent with four research tools
- ``visual_coding``: coder-verifier visual coding harness
"""

from . import assistant  # noqa: F401
from . import deep_research  # noqa: F401
from . import visual_coding  # noqa: F401
