"""agent_lg 包入口。pyproject.toml 的 [project.scripts] agent-lg = "agent_lg:main" 走这里。"""

from agent_lg.cli.main import main

__all__ = ["main"]
