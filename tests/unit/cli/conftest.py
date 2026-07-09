"""CLI 单测共用 fixtures。

minimal_repl_kwargs 被 test_repl.py 和 test_slash.py 同时使用，
放在 conftest.py 使整个 cli/ 子目录都能引用。
test_repl.py 中的同名 fixture 不受影响（pytest 本地定义优先）。
"""

from __future__ import annotations

import pytest


@pytest.fixture
def minimal_repl_kwargs() -> dict:
    """提供 Repl 所需的最小必填参数 dict，用于单测。"""
    from unittest.mock import MagicMock

    from rich.console import Console

    from agent_lg.cli.input_source import InputSource

    app = MagicMock()
    console = Console(force_terminal=False)
    renderer_factory = MagicMock()
    source = MagicMock(spec=InputSource)
    return {
        "app": app,
        "console": console,
        "renderer_factory": renderer_factory,
        "source": source,
    }
