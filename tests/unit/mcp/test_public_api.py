"""Plan A 边界: mcp/__init__.py 暴露的公共符号。"""
from __future__ import annotations


def test_public_api_exports_expected_symbols() -> None:
    import agent_lg.mcp as mod

    expected = {
        "McpClient",
        "McpManager",
        "McpServerConfig",
        "StdioServerConfig",
        "HttpServerConfig",
        "SseServerConfig",
        "load_mcp_config",
        "McpServerStatus",
        "TransportKind",
        "ServerStateSnapshot",
    }
    exported = set(mod.__all__)
    missing = expected - exported
    assert not missing, f"missing from __all__: {missing}"
    for name in expected:
        assert hasattr(mod, name), f"agent_lg.mcp missing attr {name}"


def test_public_api_no_leaked_private_symbols() -> None:
    """__all__ 不该包含 _load_single_file 之类内部辅助。"""
    import agent_lg.mcp as mod

    for name in mod.__all__:
        assert not name.startswith("_"), f"leaked private symbol: {name}"
