"""mcp/config.py: 单 server 配置校验 + env 展开 + 单文件加载。

3 层合并/name 校验/公开 API load_mcp_config 见 Task 3 的追加测试。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_lg.errors.types import ConfigError
from agent_lg.mcp.config import (
    HttpServerConfig,
    McpServerConfig,
    SseServerConfig,
    StdioServerConfig,
    _load_single_file,
    expand_env_vars,
)


# ---------- pydantic 模型 ----------

def test_stdio_config_minimal_ok() -> None:
    cfg = StdioServerConfig(command="npx")
    assert cfg.type == "stdio"
    assert cfg.command == "npx"
    assert cfg.args == []
    assert cfg.env == {}
    assert cfg.enabled is True
    assert cfg.timeout is None


def test_http_config_requires_url() -> None:
    with pytest.raises(ValidationError):
        HttpServerConfig()  # type: ignore[call-arg]


def test_sse_config_defaults() -> None:
    cfg = SseServerConfig(url="https://x.example/mcp")
    assert cfg.type == "sse"
    assert cfg.headers == {}
    assert cfg.enabled is True
    assert cfg.timeout is None


# ---------- discriminator 分派 ----------

def test_discriminator_picks_stdio() -> None:
    from pydantic import TypeAdapter

    adapter = TypeAdapter(McpServerConfig)
    cfg = adapter.validate_python({"type": "stdio", "command": "npx"})
    assert isinstance(cfg, StdioServerConfig)


def test_discriminator_picks_http() -> None:
    from pydantic import TypeAdapter

    adapter = TypeAdapter(McpServerConfig)
    cfg = adapter.validate_python({"type": "http", "url": "https://x"})
    assert isinstance(cfg, HttpServerConfig)


def test_discriminator_rejects_unknown_type() -> None:
    from pydantic import TypeAdapter

    adapter = TypeAdapter(McpServerConfig)
    with pytest.raises(ValidationError):
        adapter.validate_python({"type": "websocket", "url": "ws://x"})


# ---------- env 变量展开 ----------

def test_expand_simple_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYTOKEN", "secret123")
    assert expand_env_vars("${MYTOKEN}", "server 'x'") == "secret123"


def test_expand_with_default_uses_default_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOSUCH", raising=False)
    assert expand_env_vars("${NOSUCH:-fallback}", "server 'x'") == "fallback"


def test_expand_with_default_uses_env_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAVEIT", "real")
    assert expand_env_vars("${HAVEIT:-fallback}", "server 'x'") == "real"


def test_expand_undefined_no_default_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOSUCHVAR", raising=False)
    with pytest.raises(ConfigError) as excinfo:
        expand_env_vars("${NOSUCHVAR}", "server 'github'")
    msg = str(excinfo.value)
    assert "NOSUCHVAR" in msg
    assert "github" in msg


def test_expand_multiple_in_same_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("A", "1")
    monkeypatch.setenv("B", "2")
    assert expand_env_vars("a=${A};b=${B}", "s") == "a=1;b=2"


def test_expand_leaves_non_env_literals(monkeypatch: pytest.MonkeyPatch) -> None:
    assert expand_env_vars("plain text", "s") == "plain text"


# ---------- _load_single_file ----------

def test_load_single_file_missing_returns_empty(tmp_path: Path) -> None:
    out = _load_single_file(tmp_path / "does-not-exist.json")
    assert out == {}


def test_load_single_file_bad_json_raises(tmp_path: Path) -> None:
    p = tmp_path / "mcp.json"
    p.write_text("{ not json", encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        _load_single_file(p)
    assert "mcp.json" in str(excinfo.value) or str(p) in str(excinfo.value)


def test_load_single_file_missing_mcpServers_key_returns_empty(tmp_path: Path) -> None:
    p = tmp_path / "mcp.json"
    p.write_text(json.dumps({"other": {}}), encoding="utf-8")
    assert _load_single_file(p) == {}


def test_load_single_file_valid_stdio(tmp_path: Path) -> None:
    p = tmp_path / "mcp.json"
    payload = {
        "mcpServers": {
            "fs": {"type": "stdio", "command": "npx", "args": ["-y", "x"]},
        }
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    out = _load_single_file(p)
    assert list(out.keys()) == ["fs"]
    assert isinstance(out["fs"], StdioServerConfig)
    assert out["fs"].command == "npx"


def test_load_single_file_env_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "abc123")
    p = tmp_path / "mcp.json"
    payload = {
        "mcpServers": {
            "gh": {
                "type": "stdio",
                "command": "npx",
                "env": {"GITHUB_TOKEN": "${GITHUB_TOKEN}"},
            }
        }
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    out = _load_single_file(p)
    assert out["gh"].env["GITHUB_TOKEN"] == "abc123"


def test_load_single_file_pydantic_error_skips_server(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """单 server 校验失败 → warn + 跳过,其他 server 保留。"""
    import logging

    p = tmp_path / "mcp.json"
    payload = {
        "mcpServers": {
            "bad": {"type": "http"},                  # 缺 url → validation error
            "good": {"type": "stdio", "command": "x"},
        }
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="agent_lg.mcp.config"):
        out = _load_single_file(p)
    assert "good" in out
    assert "bad" not in out
    assert any("bad" in rec.message for rec in caplog.records)


def test_load_single_file_undefined_env_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """env 展开失败是硬错(整个 file 失败),不是软跳过。"""
    monkeypatch.delenv("NOSUCH", raising=False)
    p = tmp_path / "mcp.json"
    payload = {
        "mcpServers": {
            "gh": {"type": "stdio", "command": "x", "env": {"K": "${NOSUCH}"}}
        }
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError):
        _load_single_file(p)


# ---------- 3 层合并 / name 校验 / 公开 API ----------


def _write_json(path: Path, servers: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")


def test_load_mcp_config_all_missing_returns_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 把 HOME 和 cwd 都指向空目录
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / "cwd" if False else tmp_path)
    from agent_lg.mcp.config import load_mcp_config
    assert load_mcp_config() == {}


def test_load_mcp_config_project_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # 无 user 配置
    monkeypatch.chdir(tmp_path)
    _write_json(
        tmp_path / ".agent-lg" / "mcp.json",
        {"fs": {"type": "stdio", "command": "npx"}},
    )
    from agent_lg.mcp.config import load_mcp_config
    out = load_mcp_config()
    assert list(out.keys()) == ["fs"]


def test_load_mcp_config_project_overrides_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    _write_json(
        home / ".agent-lg" / "mcp.json",
        {"fs": {"type": "stdio", "command": "user-cmd"}},
    )
    _write_json(
        tmp_path / ".agent-lg" / "mcp.json",
        {"fs": {"type": "stdio", "command": "project-cmd"}},
    )
    from agent_lg.mcp.config import load_mcp_config
    out = load_mcp_config()
    assert out["fs"].command == "project-cmd"  # project wins


def test_load_mcp_config_cli_overrides_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    _write_json(
        tmp_path / ".agent-lg" / "mcp.json",
        {"fs": {"type": "stdio", "command": "project-cmd"}},
    )
    cli_path = tmp_path / "cli-mcp.json"
    _write_json(
        cli_path,
        {"fs": {"type": "stdio", "command": "cli-cmd"}},
    )
    from agent_lg.mcp.config import load_mcp_config
    out = load_mcp_config(cli_path=cli_path)
    assert out["fs"].command == "cli-cmd"  # cli wins


def test_load_mcp_config_merge_disjoint_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """user 和 project 里 server 名不重叠 → 都保留。"""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    _write_json(
        home / ".agent-lg" / "mcp.json",
        {"fs": {"type": "stdio", "command": "x"}},
    )
    _write_json(
        tmp_path / ".agent-lg" / "mcp.json",
        {"gh": {"type": "stdio", "command": "y"}},
    )
    from agent_lg.mcp.config import load_mcp_config
    out = load_mcp_config()
    assert set(out.keys()) == {"fs", "gh"}


def test_load_mcp_config_rejects_server_name_with_double_underscore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    _write_json(
        tmp_path / ".agent-lg" / "mcp.json",
        {
            "good": {"type": "stdio", "command": "a"},
            "bad__name": {"type": "stdio", "command": "b"},
        },
    )
    from agent_lg.mcp.config import load_mcp_config
    with caplog.at_level(logging.WARNING, logger="agent_lg.mcp.config"):
        out = load_mcp_config()
    assert "good" in out
    assert "bad__name" not in out
    assert any("bad__name" in rec.message for rec in caplog.records)


def test_load_mcp_config_cli_missing_file_is_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI 传了明确路径但文件不存在 → 抛 ConfigError(用户明确要用它,不该静默)。"""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    from agent_lg.mcp.config import load_mcp_config
    with pytest.raises(ConfigError):
        load_mcp_config(cli_path=tmp_path / "does-not-exist.json")
