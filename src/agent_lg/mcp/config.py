"""MCP 配置模型 + JSON 加载 + env 展开 + 3 层合并。

Task 2 完成:pydantic 模型 + env 展开 + _load_single_file 内部辅助
Task 3 追加:load_mcp_config 公开 API + 3 层合并 + name 校验
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from agent_lg.errors.types import ConfigError

_logger = logging.getLogger(__name__)


# ---------- pydantic 模型 ----------

class StdioServerConfig(BaseModel):
    type: Literal["stdio"] = "stdio"
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    timeout: int | None = None   # 秒;None 表示走 mcp_timeout_default_sec


class HttpServerConfig(BaseModel):
    type: Literal["http"] = "http"
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    timeout: int | None = None


class SseServerConfig(BaseModel):
    type: Literal["sse"] = "sse"
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    timeout: int | None = None


McpServerConfig = Annotated[
    Union[StdioServerConfig, HttpServerConfig, SseServerConfig],
    Field(discriminator="type"),
]

# TypeAdapter 用于把 dict 分派到正确子类;放模块级避免每次调用重建。
_SERVER_CONFIG_ADAPTER: TypeAdapter[McpServerConfig] = TypeAdapter(McpServerConfig)


# ---------- env 展开 ----------

# 匹配 ${VAR} 或 ${VAR:-default}
# - name: [A-Za-z_][A-Za-z0-9_]*  遵循 shell 变量命名
# - default: 到下一个 } 之前的任意字符(不允许嵌套 ${})
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env_vars(value: str, source_desc: str) -> str:
    """展开 value 中的 ${VAR} 和 ${VAR:-default}。

    - VAR 未定义且无 default → 抛 ConfigError(消息含 VAR 和 source_desc)
    - source_desc 用于错误消息定位(如 "server 'github'")
    """

    def _sub(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default = match.group(2)  # None if no ":-default" part
        env_val = os.environ.get(var_name)
        if env_val is not None:
            return env_val
        if default is not None:
            return default
        raise ConfigError(
            f"env variable {var_name!r} referenced by {source_desc} is not defined "
            f"and no default provided; set it in .env or shell env"
        )

    return _ENV_PATTERN.sub(_sub, value)


_JsonValue = str | int | float | bool | None | list[object] | dict[str, object]


def _expand_env_in_config_dict(
    cfg_dict: dict[str, _JsonValue],
    source_desc: str,
) -> dict[str, _JsonValue]:
    """递归对 cfg_dict 里所有 str value 走 expand_env_vars。

    不修改原 dict;返回新 dict。dict/list 深度递归,其他类型原样保留。
    参数类型 `dict[str, _JsonValue]`:JSON 语义精确,替代裸 `dict[Any, Any]`。
    """
    def _recurse(node: _JsonValue) -> _JsonValue:
        if isinstance(node, str):
            return expand_env_vars(node, source_desc)
        if isinstance(node, dict):
            return {k: _recurse(v) for k, v in node.items()}  # type: ignore[arg-type]
        if isinstance(node, list):
            return [_recurse(v) for v in node]  # type: ignore[arg-type]
        return node

    return _recurse(cfg_dict)  # type: ignore[return-value]


# ---------- 单文件加载 ----------

def _load_single_file(path: Path) -> dict[str, McpServerConfig]:
    """读一个 JSON 文件,返回 {server_name: McpServerConfig}。

    - 文件不存在 → 返回 {}
    - JSON 语法错误 → 抛 ConfigError
    - 缺 mcpServers 顶层 key → 返回 {}
    - 单个 server pydantic 校验失败 → warn + 跳过,其他保留
    - env 展开失败 → 抛 ConfigError(整个文件失败,不做软跳过)
    """
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"failed to parse {path}: {exc}") from exc
    servers = raw.get("mcpServers")
    if not isinstance(servers, dict):
        return {}

    out: dict[str, McpServerConfig] = {}
    for name, cfg_dict in servers.items():
        if not isinstance(cfg_dict, dict):
            _logger.warning(
                "mcp config %s: server %r entry is not a dict, skipped",
                path, name,
            )
            continue
        try:
            expanded = _expand_env_in_config_dict(cfg_dict, f"server {name!r}")
        except ConfigError:
            # env 未定义是硬错——用户明显忘了配 secret,不该软跳
            raise
        try:
            cfg = _SERVER_CONFIG_ADAPTER.validate_python(expanded)
        except ValidationError as exc:
            _logger.warning(
                "mcp config %s: server %r invalid, skipped: %s",
                path, name, exc,
            )
            continue
        out[name] = cfg
    return out


# ---------- 公开 API: 3 层合并 ----------


def _user_config_path() -> Path:
    """用户配置路径:~/.agent-lg/mcp.json。

    单独包一层函数以便测试用 monkeypatch.setenv("HOME", ...) 切换。
    """
    return Path.home() / ".agent-lg" / "mcp.json"


def _project_config_path() -> Path:
    """项目配置路径:当前 cwd 下的 .agent-lg/mcp.json。

    单独包一层函数以便测试用 monkeypatch.chdir 切换。
    """
    return Path.cwd() / ".agent-lg" / "mcp.json"


def load_mcp_config(cli_path: Path | None = None) -> dict[str, McpServerConfig]:
    """加载并合并三层 MCP 配置。

    优先级:CLI > project > user(后加载的顶掉先加载的,覆盖式合并)。

    - user: ~/.agent-lg/mcp.json (文件缺失 → 空)
    - project: <cwd>/.agent-lg/mcp.json (文件缺失 → 空)
    - cli: 参数传入的 path (若非 None 但文件缺失 → 抛 ConfigError)

    加载完 3 层后,过滤掉名字含 "__" 的 server(命名前缀冲突)。
    """
    merged: dict[str, McpServerConfig] = {}
    # 1. user
    merged.update(_load_single_file(_user_config_path()))
    # 2. project (overrides user)
    merged.update(_load_single_file(_project_config_path()))
    # 3. cli (overrides all)
    if cli_path is not None:
        if not cli_path.exists():
            raise ConfigError(
                f"--mcp-config points to {cli_path}, but file does not exist"
            )
        merged.update(_load_single_file(cli_path))

    # 过滤名字含 __ 的
    filtered: dict[str, McpServerConfig] = {}
    for name, cfg in merged.items():
        if "__" in name:
            _logger.warning(
                "mcp server name %r contains '__' which conflicts with the "
                "tool-name prefix convention 'mcp__<server>__<tool>'; skipped",
                name,
            )
            continue
        filtered[name] = cfg
    return filtered
