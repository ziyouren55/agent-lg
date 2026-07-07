# MCP Integration — Plan A (底层通路) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `src/agent_lg/mcp/` 下建成完整的 MCP 客户端子系统内核 —— 从配置加载、SDK 适配、transport 工厂、生命周期、日志收集、断线重连到 `McpClient` 单 server 端到端连接与调用 —— 使一个 `McpClient` 实例能连上真实 filesystem MCP server、拉出 tool 列表、调用成功、优雅关闭；**不接入** CLI / `tools/` / `graphs/`（那是 Plan B）。

**Architecture:** 单向依赖链 `types → config → adapter / transport / lifecycle / logs / reconnect → client`；每层是纯函数或单一职责类，用官方 `mcp` Python SDK 做协议，`psutil` 做子孙进程清扫；对外通过 `McpClient` 一个类暴露单 server 生命周期，`McpManager` / `McpSource` 留给 Plan B。所有异常挂 `AgentError` 家族，logger 统一 `logging.getLogger(__name__)`。

**Tech Stack:** Python 3.11+ / uv / pydantic v2 / pydantic-settings / `mcp>=1.0`（官方 SDK）/ `psutil>=6.0` / pytest + pytest-asyncio（`asyncio_mode=auto`）/ langchain-core `BaseTool` + `StructuredTool`。

## Global Constraints

- **分支**：施工分支 `feat/mcp-integration`，从 `main` 拉起；不直接改 main。
- **目录**：所有新代码进 `src/agent_lg/mcp/`；测试进 `tests/unit/mcp/`；集成测试**不在 Plan A 范围**（放 Plan C）。
- **依赖方向**：Plan A 期间禁止 `tools/`、`cli/`、`graphs/`、`runtime/` 任何文件 import `agent_lg.mcp.*`。
- **异常边界**：所有 MCP 自定义异常继承 `agent_lg.errors.types.AgentError` 家族——配置错用 `ConfigError`，运行时错用 `ToolError`；不裸 `raise Exception(...)`。
- **Logger**：每个模块顶格 `_logger = logging.getLogger(__name__)`；**禁止** `print()`。
- **类型**：所有公开函数加类型注解，避免 `typing.Any`；数据结构用 `pydantic.BaseModel`（配置类）或 `dataclass(frozen=True)`（值对象）。
- **异步/同步不混用**：SDK API 全 async，`McpClient` 全 async；测试用 `pytest-asyncio` auto 模式，测试函数直接 `async def test_x()`，**不加** `@pytest.mark.asyncio`（`asyncio_mode=auto` 已声明）。
- **命名前缀**：MCP tool 名固定 `mcp__<server>__<tool>`，双下划线分隔（对齐 Claude Code）。
- **Server 名校验**：`mcp.json` 里 server key 含 `__` 直接 warn + 跳过（避免 parse 歧义）。
- **Env 变量展开**：支持 `${VAR}` 和 `${VAR:-default}`；未定义变量 → 抛 `ConfigError` 明确指出变量名 + server 名，**不静默** fallback 空串。
- **Transport 范围**：stdio + StreamableHTTP + SSE 三种，不做 WebSocket。
- **不发明新机制**：cancel 复用 `agent_lg.runtime.cancellation.CancellationToken` + asyncio task cancel；timeout 由 Plan B 的 `wrap_tool` 统一兜底，Plan A 内 `McpClient.call_tool` **不做** timeout 检查。
- **Roots**：`McpClient` 初始化后向 server 注册 `roots/list` handler 返回 `[file://{cwd}]`，作为安全边界。
- **Reconnect**：remote transport（http/sse）exp backoff 3 次（1s / 2s / 4s），stdio **不重连**。
- **关闭阶梯**（stdio only）：SIGINT → 100ms → SIGTERM → 400ms → SIGKILL，`psutil` 递归杀子孙进程。
- **Tool 返回类型**：Plan A 只支持 `text` content；`image` / `resource` 等其他类型 → `"[unsupported content type: {type}]"` 占位。
- **isError=True**：`format_tool_result` 保留 text 内容，返回时由 `McpClient.call_tool` 包成 `ToolError`，消息带 `[MCP <server>]` 前缀。
- **测试位置**：单元测试用 mock SDK session；不启真实子进程（那是 Plan C）。**唯一例外**：`lifecycle.shutdown_stdio_process` 的测试用一个短命的 `python -c "while True: pass"` 子进程验 SIGTERM/SIGKILL 递进。

---

## File Map

**新建**：

```
src/agent_lg/mcp/
    __init__.py           # export public API: McpClient, ServerStateSnapshot, McpServerStatus, load_mcp_config, McpServerConfig
    types.py              # McpServerStatus / TransportKind enum + ServerStateSnapshot dataclass
    config.py             # pydantic 配置模型 + 3 层加载 + env 展开 + name 校验
    adapter.py            # MCP tool → BaseTool 翻译 + CallToolResult → str 格式化
    transport.py          # create_transport 工厂,分派到 SDK 的 stdio/http/sse client
    lifecycle.py          # shutdown_stdio_process 阶梯 (SIGINT/SIGTERM/SIGKILL + 子孙)
    logs.py               # StderrCollector: 后台读 stderr → logs/mcp/<server>.log + rotate
    reconnect.py          # reconnect_with_backoff (纯函数, 只 remote 用)
    client.py             # McpClient: 单 server 完整生命周期

tests/unit/mcp/
    __init__.py
    conftest.py           # 共享 fixture: mock ClientSession, fake MCP tool factory
    test_config.py
    test_adapter.py
    test_transport.py
    test_lifecycle.py
    test_logs.py
    test_reconnect.py
    test_client.py
```

**修改**：

- `pyproject.toml` — 加 `mcp>=1.0` 和 `psutil>=6.0` 到 `[project].dependencies`。
- `src/agent_lg/errors/types.py` — 新增 `McpError(AgentError)`，作为 mcp/ 子系统内部错误统一父类；不复用 `ToolError`（那是 tool wrap 层的边界，`McpError` 是子系统内部错误，两层职责不同）。

**Plan A 不动**：`tools/`、`cli/`、`graphs/`、`runtime/`、`transcript/`、`compaction/`、`context/`、`llm/`、`config/settings.py`。

---

## 任务列表总览

| # | Task | Milestone |
|---|------|-----------|
| 0 | Bootstrap 分支 + 依赖 + 空模块骨架 | 分支就绪、`from agent_lg import mcp` 不报错 |
| 1 | `mcp/types.py` + 新增 `McpError` | 类型和错误边界就位 |
| 2 | `mcp/config.py` — 单 server 配置模型 + env 展开 | 单文件加载一个 server 通过 |
| 3 | `mcp/config.py` — 3 层合并 + name 校验 + 加载 API | `load_mcp_config()` 完整 |
| 4 | `mcp/adapter.py` — schema 翻译 (`mcp_tool_to_base_tool`) | BaseTool 拿得到、schema 对得上 |
| 5 | `mcp/adapter.py` — 结果格式化 (`format_tool_result`) | text / image / isError 三分支 |
| 6 | `mcp/transport.py` — create_transport 工厂 | 三 kind 分派 |
| 7 | `mcp/lifecycle.py` — shutdown_stdio_process 阶梯 | SIGTERM / SIGKILL 递进验证 |
| 8 | `mcp/logs.py` — StderrCollector + rotate | 后台采集 + tail |
| 9 | `mcp/reconnect.py` — exp backoff 纯函数 | 3 次时序对 |
| 10 | `mcp/client.py` — McpClient.connect / list_tools / disconnect | 静态生命周期 |
| 11 | `mcp/client.py` — McpClient.call_tool + status_snapshot | 调用路径 + 快照 |
| 12 | `mcp/__init__.py` — public API 收口 | Plan A 边界成型 |

12 个 task，每个是一个 review 单元。Plan A 完工的最终里程碑：`McpClient` 能用 mock 走一遍 connect → list_tools → call_tool → disconnect，所有单元测试绿。

---

### Task 0: Bootstrap — 分支、依赖、空骨架

**Files:**
- Create: `src/agent_lg/mcp/__init__.py`
- Create: `src/agent_lg/mcp/types.py` (占位 pass)
- Create: `src/agent_lg/mcp/config.py` (占位 pass)
- Create: `src/agent_lg/mcp/adapter.py` (占位 pass)
- Create: `src/agent_lg/mcp/transport.py` (占位 pass)
- Create: `src/agent_lg/mcp/lifecycle.py` (占位 pass)
- Create: `src/agent_lg/mcp/logs.py` (占位 pass)
- Create: `src/agent_lg/mcp/reconnect.py` (占位 pass)
- Create: `src/agent_lg/mcp/client.py` (占位 pass)
- Create: `tests/unit/mcp/__init__.py` (空)
- Create: `tests/unit/mcp/conftest.py` (空,后续 task 逐步填)
- Modify: `pyproject.toml` — 加 mcp / psutil 依赖

**Interfaces:**
- Consumes: nothing yet
- Produces: `from agent_lg import mcp` 不报错；`uv run pytest tests/unit/mcp/` collect 0 test 不报错

- [ ] **Step 1: 起分支**

```bash
git checkout main
git pull --ff-only
git checkout -b feat/mcp-integration
```

- [ ] **Step 2: 加依赖**

```bash
uv add "mcp>=1.0" "psutil>=6.0"
```

Expected: `pyproject.toml` 的 `[project].dependencies` 里出现两条新行；`uv.lock` 更新。

- [ ] **Step 3: 验证依赖可 import**

```bash
uv run python -c "import mcp, psutil; print(mcp.__version__, psutil.__version__)"
```

Expected: 两个版本号打印，无 traceback。

- [ ] **Step 4: 建目录 + 占位空文件**

```bash
mkdir -p src/agent_lg/mcp tests/unit/mcp
for f in __init__ types config adapter transport lifecycle logs reconnect client; do
  echo '"""placeholder — filled in later tasks."""' > "src/agent_lg/mcp/$f.py"
done
: > tests/unit/mcp/__init__.py
: > tests/unit/mcp/conftest.py
```

- [ ] **Step 5: 验证 import 不炸 + pytest collect 干净**

```bash
uv run python -c "from agent_lg import mcp; print('ok')"
uv run pytest tests/unit/mcp/ -q --collect-only
```

Expected: `ok`；pytest collect 显示 0 tests，无 error。

- [ ] **Step 6: 提交**

```bash
git add pyproject.toml uv.lock src/agent_lg/mcp/ tests/unit/mcp/
git commit -m "feat(mcp): bootstrap mcp/ skeleton + add mcp + psutil deps"
```

---

### Task 1: `mcp/types.py` + `McpError` 异常

**Files:**
- Modify: `src/agent_lg/mcp/types.py`
- Modify: `src/agent_lg/errors/types.py` — 追加 `McpError`
- Modify: `src/agent_lg/errors/__init__.py` — export `McpError`（如未 re-export 则加）
- Test: `tests/unit/mcp/test_types.py` (new)

**Interfaces:**
- Consumes: `agent_lg.errors.types.AgentError`
- Produces:
  - `class McpServerStatus(str, Enum)` — members: `connecting`, `connected`, `disabled`, `failed`
  - `class TransportKind(str, Enum)` — members: `stdio`, `http`, `sse`
  - `@dataclass(frozen=True) class ServerStateSnapshot` — fields: `name: str`, `kind: TransportKind`, `status: McpServerStatus`, `tool_count: int`, `error: str | None`, `started_at: datetime | None`
  - `class McpError(AgentError)` — mcp 子系统内部错误统一父类

- [ ] **Step 1: 检查 errors 目录是否 re-export**

```bash
cat src/agent_lg/errors/__init__.py
```

若没有 re-export 现有的错误类，本 task 只加 `McpError` 到 `types.py` 并按现有 pattern 追加（不改 `__init__.py` 结构）。若有 re-export，同步加 `McpError`。

- [ ] **Step 2: 写 test_types.py 的失败测试**

Create `tests/unit/mcp/test_types.py`:

```python
"""mcp/types.py: 枚举 + 快照数据类 + McpError 边界的静态属性。"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime

import pytest

from agent_lg.errors.types import AgentError, McpError
from agent_lg.mcp.types import (
    McpServerStatus,
    ServerStateSnapshot,
    TransportKind,
)


def test_mcp_server_status_members() -> None:
    assert McpServerStatus.connecting.value == "connecting"
    assert McpServerStatus.connected.value == "connected"
    assert McpServerStatus.disabled.value == "disabled"
    assert McpServerStatus.failed.value == "failed"


def test_transport_kind_members() -> None:
    assert TransportKind.stdio.value == "stdio"
    assert TransportKind.http.value == "http"
    assert TransportKind.sse.value == "sse"


def test_snapshot_is_frozen() -> None:
    snap = ServerStateSnapshot(
        name="fs",
        kind=TransportKind.stdio,
        status=McpServerStatus.connected,
        tool_count=3,
        error=None,
        started_at=datetime(2026, 7, 6, 12, 0, 0),
    )
    with pytest.raises(FrozenInstanceError):
        snap.name = "other"  # type: ignore[misc]
    assert snap.tool_count == 3


def test_snapshot_error_and_started_at_nullable() -> None:
    snap = ServerStateSnapshot(
        name="x",
        kind=TransportKind.http,
        status=McpServerStatus.failed,
        tool_count=0,
        error="boom",
        started_at=None,
    )
    assert snap.error == "boom"
    assert snap.started_at is None


def test_mcp_error_is_agent_error() -> None:
    exc = McpError("boom")
    assert isinstance(exc, AgentError)
    assert str(exc) == "boom"
```

- [ ] **Step 3: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_types.py -v
```

Expected: FAIL — `ImportError: cannot import name 'McpError'`（以及 types 相关的 ImportError）。

- [ ] **Step 4: 加 `McpError` 到 `errors/types.py`**

在 `src/agent_lg/errors/types.py` 文件末尾追加：

```python
class McpError(AgentError):
    """MCP 子系统内部错误的统一边界。

    与 ToolError 分开:ToolError 是 tool wrap 层暴露给 LLM 的边界(会包成
    ToolMessage),McpError 是 mcp/ 子系统内部错误(配置错、连接错、SDK
    返回意外结构等)。McpClient.call_tool 会把 McpError 转成 ToolError
    并加 [MCP <server>] 前缀,交给 wrap_tool 层。
    """
```

如果 `src/agent_lg/errors/__init__.py` 里已经 re-export 了其他错误类（用 `grep "ToolError\|ConfigError\|AgentError" src/agent_lg/errors/__init__.py` 检查），则按同样 pattern 加 `McpError`。若 `__init__.py` 只是 `from .types import *`，什么都不用加。

- [ ] **Step 5: 写 `mcp/types.py`**

```python
"""MCP 子系统的公共类型与快照数据类。

- McpServerStatus / TransportKind: 状态与 transport 类型枚举
- ServerStateSnapshot: 给 CLI /mcp list 展示用的只读快照(Plan B 才会消费)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class McpServerStatus(str, Enum):
    """MCP server 的生命周期状态。字符串枚举便于 JSON 序列化和日志。"""

    connecting = "connecting"    # 启动阶段
    connected = "connected"      # 正常运行
    disabled = "disabled"        # 用户运行时手动禁用(不影响配置)
    failed = "failed"            # 重连也救不回来


class TransportKind(str, Enum):
    """MCP transport 类型。与 config.py 的 discriminator 字段值对齐。"""

    stdio = "stdio"
    http = "http"                # StreamableHTTP
    sse = "sse"


@dataclass(frozen=True)
class ServerStateSnapshot:
    """给 /mcp list 展示用的只读快照。

    frozen=True 保证外部拿到后不能修改;每次 McpClient.status_snapshot()
    生成一个新实例。
    """

    name: str
    kind: TransportKind
    status: McpServerStatus
    tool_count: int
    error: str | None           # failed 时的原因,其他状态为 None
    started_at: datetime | None  # connected 之后有值,用于计算 uptime
```

- [ ] **Step 6: 运行测试确认通过**

```bash
uv run pytest tests/unit/mcp/test_types.py -v
```

Expected: 4 passed。

- [ ] **Step 7: 提交**

```bash
git add src/agent_lg/mcp/types.py src/agent_lg/errors/types.py \
        src/agent_lg/errors/__init__.py tests/unit/mcp/test_types.py
git commit -m "feat(mcp): types.py enums + snapshot; new McpError under AgentError"
```

---

### Task 2: `mcp/config.py` — 单 server pydantic 模型 + env 展开

本任务只完成 pydantic 配置模型 + env 变量展开工具函数 + `_load_single_file` 内部辅助（读一个 JSON 文件 → dict[str, McpServerConfig]）。3 层合并与对外 API 放 Task 3。

**Files:**
- Modify: `src/agent_lg/mcp/config.py`
- Test: `tests/unit/mcp/test_config.py` (new)

**Interfaces:**
- Consumes: `agent_lg.errors.types.ConfigError`
- Produces:
  - `class StdioServerConfig(BaseModel)` — fields: `type: Literal["stdio"]`, `command: str`, `args: list[str]`, `env: dict[str, str]`, `enabled: bool`, `timeout: int | None`
  - `class HttpServerConfig(BaseModel)` — fields: `type: Literal["http"]`, `url: str`, `headers: dict[str, str]`, `enabled: bool`, `timeout: int | None`
  - `class SseServerConfig(BaseModel)` — fields: `type: Literal["sse"]`, `url: str`, `headers: dict[str, str]`, `enabled: bool`, `timeout: int | None`
  - `McpServerConfig` — `Annotated[Union[Stdio|Http|Sse], Field(discriminator="type")]`
  - `expand_env_vars(value: str, source_desc: str) -> str` — 内部纯函数，识别 `${VAR}` 与 `${VAR:-default}`，未定义变量抛 `ConfigError`
  - `_load_single_file(path: Path) -> dict[str, McpServerConfig]` — 内部工具函数（Task 3 会由公开的 `load_mcp_config` 调用）

- [ ] **Step 1: 写 test_config.py 的失败测试（本任务范围内）**

Create `tests/unit/mcp/test_config.py`:

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_config.py -v
```

Expected: ImportError（config.py 里什么都还没有）。

- [ ] **Step 3: 实现 `mcp/config.py`（本任务范围）**

写入 `src/agent_lg/mcp/config.py`:

```python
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


def _expand_env_in_config_dict(cfg_dict: dict, source_desc: str) -> dict:
    """递归对 cfg_dict 里所有 str value 走 expand_env_vars。

    不修改原 dict;返回新 dict。dict/list 深度递归,其他类型原样保留。
    """
    def _recurse(node):  # type: ignore[no-untyped-def]
        if isinstance(node, str):
            return expand_env_vars(node, source_desc)
        if isinstance(node, dict):
            return {k: _recurse(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_recurse(v) for v in node]
        return node

    return _recurse(cfg_dict)  # type: ignore[no-any-return]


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
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run pytest tests/unit/mcp/test_config.py -v
```

Expected: 全绿。若有 `expand_env_vars` 边界失败，看是不是 regex 少了 `_` 或 default 的转义处理。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/config.py tests/unit/mcp/test_config.py
git commit -m "feat(mcp): config pydantic models + env var expansion + single-file loader"
```

---

### Task 3: `mcp/config.py` — 3 层合并 + name 校验 + 公开 `load_mcp_config`

**Files:**
- Modify: `src/agent_lg/mcp/config.py` — 追加公开 API
- Modify: `tests/unit/mcp/test_config.py` — 追加 3 层合并 / name 校验 / 公开 API 的测试

**Interfaces:**
- Consumes: `_load_single_file` (Task 2)
- Produces:
  - `def load_mcp_config(cli_path: Path | None = None) -> dict[str, McpServerConfig]`
    - 按 CLI > project > user 顺序读三个来源，返回合并后的 dict
    - user 路径 = `Path.home() / ".agent-lg" / "mcp.json"`
    - project 路径 = `Path.cwd() / ".agent-lg" / "mcp.json"`
    - cli_path = 参数传入（可为 None）
    - 合并语义：**覆盖式**（同名 server 后加载的顶掉先加载的；顺序 user → project → cli，越靠后优先级越高）
    - 加载完后过滤：server 名含 `__` → warn + 剔除

- [ ] **Step 1: 追加测试到 test_config.py**

在 `tests/unit/mcp/test_config.py` 末尾追加：

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_config.py::test_load_mcp_config_all_missing_returns_empty -v
```

Expected: FAIL — `ImportError: cannot import name 'load_mcp_config'`。

- [ ] **Step 3: 追加实现到 `config.py`**

在 `src/agent_lg/mcp/config.py` 文件末尾追加：

```python
# ---------- 公开 API: 3 层合并 ----------

_USER_CONFIG_PATH = Path.home() / ".agent-lg" / "mcp.json"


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
    merged.update(_load_single_file(_USER_CONFIG_PATH))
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
```

- [ ] **Step 4: 运行全部 config 测试**

```bash
uv run pytest tests/unit/mcp/test_config.py -v
```

Expected: 全绿。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/config.py tests/unit/mcp/test_config.py
git commit -m "feat(mcp): 3-layer config merging (cli > project > user) + name validation"
```

---

### Task 4: `mcp/adapter.py` — MCP tool → BaseTool 翻译

**Files:**
- Modify: `src/agent_lg/mcp/adapter.py`
- Test: `tests/unit/mcp/test_adapter.py` (new)
- Modify: `tests/unit/mcp/conftest.py` — 加共享 fixture

**Interfaces:**
- Consumes: `mcp.types.Tool`（SDK 类型）、`langchain_core.tools.BaseTool`、`langchain_core.tools.StructuredTool`
- Produces:
  - `def mcp_tool_to_base_tool(mcp_tool: MCPTool, server_name: str, call_fn: Callable[[str, dict[str, object]], Awaitable[str]]) -> BaseTool`
    - `MCPTool` = `mcp.types.Tool`（在文件顶用 `from mcp.types import Tool as MCPTool` 别名，防止和内置类型名冲突）
    - 生成的 BaseTool.name = `f"mcp__{server_name}__{mcp_tool.name}"`
    - args_schema 从 `mcp_tool.inputSchema` (JSON Schema dict) 动态构建 pydantic model
    - coroutine 调用 `call_fn(mcp_tool.name, kwargs)` 返回 str

- [ ] **Step 1: 补 conftest**

写入 `tests/unit/mcp/conftest.py`:

```python
"""mcp 测试共享 fixture。

- fake_mcp_tool: 造一个 mcp.types.Tool 实例,填最小字段
"""
from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def make_mcp_tool():
    """工厂 fixture: 生成一个 mcp.types.Tool 实例。

    用法:
        tool = make_mcp_tool(name="read_file", inputSchema={"type":"object", ...})
    """
    from mcp.types import Tool

    def _make(
        name: str = "echo",
        description: str = "echo tool",
        inputSchema: dict[str, Any] | None = None,
    ):
        if inputSchema is None:
            inputSchema = {
                "type": "object",
                "properties": {"msg": {"type": "string"}},
                "required": ["msg"],
            }
        return Tool(
            name=name,
            description=description,
            inputSchema=inputSchema,
        )

    return _make
```

- [ ] **Step 2: 写 test_adapter.py 的失败测试**

Create `tests/unit/mcp/test_adapter.py`:

```python
"""mcp/adapter.py: MCP tool 翻译 + 结果格式化。"""
from __future__ import annotations

from typing import Any

import pytest
from langchain_core.tools import BaseTool

from agent_lg.mcp.adapter import mcp_tool_to_base_tool


@pytest.fixture
def call_recorder():
    """记录 call_fn 被调用的 (tool_name, args),返回固定字符串结果。"""
    calls: list[tuple[str, dict[str, Any]]] = []

    async def _fn(tool_name: str, args: dict[str, Any]) -> str:
        calls.append((tool_name, args))
        return "ok:" + tool_name

    return _fn, calls


async def test_adapter_produces_base_tool_with_prefixed_name(
    make_mcp_tool, call_recorder,
) -> None:
    call_fn, _ = call_recorder
    mcp_tool = make_mcp_tool(name="read_file")
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="filesystem", call_fn=call_fn)
    assert isinstance(bt, BaseTool)
    assert bt.name == "mcp__filesystem__read_file"


async def test_adapter_preserves_description(make_mcp_tool, call_recorder) -> None:
    call_fn, _ = call_recorder
    mcp_tool = make_mcp_tool(name="x", description="does a thing")
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="s", call_fn=call_fn)
    assert bt.description == "does a thing"


async def test_adapter_builds_args_schema_from_input_schema(
    make_mcp_tool, call_recorder,
) -> None:
    call_fn, _ = call_recorder
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "n": {"type": "integer"},
        },
        "required": ["path"],
    }
    mcp_tool = make_mcp_tool(name="t", inputSchema=schema)
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="s", call_fn=call_fn)
    args_schema = bt.args_schema
    assert args_schema is not None
    # LangChain 支持两种 args_schema: pydantic model class 或 dict schema。
    # 我们直接透传 dict 让 LangChain / LLM 层各自消化,这一步只断言拿得到即可。
    if isinstance(args_schema, dict):
        props = args_schema.get("properties", {})
    else:
        # pydantic model
        props = args_schema.model_json_schema().get("properties", {})
    assert "path" in props
    assert "n" in props


async def test_adapter_ainvoke_calls_call_fn(make_mcp_tool, call_recorder) -> None:
    call_fn, calls = call_recorder
    mcp_tool = make_mcp_tool(name="echo")
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="srv", call_fn=call_fn)
    result = await bt.ainvoke({"msg": "hi"})
    assert result == "ok:echo"
    assert calls == [("echo", {"msg": "hi"})]


async def test_adapter_ainvoke_propagates_exception(make_mcp_tool) -> None:
    async def failing(_name: str, _args: dict[str, Any]) -> str:
        raise RuntimeError("bang")

    mcp_tool = make_mcp_tool(name="t")
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="s", call_fn=failing)
    with pytest.raises(RuntimeError, match="bang"):
        await bt.ainvoke({"msg": "x"})
```

- [ ] **Step 3: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_adapter.py -v
```

Expected: ImportError。

- [ ] **Step 4: 实现 `mcp/adapter.py`（翻译部分,结果格式化下 task 加）**

写入 `src/agent_lg/mcp/adapter.py`:

```python
"""MCP SDK 类型 ↔ LangChain BaseTool 翻译层。

两个纯函数:
- mcp_tool_to_base_tool: MCP Tool → StructuredTool(装 mcp__<server>__<tool> 前缀)
- format_tool_result:    CallToolResult → str(下一个 task 加)

这是本子系统"薄适配层"的核心,保证除 client.py 外没人碰 SDK 类型。
"""
from __future__ import annotations

from typing import Awaitable, Callable

from langchain_core.tools import BaseTool, StructuredTool
from mcp.types import Tool as MCPTool

# call_fn 契约:入参 (mcp tool_name, args dict) → 返回 str(已 format 过的 tool result)
_CallFn = Callable[[str, dict[str, object]], Awaitable[str]]


def mcp_tool_to_base_tool(
    mcp_tool: MCPTool,
    server_name: str,
    call_fn: _CallFn,
) -> BaseTool:
    """把 MCP Tool 翻译成 LangChain StructuredTool。

    - name:      mcp__<server>__<mcp_tool.name>
    - description: mcp_tool.description or ""
    - args_schema: 直接透传 mcp_tool.inputSchema (JSON Schema dict);
                   StructuredTool 支持 dict schema,LLM 层拿到会自己校验。
    - coroutine: 调 call_fn(mcp_tool.name, kwargs) 拿字符串返回

    call_fn 由 McpClient 提供(见 Task 11),内部走 session.call_tool。
    """
    prefixed_name = f"mcp__{server_name}__{mcp_tool.name}"
    original_name = mcp_tool.name

    async def _runner(**kwargs: object) -> str:
        return await call_fn(original_name, dict(kwargs))

    return StructuredTool.from_function(
        coroutine=_runner,
        name=prefixed_name,
        description=mcp_tool.description or "",
        args_schema=mcp_tool.inputSchema,  # JSON Schema dict; StructuredTool 支持
    )
```

- [ ] **Step 5: 运行测试确认通过**

```bash
uv run pytest tests/unit/mcp/test_adapter.py -v
```

Expected: 5 passed。若 `StructuredTool.from_function` 拒绝 dict schema，改成显式构建 pydantic model：用 `pydantic.create_model` 从 `inputSchema.properties` 建字段（`type: string → str`、`integer → int`、`number → float`、`boolean → bool`、`array → list`、`object → dict`、其他 → `object`）。此时 test 里的 `if isinstance(args_schema, dict)` 分支会走 model 分支，仍能通过断言。

- [ ] **Step 6: 提交**

```bash
git add src/agent_lg/mcp/adapter.py tests/unit/mcp/test_adapter.py tests/unit/mcp/conftest.py
git commit -m "feat(mcp): adapter — MCP Tool -> LangChain StructuredTool with mcp__ prefix"
```

---

### Task 5: `mcp/adapter.py` — 结果格式化 `format_tool_result`

**Files:**
- Modify: `src/agent_lg/mcp/adapter.py` — 追加 `format_tool_result`
- Modify: `tests/unit/mcp/test_adapter.py` — 追加测试

**Interfaces:**
- Consumes: `mcp.types.CallToolResult`
- Produces:
  - `def format_tool_result(result: CallToolResult) -> tuple[str, bool]`
    - 返回 `(text, is_error)`；is_error 是 SDK 的 `result.isError`
    - text 拼接规则：
      - 遍历 `result.content` list，只取 type=="text" 的 item 的 `.text`
      - 非 text 类型（image / resource / audio / …）→ 占位 `"[unsupported content type: {type}]"`
      - 多个 content item 用 `"\n"` 连接
    - `is_error=True` 时保留 text 内容原样返回，让 caller（`McpClient.call_tool`）决定是否包成 `ToolError`

**说明**：拆成 `(text, is_error)` 元组是为了让 `McpClient.call_tool` 能拿到 raw is_error 做前缀装饰，而不用二次 parse 字符串。

- [ ] **Step 1: 追加测试**

在 `tests/unit/mcp/test_adapter.py` 末尾追加：

```python
# ---------- format_tool_result ----------

def _make_result(
    content_items: list[dict[str, Any]],
    is_error: bool = False,
):
    """造一个 CallToolResult 实例。SDK 的 content 是 discriminated union,
    直接用 mcp.types 的构造函数。"""
    from mcp.types import CallToolResult

    return CallToolResult(content=content_items, isError=is_error)


def test_format_single_text_content() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([{"type": "text", "text": "hello"}])
    text, is_err = format_tool_result(result)
    assert text == "hello"
    assert is_err is False


def test_format_multiple_text_joined_by_newline() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([
        {"type": "text", "text": "line1"},
        {"type": "text", "text": "line2"},
    ])
    text, _ = format_tool_result(result)
    assert text == "line1\nline2"


def test_format_image_content_degrades_to_placeholder() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([
        {"type": "text", "text": "before"},
        {"type": "image", "data": "b64...", "mimeType": "image/png"},
        {"type": "text", "text": "after"},
    ])
    text, _ = format_tool_result(result)
    assert "before" in text
    assert "after" in text
    assert "[unsupported content type: image]" in text


def test_format_is_error_true_propagates() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([{"type": "text", "text": "boom"}], is_error=True)
    text, is_err = format_tool_result(result)
    assert text == "boom"
    assert is_err is True


def test_format_empty_content_returns_empty_string() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([])
    text, is_err = format_tool_result(result)
    assert text == ""
    assert is_err is False
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_adapter.py -k format -v
```

Expected: ImportError on `format_tool_result`。

- [ ] **Step 3: 追加实现**

在 `src/agent_lg/mcp/adapter.py` 末尾追加：

```python
def format_tool_result(result) -> tuple[str, bool]:  # type: ignore[no-untyped-def]
    """把 CallToolResult 翻译成 (text, is_error) 元组。

    参数不加 CallToolResult 类型注解是为了避免 import 时依赖 SDK 内部
    模块结构;调用方是 McpClient,该处保证类型正确。

    - 遍历 result.content:type=="text" 的 item 取其 .text
    - 其他类型 → "[unsupported content type: {type}]"
    - 多个 item 用 \n 连接
    - 空 content → ""
    - is_error 直接透传 result.isError
    """
    parts: list[str] = []
    for item in result.content:
        # SDK 的 content item 是 pydantic 模型,type 字段用 .type 属性访问
        kind = getattr(item, "type", None)
        if kind == "text":
            parts.append(getattr(item, "text", ""))
        else:
            parts.append(f"[unsupported content type: {kind}]")
    text = "\n".join(parts)
    is_error = bool(getattr(result, "isError", False))
    return text, is_error
```

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run pytest tests/unit/mcp/test_adapter.py -v
```

Expected: 10 passed（含 Task 4 的 5 个 + 本 task 5 个）。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/adapter.py tests/unit/mcp/test_adapter.py
git commit -m "feat(mcp): adapter.format_tool_result — text-only + graceful degrade"
```

---

### Task 6: `mcp/transport.py` — create_transport 工厂

**Files:**
- Modify: `src/agent_lg/mcp/transport.py`
- Test: `tests/unit/mcp/test_transport.py` (new)

**Interfaces:**
- Consumes: `McpServerConfig`（union）、`mcp.client.stdio.stdio_client` / `mcp.client.streamable_http.streamablehttp_client` / `mcp.client.sse.sse_client`
- Produces:
  - `def create_transport(config: McpServerConfig) -> AbstractAsyncContextManager`
    - 按 config.type 分派：stdio → `stdio_client(StdioServerParameters(...))`; http → `streamablehttp_client(url, headers)`; sse → `sse_client(url, headers)`
    - 返回的 async CM `__aenter__` 得到 `(read_stream, write_stream)`（stdio/sse）或 `(read_stream, write_stream, get_session_id_fn)`（streamable http；SDK 有第三个返回值 — 见 Task 10 处理）
    - 未知 type → `McpError`

**注意**：SDK 各 transport 的 `__aenter__` 返回值元数不完全一致。我们的封装不吞掉这个差异 — 调用方 `McpClient` 用 `async with` 拿到什么就传什么给 `ClientSession`（`ClientSession` 只用前两个 stream，第三个 get_session_id 可选传/忽略）。

- [ ] **Step 1: 写 test_transport.py**

```python
"""mcp/transport.py: create_transport 工厂分派。

不启真实 subprocess/HTTP,只断言:
- stdio config → 走 stdio_client 分支
- http config  → 走 streamablehttp_client 分支
- sse config   → 走 sse_client 分支
- 未知 type    → raise McpError

用 monkeypatch 替换 SDK 的三个 client 函数,记录它们被调用即可。
"""
from __future__ import annotations

import pytest

from agent_lg.errors.types import McpError
from agent_lg.mcp.config import (
    HttpServerConfig,
    SseServerConfig,
    StdioServerConfig,
)
from agent_lg.mcp.transport import create_transport


class _FakeCM:
    """假的 async context manager,记录 __aenter__/__aexit__ 调用。"""
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.entered = False
        self.exited = False

    async def __aenter__(self):
        self.entered = True
        return ("read", "write", self.tag)

    async def __aexit__(self, *exc):
        self.exited = True
        return False


def test_create_transport_stdio_uses_stdio_client(monkeypatch: pytest.MonkeyPatch) -> None:
    called_args: dict = {}

    def fake_stdio_client(params):
        called_args["params"] = params
        return _FakeCM("stdio")

    # 替换掉 transport 模块内部引用的 stdio_client
    monkeypatch.setattr("agent_lg.mcp.transport.stdio_client", fake_stdio_client)

    cfg = StdioServerConfig(command="npx", args=["-y", "x"], env={"K": "v"})
    cm = create_transport(cfg)
    assert isinstance(cm, _FakeCM)
    assert cm.tag == "stdio"
    # 断言参数传递正确
    params = called_args["params"]
    # SDK 的 StdioServerParameters 是 pydantic 模型;不同版本字段名可能是
    # command/args/env,查关键字段存在即可
    assert getattr(params, "command", None) == "npx"
    assert getattr(params, "args", None) == ["-y", "x"]


def test_create_transport_http_uses_streamablehttp_client(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_http(url, headers=None):
        captured["url"] = url
        captured["headers"] = headers
        return _FakeCM("http")

    monkeypatch.setattr("agent_lg.mcp.transport.streamablehttp_client", fake_http)

    cfg = HttpServerConfig(url="https://a.example/mcp", headers={"X-Auth": "t"})
    cm = create_transport(cfg)
    assert isinstance(cm, _FakeCM)
    assert cm.tag == "http"
    assert captured["url"] == "https://a.example/mcp"
    assert captured["headers"] == {"X-Auth": "t"}


def test_create_transport_sse_uses_sse_client(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_sse(url, headers=None):
        captured["url"] = url
        captured["headers"] = headers
        return _FakeCM("sse")

    monkeypatch.setattr("agent_lg.mcp.transport.sse_client", fake_sse)

    cfg = SseServerConfig(url="https://b.example/sse", headers={})
    cm = create_transport(cfg)
    assert isinstance(cm, _FakeCM)
    assert cm.tag == "sse"
    assert captured["url"] == "https://b.example/sse"


def test_create_transport_unknown_type_raises() -> None:
    """一个绕过 pydantic discriminator 的伪 config 会撞到 else 分支。"""
    class Fake:
        type = "websocket"

    with pytest.raises(McpError):
        create_transport(Fake())  # type: ignore[arg-type]
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_transport.py -v
```

Expected: ImportError on `create_transport`。

- [ ] **Step 3: 实现 `mcp/transport.py`**

```python
"""MCP transport 工厂。按 config.type 分派到 SDK 的三种 client。

三种 transport 都由官方 SDK 提供 async context manager,__aenter__ 返回
stream 元组给 ClientSession 用。我们不自己实现 transport,只做分派 + 参数
装配。
"""
from __future__ import annotations

from contextlib import AbstractAsyncContextManager

from mcp import StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from agent_lg.errors.types import McpError
from agent_lg.mcp.config import (
    HttpServerConfig,
    McpServerConfig,
    SseServerConfig,
    StdioServerConfig,
)


def create_transport(config: McpServerConfig) -> AbstractAsyncContextManager:
    """按 config.type 建 SDK transport,返回 async context manager。

    调用方 `async with create_transport(cfg) as streams:`
    - stdio / sse: streams 是 (read, write) 二元组
    - http:        streams 是 (read, write, get_session_id) 三元组

    ClientSession 只需要前两个 stream,多余元素调用方忽略即可。
    """
    if isinstance(config, StdioServerConfig):
        params = StdioServerParameters(
            command=config.command,
            args=list(config.args),
            env=dict(config.env) or None,  # SDK 期望 None 表示继承,{} 表示清空
        )
        return stdio_client(params)
    if isinstance(config, HttpServerConfig):
        return streamablehttp_client(config.url, headers=dict(config.headers))
    if isinstance(config, SseServerConfig):
        return sse_client(config.url, headers=dict(config.headers))
    raise McpError(
        f"unknown transport type {getattr(config, 'type', '<no type>')!r}"
    )
```

**兼容性提示**：不同版本 SDK 的 `stdio_client` 参数、`streamablehttp_client` 的 `headers` 关键字名可能有微差异。若测试失败在参数装配处，`uv run python -c "from mcp.client.streamable_http import streamablehttp_client; help(streamablehttp_client)"` 查签名后调整参数名。

- [ ] **Step 4: 运行测试确认通过**

```bash
uv run pytest tests/unit/mcp/test_transport.py -v
```

Expected: 4 passed。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/transport.py tests/unit/mcp/test_transport.py
git commit -m "feat(mcp): transport factory — stdio / streamable-http / sse dispatch"
```

---

### Task 7: `mcp/lifecycle.py` — `shutdown_stdio_process` 阶梯

**Files:**
- Modify: `src/agent_lg/mcp/lifecycle.py`
- Test: `tests/unit/mcp/test_lifecycle.py` (new)

**Interfaces:**
- Consumes: `psutil`
- Produces:
  - `async def shutdown_stdio_process(pid: int, *, sigint_wait_ms: int = 100, sigterm_wait_ms: int = 400) -> None`
    - 阶梯：SIGINT → 等 sigint_wait_ms → SIGTERM → 等 sigterm_wait_ms → SIGKILL
    - 每次发信号前先 `psutil.Process(pid).children(recursive=True)` 拿到子孙进程，一起发信号
    - 已死的进程（`psutil.NoSuchProcess`）忽略
    - 全部完成后**不 raise**，保证 caller 可以在 finally 里安全调
    - Windows: `psutil` 支持 SIGINT 但 Python 对进程发 SIGINT 有限制 —— 本函数只承诺 POSIX 行为，Windows fallback 到直接 SIGTERM（下面的实现用 `if os.name == "nt"` 判断）
- 内部辅助（同文件，可测）:
  - `def _collect_family(root_pid: int) -> list[int]` — 返回 root + 所有子孙 pid，dead 的排除

**注意**：本 task 是 Plan A 里唯一起真实进程的测试。用一个短命 `python -c "import time; time.sleep(30)"` 子进程验 SIGTERM 生效即可，用 `@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")` 门控。

- [ ] **Step 1: 写 test_lifecycle.py**

```python
"""mcp/lifecycle.py: shutdown_stdio_process 阶梯 + 子孙 pid 收集。

启真实 python 子进程测,只有 POSIX。
"""
from __future__ import annotations

import subprocess
import sys
import time

import psutil
import pytest

from agent_lg.mcp.lifecycle import _collect_family, shutdown_stdio_process


pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX-only signal ladder"
)


def _spawn_sleeper() -> subprocess.Popen[bytes]:
    """启一个 python 子进程 sleep 30s。"""
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _spawn_with_child() -> subprocess.Popen[bytes]:
    """启一个 shell 里再 fork 一个 python sleeper,验递归收集。"""
    return subprocess.Popen(
        [
            "sh", "-c",
            f"{sys.executable} -c 'import time; time.sleep(30)' & wait",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def test_shutdown_kills_single_process() -> None:
    proc = _spawn_sleeper()
    try:
        assert proc.poll() is None
        await shutdown_stdio_process(proc.pid, sigint_wait_ms=50, sigterm_wait_ms=100)
        # 给 OS 一点时间收尸
        for _ in range(20):
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        assert proc.poll() is not None, "process should have exited"
    finally:
        if proc.poll() is None:
            proc.kill()


async def test_shutdown_kills_grandchildren() -> None:
    """启动 sh -> python sleeper,shutdown 应把 python 子进程也杀掉。"""
    proc = _spawn_with_child()
    try:
        # 给 shell 一点时间 fork python
        time.sleep(0.5)
        parent = psutil.Process(proc.pid)
        # 有子进程
        assert len(parent.children(recursive=True)) >= 1
        family_before = _collect_family(proc.pid)
        assert len(family_before) >= 2

        await shutdown_stdio_process(proc.pid, sigint_wait_ms=50, sigterm_wait_ms=100)
        # 等所有相关 pid 都消失
        for _ in range(40):
            still_alive = [
                pid for pid in family_before if psutil.pid_exists(pid)
            ]
            if not still_alive:
                break
            time.sleep(0.05)
        remaining = [pid for pid in family_before if psutil.pid_exists(pid)]
        assert remaining == [], f"still alive: {remaining}"
    finally:
        if proc.poll() is None:
            proc.kill()


async def test_shutdown_on_already_dead_pid_is_noop() -> None:
    """对已死的 pid 调 shutdown 不该抛。"""
    proc = _spawn_sleeper()
    proc.kill()
    proc.wait(timeout=2)
    # 应无异常
    await shutdown_stdio_process(proc.pid, sigint_wait_ms=10, sigterm_wait_ms=10)


def test_collect_family_returns_root_plus_descendants() -> None:
    proc = _spawn_with_child()
    try:
        time.sleep(0.3)
        family = _collect_family(proc.pid)
        assert proc.pid in family
        # 至少还有一个子进程
        assert len(family) >= 2
    finally:
        proc.kill()
        proc.wait(timeout=2)


def test_collect_family_dead_returns_empty() -> None:
    proc = _spawn_sleeper()
    proc.kill()
    proc.wait(timeout=2)
    assert _collect_family(proc.pid) == []
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_lifecycle.py -v
```

Expected: ImportError。

- [ ] **Step 3: 实现 `mcp/lifecycle.py`**

```python
"""stdio server 的优雅关闭阶梯。

规则(学 CC + OC):
1. SIGINT → 等 sigint_wait_ms
2. SIGTERM → 等 sigterm_wait_ms
3. SIGKILL

每一步:先 psutil 收集 root + 所有子孙 pid 一起发信号,再 wait。理由:npx
之类的 wrapper 会 fork 出真正的 server 进程,只杀 root 会留孤儿。

Windows 上 SIGINT 语义不同,fallback 到直接 SIGTERM。
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal

import psutil

_logger = logging.getLogger(__name__)


def _collect_family(root_pid: int) -> list[int]:
    """返回 [root_pid, *children_recursive],已死的 pid 全部排除。"""
    try:
        root = psutil.Process(root_pid)
    except psutil.NoSuchProcess:
        return []
    result: list[int] = [root_pid]
    try:
        for child in root.children(recursive=True):
            result.append(child.pid)
    except psutil.NoSuchProcess:
        pass
    return [pid for pid in result if psutil.pid_exists(pid)]


def _send_signal(pid: int, sig: signal.Signals) -> None:
    """给单个 pid 发信号,已死或没权限 → 记 debug 后忽略。"""
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError as exc:
        _logger.debug("cannot signal %s pid=%d: %s", sig.name, pid, exc)


async def _wait_until_gone(pids: list[int], timeout_ms: int) -> list[int]:
    """轮询 pid 是否消失,最多等 timeout_ms。返回仍存活的 pid 列表。"""
    deadline = asyncio.get_event_loop().time() + (timeout_ms / 1000.0)
    poll_interval = min(0.02, timeout_ms / 1000.0 / 5) if timeout_ms > 0 else 0.02
    while asyncio.get_event_loop().time() < deadline:
        alive = [pid for pid in pids if psutil.pid_exists(pid)]
        if not alive:
            return []
        await asyncio.sleep(poll_interval)
    return [pid for pid in pids if psutil.pid_exists(pid)]


async def shutdown_stdio_process(
    pid: int,
    *,
    sigint_wait_ms: int = 100,
    sigterm_wait_ms: int = 400,
) -> None:
    """SIGINT → SIGTERM → SIGKILL 阶梯递进。

    - 每步先收集 root + 子孙 pid 一起发信号(psutil 递归 walk)
    - 每步 wait 上限用参数控制,便于测试提速
    - 全程不 raise,caller 可以在 finally 无脑调用
    """
    is_windows = os.name == "nt"

    # Step 1: SIGINT (POSIX only)
    if not is_windows:
        family = _collect_family(pid)
        if not family:
            return
        for p in family:
            _send_signal(p, signal.SIGINT)
        alive = await _wait_until_gone(family, sigint_wait_ms)
        if not alive:
            return

    # Step 2: SIGTERM
    family = _collect_family(pid)
    if not family:
        return
    for p in family:
        _send_signal(p, signal.SIGTERM)
    alive = await _wait_until_gone(family, sigterm_wait_ms)
    if not alive:
        return

    # Step 3: SIGKILL
    family = _collect_family(pid)
    for p in family:
        _send_signal(p, signal.SIGKILL)
    # 不等 SIGKILL 的 wait,交给 OS
```

- [ ] **Step 4: 运行测试**

```bash
uv run pytest tests/unit/mcp/test_lifecycle.py -v
```

Expected: 5 passed（POSIX）；Windows 上跳过。若 `test_shutdown_kills_grandchildren` 偶发失败，可能是 shell 里 python 启动慢，增加初始 `time.sleep`。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/lifecycle.py tests/unit/mcp/test_lifecycle.py
git commit -m "feat(mcp): lifecycle — SIGINT/SIGTERM/SIGKILL ladder + psutil grandchild kill"
```

---

### Task 8: `mcp/logs.py` — StderrCollector + rotate

**Files:**
- Modify: `src/agent_lg/mcp/logs.py`
- Test: `tests/unit/mcp/test_logs.py` (new)

**Interfaces:**
- Produces:
  - `class StderrCollector`:
    - `__init__(self, server_name: str, log_dir: Path = Path("logs/mcp"), max_bytes: int = 10 * 1024 * 1024, max_rotated: int = 3) -> None`
    - `async def attach(self, stream: asyncio.StreamReader) -> None` — 启后台 task 从 stream 读行 → 写文件；rotate 触发条件是当前 log 文件大小 ≥ `max_bytes`
    - `async def close(self) -> None` — 取消后台 task, flush 关闭文件
    - `def tail(self, lines: int = 200) -> str` — 读最新 log 文件的最后 N 行（memory-safe, 不整个 slurp）
  - 内部辅助（可测）:
    - `def _rotate(base_path: Path, max_rotated: int) -> None` — 把 `<base>.log` → `<base>.log.1`，`.log.1` → `.log.2`，…，最后一个丢掉

**注意**：`StderrCollector` 用于 Plan B 的 `McpClient` 承接 stdio server 的 stderr。Plan A 里只测独立行为，不接入 client。

- [ ] **Step 1: 写 test_logs.py**

```python
"""mcp/logs.py: stderr 采集 + rotate + tail。"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_lg.mcp.logs import StderrCollector, _rotate


# ---------- _rotate ----------

def test_rotate_shifts_files(tmp_path: Path) -> None:
    base = tmp_path / "srv.log"
    base.write_text("current", encoding="utf-8")
    (tmp_path / "srv.log.1").write_text("old1", encoding="utf-8")
    (tmp_path / "srv.log.2").write_text("old2", encoding="utf-8")
    _rotate(base, max_rotated=3)
    assert not base.exists()
    assert (tmp_path / "srv.log.1").read_text(encoding="utf-8") == "current"
    assert (tmp_path / "srv.log.2").read_text(encoding="utf-8") == "old1"
    assert (tmp_path / "srv.log.3").read_text(encoding="utf-8") == "old2"


def test_rotate_drops_oldest(tmp_path: Path) -> None:
    base = tmp_path / "srv.log"
    base.write_text("cur", encoding="utf-8")
    (tmp_path / "srv.log.1").write_text("a", encoding="utf-8")
    (tmp_path / "srv.log.2").write_text("b", encoding="utf-8")
    (tmp_path / "srv.log.3").write_text("c", encoding="utf-8")  # 达上限
    _rotate(base, max_rotated=3)
    # 最老的 .log.3 应被丢掉
    assert not (tmp_path / "srv.log.4").exists()
    assert (tmp_path / "srv.log.3").read_text(encoding="utf-8") == "b"
    assert (tmp_path / "srv.log.2").read_text(encoding="utf-8") == "a"
    assert (tmp_path / "srv.log.1").read_text(encoding="utf-8") == "cur"


def test_rotate_when_base_missing_is_noop(tmp_path: Path) -> None:
    # 首次运行,还没有 .log 文件 → rotate 不该抛
    _rotate(tmp_path / "srv.log", max_rotated=3)


# ---------- StderrCollector ----------

async def _make_stream_from_lines(lines: list[bytes]) -> asyncio.StreamReader:
    """把 bytes 列表灌成一个 StreamReader,EOF 表示流结束。"""
    reader = asyncio.StreamReader()
    for ln in lines:
        reader.feed_data(ln)
    reader.feed_eof()
    return reader


async def test_stderr_collector_writes_lines(tmp_path: Path) -> None:
    collector = StderrCollector(
        server_name="fs", log_dir=tmp_path, max_bytes=1_000_000, max_rotated=3
    )
    stream = await _make_stream_from_lines([b"first line\n", b"second\n"])
    await collector.attach(stream)
    # 等后台 task 消化完 EOF
    for _ in range(20):
        if not collector._task or collector._task.done():
            break
        await asyncio.sleep(0.02)
    await collector.close()
    content = (tmp_path / "fs.log").read_text(encoding="utf-8")
    assert "first line" in content
    assert "second" in content


async def test_stderr_collector_rotates_on_size(tmp_path: Path) -> None:
    """写入超过 max_bytes 时触发 rotate。"""
    collector = StderrCollector(
        server_name="fs", log_dir=tmp_path, max_bytes=50, max_rotated=3,
    )
    # 每行 30 字节,写 3 行 → 第 2 行后应触发 rotate
    stream = await _make_stream_from_lines([
        b"x" * 30 + b"\n",
        b"y" * 30 + b"\n",
        b"z" * 30 + b"\n",
    ])
    await collector.attach(stream)
    for _ in range(30):
        if not collector._task or collector._task.done():
            break
        await asyncio.sleep(0.02)
    await collector.close()
    # rotate 触发至少一次
    assert (tmp_path / "fs.log.1").exists(), "expected rotation to have happened"


async def test_stderr_collector_tail_returns_last_n_lines(tmp_path: Path) -> None:
    collector = StderrCollector(
        server_name="fs", log_dir=tmp_path, max_bytes=1_000_000, max_rotated=3,
    )
    stream = await _make_stream_from_lines([
        f"line {i}\n".encode() for i in range(10)
    ])
    await collector.attach(stream)
    for _ in range(20):
        if not collector._task or collector._task.done():
            break
        await asyncio.sleep(0.02)
    await collector.close()
    tail = collector.tail(lines=3)
    assert "line 7" in tail
    assert "line 8" in tail
    assert "line 9" in tail
    assert "line 6" not in tail


def test_stderr_collector_tail_when_no_log_returns_empty(tmp_path: Path) -> None:
    collector = StderrCollector(
        server_name="never-attached", log_dir=tmp_path,
    )
    assert collector.tail(lines=100) == ""
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_logs.py -v
```

Expected: ImportError。

- [ ] **Step 3: 实现 `mcp/logs.py`**

```python
"""stderr 采集 + 按大小 rotate 的日志层。

每个 stdio server 一个 StderrCollector 实例。写入路径 <log_dir>/<name>.log,
超 max_bytes 触发 rotate: .log → .log.1 → .log.2 → ... → .log.<max_rotated>
最老的丢弃。

给 /mcp logs <name> 命令留 tail() API。
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from pathlib import Path
from typing import IO

_logger = logging.getLogger(__name__)


def _rotate(base_path: Path, max_rotated: int) -> None:
    """滚动 <base>.log:.log → .log.1 → .log.2 → ... → .log.<max_rotated>。

    最老的(.log.<max_rotated>)被丢弃。base_path 不存在 → no-op。
    """
    if not base_path.exists():
        return
    # 反向遍历: max_rotated -> max_rotated-1 -> ... -> 1
    for i in range(max_rotated, 0, -1):
        src = base_path.with_suffix(base_path.suffix + f".{i - 1}") if i > 1 \
            else base_path
        dst = base_path.with_suffix(base_path.suffix + f".{i}")
        if src.exists():
            if dst.exists():
                dst.unlink()
            src.rename(dst)


class StderrCollector:
    """后台读取 stderr stream,写文件 + rotate + 提供 tail。"""

    def __init__(
        self,
        server_name: str,
        log_dir: Path = Path("logs/mcp"),
        max_bytes: int = 10 * 1024 * 1024,
        max_rotated: int = 3,
    ) -> None:
        self._server = server_name
        self._log_dir = Path(log_dir)
        self._max_bytes = max_bytes
        self._max_rotated = max_rotated
        self._log_path = self._log_dir / f"{server_name}.log"
        self._task: asyncio.Task | None = None
        self._fh: IO | None = None
        self._current_size = 0

    def _open(self) -> None:
        self._log_dir.mkdir(parents=True, exist_ok=True)
        if self._log_path.exists():
            self._current_size = self._log_path.stat().st_size
        else:
            self._current_size = 0
        self._fh = self._log_path.open("ab")

    def _maybe_rotate(self) -> None:
        if self._current_size < self._max_bytes:
            return
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        _rotate(self._log_path, self._max_rotated)
        self._open()

    async def attach(self, stream: asyncio.StreamReader) -> None:
        """启动后台采集 task。"""
        self._open()

        async def _pump() -> None:
            try:
                while True:
                    line = await stream.readline()
                    if not line:
                        break
                    if self._fh is None:
                        break
                    self._fh.write(line)
                    self._fh.flush()
                    self._current_size += len(line)
                    self._maybe_rotate()
            except Exception as exc:  # noqa: BLE001
                _logger.warning(
                    "mcp stderr collector %r crashed: %s", self._server, exc
                )

        self._task = asyncio.create_task(
            _pump(), name=f"mcp-stderr-{self._server}"
        )

    async def close(self) -> None:
        """cancel 后台 task,关闭文件。"""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def tail(self, lines: int = 200) -> str:
        """读当前 log 的最后 N 行。文件不存在 → 空串。

        用 deque(maxlen=lines) 边读边保留最后 N 行,不整个 slurp。
        """
        if not self._log_path.exists():
            return ""
        buf: deque[str] = deque(maxlen=lines)
        with self._log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                buf.append(ln)
        return "".join(buf)
```

- [ ] **Step 4: 运行测试**

```bash
uv run pytest tests/unit/mcp/test_logs.py -v
```

Expected: 8 passed。若 rotate 触发时机与测试不完全对齐（比如实现里是"写完后检查"，测试预期"写第 N 行时就 rotate"），可以调 `max_bytes` 让触发更明确。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/logs.py tests/unit/mcp/test_logs.py
git commit -m "feat(mcp): logs.StderrCollector — background pump + size rotation + tail"
```

---

### Task 9: `mcp/reconnect.py` — exp backoff 纯函数

**Files:**
- Modify: `src/agent_lg/mcp/reconnect.py`
- Test: `tests/unit/mcp/test_reconnect.py` (new)

**Interfaces:**
- Produces:
  - `async def reconnect_with_backoff(connect_fn: Callable[[], Awaitable[None]], *, delays_sec: list[float] = [1.0, 2.0, 4.0], sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep) -> bool`
    - 尝试调 `connect_fn()` 一次；成功 → 返回 True
    - 失败 → sleep `delays_sec[0]`，再试；再失败 sleep `delays_sec[1]`，再试；直到 delays_sec 用完
    - 全部失败 → 返回 False（不 raise，让 caller 决定后续状态）
    - `sleep_fn` 参数注入是为了测试可以传 mock 避免真 sleep 3 秒；默认 `asyncio.sleep`
    - `connect_fn` 抛的异常在 log 里记 warning，但不 propagate（除 CancelledError 外）

- [ ] **Step 1: 写 test_reconnect.py**

```python
"""mcp/reconnect.py: exp backoff。"""
from __future__ import annotations

import asyncio

import pytest

from agent_lg.mcp.reconnect import reconnect_with_backoff


async def test_first_attempt_succeeds_returns_true() -> None:
    call_count = 0

    async def ok():
        nonlocal call_count
        call_count += 1

    ok_result = await reconnect_with_backoff(ok)
    assert ok_result is True
    assert call_count == 1


async def test_all_attempts_fail_returns_false() -> None:
    call_count = 0
    sleep_calls: list[float] = []

    async def always_fail():
        nonlocal call_count
        call_count += 1
        raise ConnectionError("nope")

    async def fake_sleep(sec: float) -> None:
        sleep_calls.append(sec)

    result = await reconnect_with_backoff(
        always_fail,
        delays_sec=[1.0, 2.0, 4.0],
        sleep_fn=fake_sleep,
    )
    assert result is False
    # 4 次 attempt (第一次 + 3 次重试),3 次 sleep
    assert call_count == 4
    assert sleep_calls == [1.0, 2.0, 4.0]


async def test_second_attempt_succeeds() -> None:
    call_count = 0

    async def flaky():
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ConnectionError("first fail")

    sleep_calls: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleep_calls.append(sec)

    result = await reconnect_with_backoff(
        flaky,
        delays_sec=[1.0, 2.0, 4.0],
        sleep_fn=fake_sleep,
    )
    assert result is True
    assert call_count == 2
    assert sleep_calls == [1.0]  # 只 sleep 一次(第一次失败后)


async def test_cancelled_error_propagates() -> None:
    """asyncio.CancelledError 应向上抛,不进入 backoff。"""
    async def cancelled():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await reconnect_with_backoff(cancelled)


async def test_empty_delays_means_one_attempt() -> None:
    call_count = 0

    async def always_fail():
        nonlocal call_count
        call_count += 1
        raise RuntimeError()

    result = await reconnect_with_backoff(always_fail, delays_sec=[])
    assert result is False
    assert call_count == 1  # 只尝试首次,没重试
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_reconnect.py -v
```

Expected: ImportError。

- [ ] **Step 3: 实现 `mcp/reconnect.py`**

```python
"""Remote transport 断线重连:指数退避纯函数。

Stdio 不用重连(子进程死了就死了,重启是 manager 层的重装配)。
"""
from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

_logger = logging.getLogger(__name__)


async def reconnect_with_backoff(
    connect_fn: Callable[[], Awaitable[None]],
    *,
    delays_sec: list[float] | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> bool:
    """按 delays_sec 时序重试 connect_fn。

    - 首次尝试后每次失败等 delays_sec[i] 秒再试
    - 首次成功 → 返回 True(不 sleep)
    - 全部失败 → 返回 False(caller 处理:通常标 failed)
    - asyncio.CancelledError 向上抛(不吃 cancel)
    - 其他异常 → 记 warning 后走 backoff 循环
    """
    if delays_sec is None:
        delays_sec = [1.0, 2.0, 4.0]

    attempt = 0
    total_attempts = len(delays_sec) + 1  # 首次 + 重试次数

    while attempt < total_attempts:
        try:
            await connect_fn()
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "mcp reconnect attempt %d/%d failed: %s",
                attempt + 1, total_attempts, exc,
            )
            attempt += 1
            if attempt < total_attempts:
                await sleep_fn(delays_sec[attempt - 1])

    return False
```

- [ ] **Step 4: 运行测试**

```bash
uv run pytest tests/unit/mcp/test_reconnect.py -v
```

Expected: 5 passed。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/reconnect.py tests/unit/mcp/test_reconnect.py
git commit -m "feat(mcp): reconnect — exp backoff pure function (1s/2s/4s default)"
```

---

### Task 10: `mcp/client.py` — connect / list_tools / disconnect

Task 10 只做 McpClient 的静态生命周期部分（连接、拉 tool 列表、断开）。call_tool 与 status_snapshot 放 Task 11。

**Files:**
- Modify: `src/agent_lg/mcp/client.py`
- Test: `tests/unit/mcp/test_client.py` (new)
- Modify: `tests/unit/mcp/conftest.py` — 加共享 `FakeSession` fixture

**Interfaces:**
- Consumes: 前面所有 mcp/ 模块 + `mcp.ClientSession` + `agent_lg.errors.types.McpError`
- Produces:
  - `class McpClient`:
    - `__init__(self, name: str, config: McpServerConfig, timeout_default: int, *, session_factory: Callable[..., "ClientSession"] | None = None, transport_factory: Callable[[McpServerConfig], AbstractAsyncContextManager] | None = None) -> None`
      - `session_factory` / `transport_factory` 参数用于测试注入 fake，默认 `None` → 用 `mcp.ClientSession` / `create_transport`
    - `async def connect(self) -> None` — 开 transport / 建 session / initialize / 拉 tool 列表并翻译；成功后 `status=connected`；异常 → `status=failed`，`error=str(exc)`
    - `def list_tools(self) -> list[BaseTool]` — 返回已翻译的 tool 列表（未连接返回 `[]`）
    - `async def disconnect(self) -> None` — 关闭 session；stdio 走 `shutdown_stdio_process`（如果 SDK 暴露了 pid，否则 close context manager 就足够）；stderr collector close；置 `session = None`
  - status/error 字段用私有属性 + property，避免外部直接改

**关键实现点**：
- MCP SDK 的 `ClientSession` 是 `AsyncExitStack` 的常见用法 —— `async with transport_cm as streams: async with ClientSession(*streams[:2]) as session: ...`。`McpClient` 内部用 `contextlib.AsyncExitStack` 管理这两层 context，`connect()` push 两层，`disconnect()` `aclose()` 一起清。
- stdio 的 pid 获取路径：SDK 的 `stdio_client` 内部启的 subprocess 不直接暴露 pid，但 `mcp` SDK 有个内部字段 —— 若拿不到 pid，`disconnect()` 只依赖 SDK 自己关 subprocess（`stdio_client` 的 `__aexit__` 会走 SDK 的关闭流程）。**Plan A 里 `disconnect` 不主动调 `shutdown_stdio_process`，只依赖 SDK 的 `AsyncExitStack.aclose()`**。真正主动杀 pid 的场景（SDK close 卡死）留在 Plan B 的 `McpManager.stop()` 里用超时兜底，本 Plan A 只保 API 就位。

- [ ] **Step 1: 追加 FakeSession fixture 到 conftest**

在 `tests/unit/mcp/conftest.py` 末尾追加：

```python
class FakeSession:
    """假的 mcp.ClientSession,用来测 McpClient 生命周期。

    支持:
    - initialize()
    - list_tools() 返回预设 tool 列表
    - call_tool(name, args) 返回预设 CallToolResult (Task 11 用)
    - async context manager 协议
    - 记录调用顺序供测试断言
    """

    def __init__(self, tools=None, tool_result=None):
        self._tools = tools or []
        self._tool_result = tool_result
        self.initialized = False
        self.calls: list[tuple[str, dict]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def initialize(self):
        self.initialized = True

    async def list_tools(self):
        from types import SimpleNamespace
        return SimpleNamespace(tools=list(self._tools))

    async def call_tool(self, name, args):
        self.calls.append((name, dict(args)))
        return self._tool_result


class FakeTransportCM:
    """假的 transport async context manager,返回 (read, write) tuple。"""

    def __init__(self):
        self.entered = False
        self.exited = False

    async def __aenter__(self):
        self.entered = True
        return ("read", "write")

    async def __aexit__(self, *exc):
        self.exited = True
        return False


@pytest.fixture
def fake_session_factory():
    """返回一个 factory + 一个 list 用于 test 拿到 factory 造过的 session。"""
    created: list[FakeSession] = []

    def _factory(session_arg=None, *args, **kwargs):
        # 我们的 McpClient 会传给 session_factory 什么参数由 Task 10 决定;
        # 这里接受任意签名,固定返回预设 session。
        # session_arg 可能是 (read, write) 或 read;都不用。
        session = kwargs.pop("_preset_session", None)
        if session is None:
            session = FakeSession()
        created.append(session)
        return session

    return _factory, created
```

- [ ] **Step 2: 写 test_client.py 的失败测试**

Create `tests/unit/mcp/test_client.py`:

```python
"""mcp/client.py: McpClient 生命周期(connect / list_tools / disconnect)。

call_tool + status_snapshot 见 Task 11 追加。
"""
from __future__ import annotations

import pytest

from agent_lg.mcp.client import McpClient
from agent_lg.mcp.config import StdioServerConfig
from agent_lg.mcp.types import McpServerStatus


def _make_transport_factory(cm):
    """返回一个 factory 函数,忽略 config 参数,恒返回给定 cm。"""

    def _factory(config):
        return cm

    return _factory


def _make_session_factory(session):
    """返回一个 factory 函数,忽略入参,恒返回给定 session (它已经是 async CM)。"""

    def _factory(*args, **kwargs):
        return session

    return _factory


async def test_client_initial_state_is_connecting() -> None:
    cfg = StdioServerConfig(command="npx")
    client = McpClient(name="fs", config=cfg, timeout_default=60)
    assert client.status is McpServerStatus.connecting
    assert client.list_tools() == []


async def test_client_connect_success(make_mcp_tool, fake_session_factory) -> None:
    _factory, created = fake_session_factory
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM

    mcp_tool = make_mcp_tool(name="read_file")
    fake_session = FakeSession(tools=[mcp_tool])
    fake_cm = FakeTransportCM()

    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=_make_transport_factory(fake_cm),
        session_factory=_make_session_factory(fake_session),
    )
    await client.connect()

    assert client.status is McpServerStatus.connected
    assert fake_cm.entered
    assert fake_session.initialized
    tools = client.list_tools()
    assert len(tools) == 1
    assert tools[0].name == "mcp__fs__read_file"

    await client.disconnect()


async def test_client_connect_failure_sets_failed_and_records_error() -> None:
    from tests.unit.mcp.conftest import FakeTransportCM

    class BombSession:
        async def __aenter__(self):
            raise ConnectionError("boom")

        async def __aexit__(self, *exc):
            return False

    fake_cm = FakeTransportCM()
    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=_make_transport_factory(fake_cm),
        session_factory=_make_session_factory(BombSession()),
    )
    await client.connect()  # 不 raise;记 failed
    assert client.status is McpServerStatus.failed
    assert client.error is not None
    assert "boom" in client.error
    assert client.list_tools() == []


async def test_client_disconnect_after_connect_is_idempotent(
    make_mcp_tool, fake_session_factory,
) -> None:
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM

    fake_session = FakeSession(tools=[make_mcp_tool()])
    fake_cm = FakeTransportCM()
    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs", config=cfg, timeout_default=60,
        transport_factory=_make_transport_factory(fake_cm),
        session_factory=_make_session_factory(fake_session),
    )
    await client.connect()
    await client.disconnect()
    # 再次 disconnect 不该抛
    await client.disconnect()
    assert fake_cm.exited


async def test_client_disconnect_without_connect_is_noop() -> None:
    cfg = StdioServerConfig(command="npx")
    client = McpClient(name="fs", config=cfg, timeout_default=60)
    await client.disconnect()  # 应无异常
```

- [ ] **Step 3: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_client.py -v
```

Expected: ImportError（McpClient 还没写）。

- [ ] **Step 4: 实现 `mcp/client.py`（生命周期部分）**

写入 `src/agent_lg/mcp/client.py`:

```python
"""单个 MCP server 的完整生命周期。

McpClient 是 mcp/ 子系统对 Plan B (McpManager) 唯一暴露的执行体。
Task 10:connect / list_tools / disconnect
Task 11:call_tool / status_snapshot
"""
from __future__ import annotations

import logging
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from datetime import datetime, timezone
from typing import Any, Callable

from langchain_core.tools import BaseTool

from agent_lg.mcp.adapter import mcp_tool_to_base_tool
from agent_lg.mcp.config import McpServerConfig
from agent_lg.mcp.transport import create_transport as _default_transport_factory
from agent_lg.mcp.types import McpServerStatus

_logger = logging.getLogger(__name__)


def _default_session_factory(read, write):  # type: ignore[no-untyped-def]
    """默认 session 工厂: 用 mcp.ClientSession。

    延迟 import 避免 mcp/ 模块顶级 import 让整个模块加载贵。
    """
    from mcp import ClientSession

    return ClientSession(read, write)


class McpClient:
    """单个 MCP server 的完整生命周期。

    session_factory / transport_factory 参数用于测试注入 fake:
    - 默认走 create_transport + mcp.ClientSession
    - 测试可传 lambda 返回预设 mock
    """

    def __init__(
        self,
        name: str,
        config: McpServerConfig,
        timeout_default: int,
        *,
        session_factory: Callable[..., Any] | None = None,
        transport_factory:
            Callable[[McpServerConfig], AbstractAsyncContextManager] | None = None,
    ) -> None:
        self._name = name
        self._config = config
        self._timeout_default = timeout_default
        self._session_factory = session_factory or _default_session_factory
        self._transport_factory = transport_factory or _default_transport_factory

        self._status: McpServerStatus = McpServerStatus.connecting
        self._error: str | None = None
        self._tools: list[BaseTool] = []
        self._started_at: datetime | None = None

        # AsyncExitStack 管理 transport CM + session CM 两层
        self._stack: AsyncExitStack | None = None
        self._session: Any | None = None

    # ---------- read-only accessors ----------

    @property
    def name(self) -> str:
        return self._name

    @property
    def config(self) -> McpServerConfig:
        return self._config

    @property
    def status(self) -> McpServerStatus:
        return self._status

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def started_at(self) -> datetime | None:
        return self._started_at

    def list_tools(self) -> list[BaseTool]:
        """返回已翻译的 BaseTool 列表。未 connected → 空。"""
        return list(self._tools)

    # ---------- lifecycle ----------

    async def connect(self) -> None:
        """建立连接、initialize、拉 tool 列表。

        任何异常 → 记 failed + error,不 raise(caller 是 Manager,
        它遍历所有 client 时不该被单个失败打断)。
        """
        stack = AsyncExitStack()
        try:
            transport_cm = self._transport_factory(self._config)
            streams = await stack.enter_async_context(transport_cm)
            # streams: (read, write) 或 (read, write, get_session_id) —— 只用前两
            read_stream = streams[0]
            write_stream = streams[1]

            session = self._session_factory(read_stream, write_stream)
            self._session = await stack.enter_async_context(session)

            await self._session.initialize()

            tools_result = await self._session.list_tools()
            raw_tools = tools_result.tools
            self._tools = [
                mcp_tool_to_base_tool(
                    t, server_name=self._name, call_fn=self._call_tool_impl,
                )
                for t in raw_tools
            ]

            self._stack = stack
            self._status = McpServerStatus.connected
            self._started_at = datetime.now(tz=timezone.utc)
            self._error = None
            _logger.info(
                "mcp server %r connected with %d tools",
                self._name, len(self._tools),
            )
        except Exception as exc:  # noqa: BLE001
            self._status = McpServerStatus.failed
            self._error = str(exc)
            self._tools = []
            self._session = None
            # 尽力清理已经入栈的 CM
            try:
                await stack.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._stack = None
            _logger.warning(
                "mcp server %r failed to connect: %s", self._name, exc
            )

    async def disconnect(self) -> None:
        """关闭 session + transport(SDK 内部处理 stdio 子进程)。

        无 connect 或已 disconnect → no-op。不 raise。
        """
        if self._stack is None:
            return
        try:
            await self._stack.aclose()
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "mcp server %r disconnect error: %s", self._name, exc
            )
        finally:
            self._stack = None
            self._session = None
            self._tools = []
            # 保留 status:即便断开也让 Plan B 能读到 last-known status;
            # Manager 层若要"disconnected" 状态可以自己覆盖。

    async def _call_tool_impl(self, tool_name: str, args: dict[str, Any]) -> str:
        """给 adapter 用的回调。Task 11 补完整实现;Plan A 先留 stub 保证
        connect 期间的 tool 翻译能装配。"""
        raise NotImplementedError("call_tool implemented in Task 11")
```

- [ ] **Step 5: 运行测试**

```bash
uv run pytest tests/unit/mcp/test_client.py -v
```

Expected: 5 passed。

- [ ] **Step 6: 提交**

```bash
git add src/agent_lg/mcp/client.py tests/unit/mcp/test_client.py tests/unit/mcp/conftest.py
git commit -m "feat(mcp): client — connect / list_tools / disconnect via AsyncExitStack"
```

---

### Task 11: `mcp/client.py` — call_tool + status_snapshot

**Files:**
- Modify: `src/agent_lg/mcp/client.py` — 补完 `_call_tool_impl` 逻辑 + 加 `status_snapshot`
- Modify: `tests/unit/mcp/test_client.py` — 追加 call_tool / status_snapshot 测试

**Interfaces:**
- Produces:
  - `async def _call_tool_impl(self, tool_name: str, args: dict[str, Any]) -> str`（补完 Task 10 的 stub）
    - 未连接 → `raise ToolError(f"[MCP {name}] server unavailable")`
    - 调 `self._session.call_tool(tool_name, args)` 拿 `CallToolResult`
    - 经 `format_tool_result` → `(text, is_error)`
    - `is_error=True` → `raise ToolError(f"[MCP {name}] {text}")`
    - 正常 → 返回 `text`
  - `def status_snapshot(self) -> ServerStateSnapshot`
    - 从 self 属性打包，`kind` 由 `config.type` → `TransportKind`

- [ ] **Step 1: 追加测试**

在 `tests/unit/mcp/test_client.py` 末尾追加：

```python
# ---------- call_tool ----------

async def test_call_tool_when_not_connected_raises_tool_error() -> None:
    from agent_lg.errors.types import ToolError
    from agent_lg.mcp.config import StdioServerConfig

    cfg = StdioServerConfig(command="npx")
    client = McpClient(name="fs", config=cfg, timeout_default=60)
    # 未 connect → tools 列表空 → 无法通过 tool 调用触发,
    # 但可以直接调 _call_tool_impl 触发 unavailable 分支
    with pytest.raises(ToolError) as excinfo:
        await client._call_tool_impl("read_file", {"path": "/x"})
    assert "[MCP fs]" in str(excinfo.value)
    assert "unavailable" in str(excinfo.value).lower()


async def test_call_tool_success_returns_formatted_text(
    make_mcp_tool,
) -> None:
    """连上之后, tool 调用应经 format_tool_result 返回 text。"""
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from mcp.types import CallToolResult
    from agent_lg.mcp.config import StdioServerConfig

    ok_result = CallToolResult(
        content=[{"type": "text", "text": "hello world"}], isError=False,
    )
    fake_session = FakeSession(
        tools=[make_mcp_tool(name="echo")],
        tool_result=ok_result,
    )
    fake_cm = FakeTransportCM()

    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="srv",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: fake_cm,
        session_factory=lambda *a, **kw: fake_session,
    )
    await client.connect()
    tools = client.list_tools()
    assert len(tools) == 1

    # 直接调翻译过的 BaseTool 走一遍全链路
    result = await tools[0].ainvoke({"msg": "hi"})
    assert result == "hello world"
    assert fake_session.calls == [("echo", {"msg": "hi"})]

    await client.disconnect()


async def test_call_tool_is_error_raises_tool_error(make_mcp_tool) -> None:
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from mcp.types import CallToolResult
    from agent_lg.errors.types import ToolError
    from agent_lg.mcp.config import StdioServerConfig

    err_result = CallToolResult(
        content=[{"type": "text", "text": "file not found"}], isError=True,
    )
    fake_session = FakeSession(
        tools=[make_mcp_tool(name="read")],
        tool_result=err_result,
    )
    fake_cm = FakeTransportCM()

    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: fake_cm,
        session_factory=lambda *a, **kw: fake_session,
    )
    await client.connect()
    tools = client.list_tools()

    with pytest.raises(ToolError) as excinfo:
        await tools[0].ainvoke({"msg": "x"})
    msg = str(excinfo.value)
    assert "[MCP fs]" in msg
    assert "file not found" in msg

    await client.disconnect()


# ---------- status_snapshot ----------

async def test_status_snapshot_when_connecting() -> None:
    from agent_lg.mcp.config import StdioServerConfig
    from agent_lg.mcp.types import (
        McpServerStatus,
        ServerStateSnapshot,
        TransportKind,
    )

    cfg = StdioServerConfig(command="npx")
    client = McpClient(name="x", config=cfg, timeout_default=60)
    snap = client.status_snapshot()
    assert isinstance(snap, ServerStateSnapshot)
    assert snap.name == "x"
    assert snap.kind is TransportKind.stdio
    assert snap.status is McpServerStatus.connecting
    assert snap.tool_count == 0
    assert snap.error is None
    assert snap.started_at is None


async def test_status_snapshot_when_connected(make_mcp_tool) -> None:
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from agent_lg.mcp.config import StdioServerConfig
    from agent_lg.mcp.types import McpServerStatus, TransportKind

    fake_session = FakeSession(tools=[make_mcp_tool(), make_mcp_tool(name="t2")])
    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: FakeTransportCM(),
        session_factory=lambda *a, **kw: fake_session,
    )
    await client.connect()
    snap = client.status_snapshot()
    assert snap.status is McpServerStatus.connected
    assert snap.tool_count == 2
    assert snap.kind is TransportKind.stdio
    assert snap.started_at is not None
    await client.disconnect()


async def test_status_snapshot_when_failed() -> None:
    from agent_lg.mcp.config import HttpServerConfig
    from agent_lg.mcp.types import McpServerStatus, TransportKind

    class BombSession:
        async def __aenter__(self):
            raise ConnectionError("dns fail")

        async def __aexit__(self, *exc):
            return False

    class DummyCM:
        async def __aenter__(self):
            return ("r", "w")

        async def __aexit__(self, *exc):
            return False

    cfg = HttpServerConfig(url="https://x.example/mcp")
    client = McpClient(
        name="remote",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: DummyCM(),
        session_factory=lambda *a, **kw: BombSession(),
    )
    await client.connect()
    snap = client.status_snapshot()
    assert snap.status is McpServerStatus.failed
    assert snap.kind is TransportKind.http
    assert snap.error is not None and "dns fail" in snap.error
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_client.py -v
```

Expected: 前 5 个（Task 10）passed，新加的 5 个 failed（有的因 `_call_tool_impl` 还是 NotImplementedError，有的因 `status_snapshot` 未实现）。

- [ ] **Step 3: 补完 `mcp/client.py`**

替换 `src/agent_lg/mcp/client.py` 里 `_call_tool_impl` 的 stub，并新增 `status_snapshot`：

首先在 import 段加上：

```python
from agent_lg.errors.types import McpError, ToolError
from agent_lg.mcp.adapter import format_tool_result
from agent_lg.mcp.types import (
    McpServerStatus,
    ServerStateSnapshot,
    TransportKind,
)
```

（把已有的 `from agent_lg.mcp.types import McpServerStatus` 扩成上面这行，其他 import 是新加。）

然后把 `_call_tool_impl` 整个方法替换成：

```python
    async def _call_tool_impl(self, tool_name: str, args: dict[str, Any]) -> str:
        """给 adapter 用的回调。BaseTool ainvoke → 这里 → SDK session.call_tool。

        错误规约:
        - 未连接 → ToolError("[MCP <name>] server unavailable")
        - session.call_tool 抛 → ToolError("[MCP <name>] {exc}")
        - CallToolResult.isError=True → ToolError("[MCP <name>] {text}")
        """
        if self._session is None or self._status is not McpServerStatus.connected:
            raise ToolError(
                f"[MCP {self._name}] server unavailable (status={self._status.value})"
            )
        try:
            raw = await self._session.call_tool(tool_name, args)
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"[MCP {self._name}] {exc}") from exc

        text, is_error = format_tool_result(raw)
        if is_error:
            raise ToolError(f"[MCP {self._name}] {text}")
        return text
```

在类末尾追加 `status_snapshot`：

```python
    def status_snapshot(self) -> ServerStateSnapshot:
        """给 Plan B 的 /mcp list 用的只读快照。"""
        kind_map = {
            "stdio": TransportKind.stdio,
            "http": TransportKind.http,
            "sse": TransportKind.sse,
        }
        kind = kind_map.get(self._config.type)
        if kind is None:
            raise McpError(
                f"internal: unknown transport type {self._config.type!r} "
                f"in server {self._name!r}"
            )
        return ServerStateSnapshot(
            name=self._name,
            kind=kind,
            status=self._status,
            tool_count=len(self._tools),
            error=self._error,
            started_at=self._started_at,
        )
```

- [ ] **Step 4: 运行 test_client.py 全部测试**

```bash
uv run pytest tests/unit/mcp/test_client.py -v
```

Expected: 10 passed。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/client.py tests/unit/mcp/test_client.py
git commit -m "feat(mcp): client — call_tool with ToolError boundary + status_snapshot"
```

---

### Task 12: `mcp/__init__.py` — public API 收口

Plan A 最后一步：把 `mcp/` 子系统对外暴露的公共符号集中到 `__init__.py`，让 Plan B 的 `tools/mcp_source.py` 和 `cli/slash_mcp.py` 只 import `agent_lg.mcp` 顶层。

**Files:**
- Modify: `src/agent_lg/mcp/__init__.py`
- Test: `tests/unit/mcp/test_public_api.py` (new)

**Interfaces:**
- Produces（re-export）:
  - `McpClient` (from `.client`)
  - `McpServerConfig`, `StdioServerConfig`, `HttpServerConfig`, `SseServerConfig`, `load_mcp_config` (from `.config`)
  - `McpServerStatus`, `TransportKind`, `ServerStateSnapshot` (from `.types`)
- `__all__` 显式列出上述符号

**注意**：`McpManager` 是 Plan B 的产物；本 task 只暴露 Plan A 的公共面。Plan B 会往同一个 `__init__.py` 追加。

- [ ] **Step 1: 写测试**

Create `tests/unit/mcp/test_public_api.py`:

```python
"""Plan A 边界: mcp/__init__.py 暴露的公共符号。"""
from __future__ import annotations


def test_public_api_exports_expected_symbols() -> None:
    import agent_lg.mcp as mod

    expected = {
        "McpClient",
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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_public_api.py -v
```

Expected: FAIL — `mod.__all__` 里啥都没有。

- [ ] **Step 3: 写 `mcp/__init__.py`**

替换 `src/agent_lg/mcp/__init__.py` 内容：

```python
"""agent-lg MCP (Model Context Protocol) 集成子系统。

Plan A 交付:配置加载、SDK 适配、transport 工厂、生命周期、日志、断线重连、
McpClient 单 server 完整生命周期。

Plan B 会在此追加:
- McpManager   聚合多 client
- (在 tools/mcp_source.py 里)McpSource

依赖方向规则:除 tools/mcp_source.py 和 cli/slash_mcp.py 外,禁止其他模块
import agent_lg.mcp 的内部子模块;所有外部消费只能从 agent_lg.mcp 顶层
拿 __all__ 列出的符号。
"""
from __future__ import annotations

from agent_lg.mcp.client import McpClient
from agent_lg.mcp.config import (
    HttpServerConfig,
    McpServerConfig,
    SseServerConfig,
    StdioServerConfig,
    load_mcp_config,
)
from agent_lg.mcp.types import (
    McpServerStatus,
    ServerStateSnapshot,
    TransportKind,
)

__all__ = [
    "McpClient",
    "McpServerConfig",
    "StdioServerConfig",
    "HttpServerConfig",
    "SseServerConfig",
    "load_mcp_config",
    "McpServerStatus",
    "TransportKind",
    "ServerStateSnapshot",
]
```

- [ ] **Step 4: 跑 Plan A 全部测试确认端到端绿**

```bash
uv run pytest tests/unit/mcp/ -v
```

Expected: 全绿。总数应在 45–55 之间（不严格，各 task 加起来的和）。

同步跑一遍**全项目**测试确认没打破现有的：

```bash
uv run pytest -q
```

Expected: 现有测试全绿（我们没动 tools / graphs / runtime / …，只加了 `McpError` 到 errors，若 errors/__init__.py 有 re-export 需要确认符号列表不冲突）。

- [ ] **Step 5: 提交 + 分支状态收尾**

```bash
git add src/agent_lg/mcp/__init__.py tests/unit/mcp/test_public_api.py
git commit -m "feat(mcp): __init__ — public API boundary for Plan A"
```

最后一步 —— 生成 Plan A 完成后的 milestone commit（可选，用一个空 commit 打个 milestone tag 便于 Plan B / C 从这里拉分支）：

```bash
git log --oneline main..HEAD
```

Expected: 看到 Plan A 期间的所有提交（大约 13 条：bootstrap + Task 1-12）。

---

## Plan A 完成态验证清单

Plan A 全部完工时，以下断言都应成立：

- [ ] `feat/mcp-integration` 分支上有约 13 个提交
- [ ] `uv run pytest tests/unit/mcp/ -v` 全绿，约 45–55 个测试
- [ ] `uv run pytest -q` 项目全部测试绿（Plan A 没触碰主链路）
- [ ] `uv run python -c "from agent_lg.mcp import McpClient, load_mcp_config; print('ok')"` 打印 `ok`
- [ ] `pyproject.toml` 有 `mcp>=1.0` 和 `psutil>=6.0` 两条新依赖
- [ ] `src/agent_lg/errors/types.py` 有 `McpError(AgentError)`
- [ ] 没有任何非 `mcp/` 目录的文件 import `agent_lg.mcp.*`（`grep -rn "from agent_lg.mcp" src/agent_lg/ | grep -v "src/agent_lg/mcp/"` 应为空）

Plan A **不覆盖**（进 Plan B / C）：
- ❌ `McpManager` 聚合多 client、并行 connect、reload/disable/enable
- ❌ `tools/mcp_source.py` McpSource + `tools/assembly.py` 分组 wrap timeout
- ❌ CLI 集成：`--no-mcp` / `--mcp-config` / `--mcp-debug` flag、REPL banner、slash `/mcp` 命令
- ❌ Roots capability 的 handler 注册（`ClientSession.set_notification_handler` 或类似 API；Plan B 里在 `McpManager.start()` 或 `McpClient.connect()` 补，暂时先不注册 handler，server 端拿不到 roots 时会用默认行为）
- ❌ Renderer 集成、`[MCP <server>]` 前缀在 UI 层的展示
- ❌ `Settings` 新字段 `mcp_enabled` / `mcp_timeout_default_sec` / `mcp_debug`
- ❌ 集成测试 `tests/integration/mcp/test_filesystem_e2e.py`（起真 filesystem server）
- ❌ 手测清单 10 条
- ❌ 文档更新（README、changelog）

## Self-Review

**1. Spec coverage（Plan A 范围内）：**

| Spec §2 / §5 / §6 要求 | Plan A 对应 task |
|---|---|
| `types.py`（枚举 + 快照） | Task 1 |
| `config.py`（3 层 + env 展开 + name 校验） | Task 2, 3 |
| `adapter.py`（tool 翻译 + 结果格式化） | Task 4, 5 |
| `transport.py`（stdio + http + sse 工厂） | Task 6 |
| `lifecycle.py`（SIGINT/SIGTERM/SIGKILL + psutil 子孙） | Task 7 |
| `logs.py`（StderrCollector + rotate） | Task 8 |
| `reconnect.py`（exp backoff 3 次） | Task 9 |
| `client.py`（connect / call / disconnect / status） | Task 10, 11 |
| `McpError` 新异常 | Task 1 |
| `[MCP <server>]` 前缀 | Task 11（`_call_tool_impl` 错误路径） |
| `mcp__<server>__<tool>` 前缀 | Task 4 |
| `mcp>=1.0` / `psutil>=6.0` 依赖 | Task 0 |
| 加载阶段错误处理（§5.1 表格） | Task 2, 3 |
| 连接阶段错误处理（§5.2 部分行：stdio/remote 启动失败） | Task 10（`connect()` 异常捕获 → failed） |
| 运行阶段错误处理（§5.3 部分行：tool `isError`、session 断线抛 ToolError、server 不可用抛 ToolError） | Task 11 |
| 关闭阶段（§5.4 单个 server 关闭失败 warn 后继续） | Task 10（`disconnect()` 内的 try/except + logger.warning）|

**Spec §2 里 `client.py` docstring 提的 "4. 注册 roots/list handler 返回 [file://{cwd}]"**：Plan A 里**故意不做**（写在 Plan A 不覆盖列表里），因为 SDK 注册 handler 的 API 依赖具体 SDK 版本，且第一版 filesystem server 不消费 roots 也能工作；Plan B 里作为 `McpManager.start()` 的 hook 补上，如需在 `McpClient.connect()` 里做则替代 Plan B 的对应改动。**这是 spec 覆盖的一个已知延迟项**，不是缺失。

**Spec §5.2 里 "Remote server 网络错误 → reconnect.py exp backoff 3 次"**：Plan A 完成了 `reconnect_with_backoff` 纯函数（Task 9），但**尚未在 `McpClient.connect()` 里调用**它 —— 这是 spec 覆盖的一个已知延迟项，因为 Plan A 的 `connect()` 是"首次连接失败即 failed"语义（`_error=str(exc)`），reconnect 走 `McpManager` 层"检测到远程断线时重连"的动机更强。Plan B 的 Manager 或 Plan A 后续的 `McpClient.reconnect_if_remote()` 方法会消费 `reconnect_with_backoff`；本 Plan A 只交付纯函数，不装配到 client。这在"Plan A 不覆盖"里已声明。

**2. Placeholder scan：**

搜了一遍 plan 全文：无 "TBD" / "TODO" / "fill in" / "similar to Task N"。每个 code 步骤都给了完整代码块。`_call_tool_impl` 在 Task 10 里是 `NotImplementedError` stub，但 Task 11 明确替换 —— 这是 stub-then-fill 显式模式，不是遗漏。

**3. Type consistency：**

- `McpClient` 构造签名：Task 10 / Task 11 一致（`session_factory` / `transport_factory` 关键字参数命名相同）
- `mcp_tool_to_base_tool` 签名：Task 4 定义、Task 10 内部调用（`server_name=`、`call_fn=`）一致
- `format_tool_result` 返回 `tuple[str, bool]`：Task 5 定义、Task 11 消费（`text, is_error = format_tool_result(raw)`）一致
- `McpServerConfig` union：Task 2 定义、Task 6/10/11 消费一致
- `_load_single_file` / `load_mcp_config` 名字前缀（`_` 前缀 → 私有）：Task 12 的 `test_public_api_no_leaked_private_symbols` 断言只暴露 `load_mcp_config`（无下划线），一致

一致性检查通过。

## 执行手法（推荐）

- 逐 task 用 `superpowers:subagent-driven-development` 派 subagent，每 task 一个 review 圈
- 交接给下游会话时把这份 plan 文件传过去（`docs/superpowers/plans/2026-07-06-mcp-integration-plan-A.md`）
- Plan A 收尾后再写 Plan B / Plan C

## 与 Plan B / Plan C 的接壤点

**Plan A → Plan B 的固定契约（Plan B 不能改）：**
- `agent_lg.mcp.__all__` 里列出的所有公共符号（Task 12）
- `McpClient` 的三段式生命周期（connect / list_tools + call_tool / disconnect）与其内部 status 状态机
- `McpError` 挂在 `agent_lg.errors.types` 下
- 依赖：`mcp>=1.0` + `psutil>=6.0` 已加进 pyproject
- Tool 名前缀 `mcp__<server>__<tool>` 是 adapter 生成的，manager / source 层不能改名

**Plan B 会做的事：**
- 新增 `mcp/manager.py` — `McpManager` 聚合多 client
- 新增 `tools/mcp_source.py` — `McpSource` 从 manager 取工具
- 改 `tools/assembly.py` — 分组 wrap timeout（内置+RAG 一组，MCP 逐个）
- 改 `config/settings.py` — 加 `mcp_enabled` / `mcp_timeout_default_sec` / `mcp_debug`
- 改 `cli/main.py` / `cli/repl.py` / `cli/oneshot.py` — argparse + REPL banner + 启停
- 新增 `cli/slash_mcp.py` — `/mcp` 系列命令
- 改 renderer — MCP tool call panel 摘要 + `[MCP <server>]` 前缀

**Plan C 会做的事：**
- 新增 `tests/integration/mcp/test_filesystem_e2e.py` — 起真 `npx -y @modelcontextprotocol/server-filesystem`
- 手测 10 条走完
- 更新 `README.md` + `docs/changelog.md`

