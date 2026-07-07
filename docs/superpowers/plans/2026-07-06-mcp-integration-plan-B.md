# MCP Integration — Plan B (装配 & CLI 接入) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 Plan A 交付的 `mcp/` 子系统内核接入 agent-lg 主链路 —— 加 `McpManager` 聚合多 server、通过 `McpSource` 走 `assemble_tools` 汇入 LangGraph、通过 CLI flag + REPL banner + `/mcp` slash 命令让用户可见可控、renderer 层给 MCP tool 独立呈现。Plan B 完工后 REPL 启动能看见"⏳ filesystem …"逐 server tick、LLM 能调 MCP tool、`/mcp reload github` 能单独重启、Ctrl+C 能取消 in-flight 调用。

**Architecture:** 分层承诺不变 —— `mcp/` 子系统对外只暴露顶层 `agent_lg.mcp` 9 个符号（Plan B 新加 `McpManager` 变成 10 个）；`tools/mcp_source.py` 是"边界薄壳"，只依赖 `McpManager.list_tools()`；CLI 层拿到 `McpManager` 实例做 lifecycle 管理 + banner + slash；renderer 用**工具名前缀 `mcp__`** 识别 MCP tool 后走通用 fallback 摘要，不硬编码具体 server。

**Tech Stack:** Python 3.11+ / uv / pydantic v2 / pydantic-settings / `mcp>=1.0` / `psutil>=6.0` / Rich 15.0（`rich.live.Live` for banner tick）/ pytest + pytest-asyncio (`asyncio_mode=auto`) / langchain-core `BaseTool` + `StructuredTool`.

## Global Constraints

- **分支**：继续用 `feat/mcp-integration`，不新开分支（Plan B 直接续在 Plan A 之上）。
- **目录**：新代码进 `src/agent_lg/mcp/manager.py`（子系统内 —— 与 client 平级），`src/agent_lg/tools/mcp_source.py`（tools 装配层的边界薄壳），`src/agent_lg/cli/slash_mcp.py`（slash 命令）。测试进 `tests/unit/mcp/test_manager.py`、`tests/unit/tools/test_mcp_source.py`、`tests/unit/cli/test_slash_mcp.py`、`tests/unit/cli/test_banner.py`。
- **依赖方向**：`tools/mcp_source.py` 和 `cli/slash_mcp.py` 是**唯二** Plan A 之外允许 `import agent_lg.mcp.*` 的地方；且都只从 `agent_lg.mcp` 顶层导入（不戳 `agent_lg.mcp.client` 或 `agent_lg.mcp.manager` 内部）。`cli/main.py` / `cli/repl.py` / `cli/oneshot.py` 可以 import `agent_lg.mcp.McpManager` 用于生命周期编排，不能 import `McpClient` 直接玩。
- **异常边界**：所有 MCP 侧错误挂 `AgentError` 家族（`ConfigError` / `ToolError` / `McpError`）；面向 LLM 的错误消息保留 `[MCP <server>]` 前缀（Plan A 已建立）；面向用户的 UI 错误（banner / slash 输出）用 rich 的 `[red]✗ github (…)[/red]` 风格短消息，完整 traceback 只进 `logs/mcp/<name>.log`（`--mcp-debug` 打开时也展开台面）。
- **Logger**：每个模块顶格 `_logger = logging.getLogger(__name__)`；REPL 期间 `_logger.warning`/`.error` 会**同时**进 `logs/session_*.log` 和 stderr。
- **类型**：所有公开函数加类型注解，避免 `typing.Any`；数据结构用 `pydantic.BaseModel`（配置类）或 `dataclass(frozen=True)`（值对象）；`McpManager` 内部状态字段用私有属性 + `@property`。
- **异步/同步不混用**：`McpManager` 全 async；测试用 `pytest-asyncio` auto，async 测试直接 `async def test_x()`。
- **Timeout 语义**：`assemble_tools` 内部**分组 wrap** —— 内置 + RAG 一批走 `wrap_tools(list, timeout=settings.tool_timeout_default_sec)`；MCP tool **逐个** `wrap_tool` 用其所属 server 的 timeout（`per-server override > mcp_timeout_default_sec`）。`McpClient.call_tool` **不做** timeout 检查，wrap_tool 层统一兜底。
- **Server 生命周期**：`McpManager.start()` 并行调用所有 enabled server 的 `McpClient.connect()`；单个 server 失败**不阻断**其他 server；`stop()` 并行 disconnect 全部 client（graceful=True）。
- **UI 约定**：REPL banner 用 `rich.live.Live` 逐 server tick（"⏳ name" → "✓ name (N tools)" / "✗ name (msg)"）；`--mcp-debug` 打开时展开台面 traceback。
- **`.env` 兼容**：新增字段全部走 `pydantic-settings` alias（`MCP_ENABLED` / `MCP_TIMEOUT_DEFAULT_SEC` / `MCP_DEBUG`），沿用现有 `case_sensitive=False, extra="ignore"` 语义。
- **不破坏 Plan A**：`agent_lg.mcp.__all__` 追加 `McpManager` 后**顺序稳定**（不改变 Plan A 9 个符号的相对位置）；`McpClient.connect` 里加 Roots handler 注册是**唯一**允许修改 Plan A 代码的地方，改动 ≤10 行 + 1 test。
- **Plan A 遗留 Minor findings** 由 Plan B 相关 task 顺手清理（每条 finding 在对应 task 里显式说明）：`lifecycle.py:84,86 deprecation`、`lifecycle.py:85 timeout=0 早退`、`lifecycle.py:49 AccessDenied`、`config.py:106 dict 注解`、`test_adapter.py:130 test 侧 Any`、`transport.py env {} → None`。

---

## Task 列表总览

按里程碑分 3 段共 14 个 task。每个 task 是一次 review 单元。

**段 1 —— Plan A 尾巴清扫 + Manager**（Task 0-4）：
| # | Task | Milestone |
|---|------|-----------|
| 0 | Plan A Minor findings 顺手清 + Roots handler 装配 + reconnect 装到 client | Plan A 收尾就位,Plan B 施工不背历史债 |
| 1 | `mcp/manager.py` — McpManager 骨架（构造 + start/stop 并行） | 单元测能起假 client,并行 connect 语义正确 |
| 2 | McpManager — list_tools / list_servers | 聚合 tool 列表 + 快照列表就位 |
| 3 | McpManager — disable / enable / reload | 运行时开关 + 单 server 重启 |
| 4 | McpManager — tail_logs + progress_cb 事件 | 日志尾读 + banner 数据管道就位 |

**段 2 —— 工具装配层接入**（Task 5-6）：
| # | Task | Milestone |
|---|------|-----------|
| 5 | `tools/mcp_source.py` — McpSource + get_tool_timeout | ToolSource 契约实现,per-server timeout 可查 |
| 6 | `tools/assembly.py` 改造 — 分组 wrap timeout | 内置 + RAG 一批,MCP 逐个 per-server |

**段 3 —— CLI + UI**（Task 7-13）：
| # | Task | Milestone |
|---|------|-----------|
| 7 | `Settings` 新增 3 字段 + `.env.example` 更新 | 配置层就位 |
| 8 | `cli/main.py` — argparse flag（--no-mcp / --mcp-config / --mcp-debug） | 入口层参数就位 |
| 9 | `cli/repl.py` + `cli/oneshot.py` — McpManager 起停接入 | 生命周期挂上主流程 |
| 10 | REPL banner — Rich Live 逐 server tick | 启动可见状态 |
| 11 | `cli/slash_mcp.py` — /mcp 系列命令 | REPL 内可控 |
| 12 | `cli/render.py` — MCP tool call 摘要 + [MCP] 前缀展示 | tool 面板走 MCP 分支 |
| 13 | Plan B 端到端手测 + `mcp/__init__.py` 追加 McpManager | Plan B 收口 |

14 个 task。**Plan B 完工态**：`uv run agent-lg` 启动能看到 MCP banner；REPL 里 LLM 能调 `mcp__<server>__<tool>`；`/mcp` 能列 server；`/mcp reload github` 能单独重启；`--no-mcp` 逃生舱；`--mcp-debug` 展开台面 traceback。集成测试 + 文档留给 Plan C。

---

## File Map

**新建**：

```
src/agent_lg/mcp/
    manager.py            # McpManager: 聚合多 McpClient,并行 start/stop,reload/disable/enable,tail_logs

src/agent_lg/tools/
    mcp_source.py         # McpSource: ToolSource 契约实现;从 McpManager 拿 tool 列表 + per-server timeout 查询

src/agent_lg/cli/
    slash_mcp.py          # /mcp / reload / enable / disable / logs slash 命令(注册进 slash.py 的 _COMMANDS)
    banner.py             # print_mcp_banner: 用 rich.live.Live 逐 server tick;REPL 启动阶段调一次

tests/unit/mcp/
    test_manager.py       # McpManager: 假 client 装配 / 并行 / 单点失败不阻断 / disable/enable/reload / tail_logs

tests/unit/tools/
    test_mcp_source.py    # McpSource: 有 manager / 无 manager / get_tool_timeout 三档

tests/unit/cli/
    test_slash_mcp.py     # /mcp 各子命令语义
    test_banner.py        # banner 输出格式(不真起 Live,断言 rich 输出字符串包含预期字段)
```

**修改**：

- `src/agent_lg/mcp/client.py` (Task 0) — `connect()` 里注册 Roots handler 返回 `[file://{cwd}]`;`connect()` 里嵌入 `reconnect_with_backoff` 装配(remote transport 首连失败走 backoff 3 次)。
- `src/agent_lg/mcp/lifecycle.py` (Task 0) — 3 处 Plan A Minor findings 清理。
- `src/agent_lg/mcp/config.py` (Task 0) — `_expand_env_in_config_dict` 用具体类型注解替代裸 `dict`。
- `src/agent_lg/mcp/transport.py` (Task 0) — `dict(config.env) or None` 决策显式化(改成明确的 `env if config.env else None`,再加行注释)。
- `src/agent_lg/mcp/__init__.py` (Task 13) — 追加 `McpManager` 到 `__all__`。
- `tests/unit/mcp/test_adapter.py` (Task 0) — `call_recorder._fn` 的 `dict[str, Any]` 改成 `dict[str, object]`。
- `tests/unit/mcp/test_client.py` (Task 0) — 加 Roots handler 注册测 + reconnect 装配测。
- `src/agent_lg/tools/assembly.py` (Task 6) — 分组 wrap timeout 改造,`assemble_tools` 签名加 `mcp_manager: McpManager | None = None`。
- `src/agent_lg/config/settings.py` (Task 7) — 追加 `mcp_enabled` / `mcp_timeout_default_sec` / `mcp_debug`。
- `.env.example` (Task 7) — 追加 MCP 段。
- `src/agent_lg/cli/main.py` (Task 8) — argparse 加 3 个 flag。
- `src/agent_lg/cli/repl.py` (Task 9-10) — `Repl.__init__` 收 `mcp_manager` 可空参数;`Repl.run` 启动 banner + `manager.start`;退出路径 `manager.stop`;`run_repl` 顶层 try/finally 保 stop。
- `src/agent_lg/cli/oneshot.py` (Task 9) — 同上,try/finally 保 stop。
- `src/agent_lg/cli/slash.py` (Task 11) — 在文件末尾 `import agent_lg.cli.slash_mcp  # noqa: F401` 触发 slash_mcp 里的 `@_register` 副作用。
- `src/agent_lg/cli/render.py` (Task 12) — `_format_tool_call_summary` 增加 MCP 分支;`_render_mcp_generic` fallback 摘要。

**Plan B 不动**：`graphs/` / `runtime/` / `transcript/` / `compaction/` / `context/` / `llm/` / `prompts/`(核心链路零改动契约不变)。

---

### Task 0: Plan A 尾巴清扫 + Roots handler 装配 + reconnect 装配

一个 task 把 Plan A 的 7 个 Minor findings + 2 个明确延期的装配项一次收干净,避免后续 task 反复碰 mcp/ 底层。**这是本 Plan B 里唯一允许改 Plan A 交付代码的 task**;后续 task 不再 modify `mcp/{client,lifecycle,config,transport,adapter}.py`。

**Files:**
- Modify: `src/agent_lg/mcp/lifecycle.py` — 3 处 Minor + 1 处 AccessDenied 兜底
- Modify: `src/agent_lg/mcp/config.py` — `_expand_env_in_config_dict` 类型注解精细化
- Modify: `src/agent_lg/mcp/transport.py` — env `{}` → None 决策注释显式化
- Modify: `src/agent_lg/mcp/client.py` — 加 Roots handler + reconnect 装配 + disconnect 后 status 语义化
- Modify: `tests/unit/mcp/test_adapter.py` — 1 处 test 侧 `Any` → `object`
- Modify: `tests/unit/mcp/test_client.py` — 追加 Roots handler + reconnect 装配测试

**Interfaces:**
- Consumes: 现有所有 mcp/ 模块 + Plan A `reconnect_with_backoff`
- Produces: 无新公开 API;client 内部装配变化不影响 `McpClient` 公共签名

- [ ] **Step 1: `lifecycle.py` 三处 Minor 清理**

打开 `src/agent_lg/mcp/lifecycle.py`,做三处 edit:

1. **Line 84 & 86** — `asyncio.get_event_loop().time()` → `asyncio.get_running_loop().time()`:

```python
# 替换前(line 84):
    deadline = asyncio.get_event_loop().time() + (timeout_ms / 1000.0)
# 替换后:
    deadline = asyncio.get_running_loop().time() + (timeout_ms / 1000.0)

# 替换前(line 86):
    while asyncio.get_event_loop().time() < deadline:
# 替换后:
    while asyncio.get_running_loop().time() < deadline:
```

2. **Line 85** — `_wait_until_gone(timeout_ms=0)` 早退:

```python
# 在 _wait_until_gone 开头加零特判:
async def _wait_until_gone(pids: list[int], timeout_ms: int) -> list[int]:
    """轮询 pid 是否消失,最多等 timeout_ms。返回仍存活的 pid 列表。

    timeout_ms=0 → 只做一次同步 alive 判定,不 sleep,不进入 loop。
    """
    if timeout_ms <= 0:
        return [pid for pid in pids if _is_alive(pid)]
    deadline = asyncio.get_running_loop().time() + (timeout_ms / 1000.0)
    ...
```

3. **Line 49 附近** — `_is_alive` 捕 `AccessDenied`:

```python
def _is_alive(pid: int) -> bool:
    """psutil.pid_exists 对 zombie 返 True,加 status 过滤。

    对 AccessDenied(某些 OS 硬化配置下查系统进程 status 会拒绝)
    保守当作 alive 处理:signal ladder 还是会尝试 send,失败自然进
    _send_signal 的 PermissionError 分支被吞。
    """
    try:
        p = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return False
    try:
        return p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True   # 无法确定 → 保守认为活着
```

- [ ] **Step 2: 跑 lifecycle 现有测试验证**

```bash
uv run pytest tests/unit/mcp/test_lifecycle.py -v
```

Expected: 5 passed(与 Plan A Task 7 相同基线)。

- [ ] **Step 3: `config.py` 类型注解精细化**

打开 `src/agent_lg/mcp/config.py`,把 `_expand_env_in_config_dict` 签名从裸 `dict` 改成 union:

```python
# 替换前:
def _expand_env_in_config_dict(cfg_dict: dict, source_desc: str) -> dict:
    """递归对 cfg_dict 里所有 str value 走 expand_env_vars。

    不修改原 dict;返回新 dict。dict/list 深度递归,其他类型原样保留。
    """
    def _recurse(node):  # type: ignore[no-untyped-def]
        ...

# 替换后:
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
```

`# type: ignore[arg-type]` 是因为 mypy 对递归 union 类型缩窄不完美,不是设计缺陷。

- [ ] **Step 4: `transport.py` env 决策注释**

打开 `src/agent_lg/mcp/transport.py`,把 stdio 分支的 env 语义显式:

```python
# 替换前:
if isinstance(config, StdioServerConfig):
    params = StdioServerParameters(
        command=config.command,
        args=list(config.args),
        env=dict(config.env) or None,  # SDK 期望 None 表示继承,{} 表示清空
    )

# 替换后:
if isinstance(config, StdioServerConfig):
    # env 语义(SDK StdioServerParameters):
    #   None  → 继承 agent-lg 父进程环境(默认,大多数 npx wrapper 需要 PATH)
    #   {}    → 空环境(几乎没人这样用)
    #   dict  → 显式指定 env(覆盖父进程环境)
    # 我们用户配置里省略 env 就是希望继承(pydantic default_factory=dict → {}),
    # 所以把 {} 视同 None。真要清空环境请显式配 env={} + 走 SDK API,当前
    # 无 UI 路径能构造这种输入。
    resolved_env = dict(config.env) if config.env else None
    params = StdioServerParameters(
        command=config.command,
        args=list(config.args),
        env=resolved_env,
    )
    return stdio_client(params)
```

- [ ] **Step 5: `test_adapter.py` test 侧 Any 清理**

打开 `tests/unit/mcp/test_adapter.py`,找到 `call_recorder` fixture(约 line 20-30 附近),把:

```python
async def _fn(tool_name: str, args: dict[str, Any]) -> str:
```

改成:

```python
async def _fn(tool_name: str, args: dict[str, object]) -> str:
```

并把顶部 `from typing import Any` 如果只此一处引用则删除。

- [ ] **Step 6: 跑 config + transport + adapter 测试**

```bash
uv run pytest tests/unit/mcp/test_config.py tests/unit/mcp/test_transport.py tests/unit/mcp/test_adapter.py -v
```

Expected: 26 + 4 + 10 = 40 tests passed(与 Plan A 基线相同)。

- [ ] **Step 7: 写 Roots handler + reconnect 装配的失败测试**

打开 `tests/unit/mcp/test_client.py`,末尾追加:

```python
# ---------- Roots handler 装配(Plan B Task 0) ----------

async def test_client_connect_registers_roots_handler(make_mcp_tool) -> None:
    """connect() 应向 session 注册 roots/list handler,返回 [file://<cwd>]。

    验证方式:FakeSession 记录 register_capability_handler 或对应 API 的调用。
    实际 SDK API 名可能是 session.set_notification_handler / add_capability_handler
    /等 —— implementer 需要根据装的 mcp SDK 版本确定正确 API。
    """
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from agent_lg.mcp.config import StdioServerConfig

    session = FakeSession(tools=[make_mcp_tool()])
    cm = FakeTransportCM()
    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: cm,
        session_factory=lambda *a, **kw: session,
    )
    await client.connect()

    # FakeSession 需要新增 registered_roots 属性,在 register_* API 被调时记录
    assert getattr(session, "registered_roots", None) is not None, (
        "connect() 应向 session 注册 roots handler"
    )
    roots = session.registered_roots  # list[str],file:// URI 格式
    assert len(roots) == 1
    assert roots[0].startswith("file://")
    # cwd 是当前工作目录;测试环境下不预设具体值,只验格式
    await client.disconnect()


async def test_client_connect_remote_uses_reconnect_backoff(make_mcp_tool) -> None:
    """Remote transport(http)首连失败时应走 reconnect_with_backoff 3 次重试。

    fake transport factory 返回一个 CM,第 1/2 次 __aenter__ 抛
    ConnectionError,第 3 次成功。验证 client.status 最终 connected。
    """
    from tests.unit.mcp.conftest import FakeSession
    from agent_lg.mcp.config import HttpServerConfig

    attempt = {"n": 0}

    class FlakyCM:
        async def __aenter__(self):
            attempt["n"] += 1
            if attempt["n"] <= 2:
                raise ConnectionError(f"flaky attempt {attempt['n']}")
            return ("r", "w")

        async def __aexit__(self, *exc):
            return False

    cfg = HttpServerConfig(url="https://x.example/mcp")
    fake_cm = FlakyCM()
    fake_session = FakeSession(tools=[make_mcp_tool()])

    async def _no_sleep(_sec: float) -> None:
        return None

    client = McpClient(
        name="remote",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: fake_cm,
        session_factory=lambda *a, **kw: fake_session,
        reconnect_sleep_fn=_no_sleep,   # 测试注入,跳过真 sleep
    )
    await client.connect()
    assert client.status is McpServerStatus.connected
    assert attempt["n"] == 3, f"应重试到第 3 次成功,实际 {attempt['n']}"
    await client.disconnect()


async def test_client_stdio_transport_no_reconnect(make_mcp_tool) -> None:
    """stdio transport 首连失败 → 直接 failed,不走 backoff。"""
    from agent_lg.mcp.config import StdioServerConfig

    attempt = {"n": 0}

    class DeadCM:
        async def __aenter__(self):
            attempt["n"] += 1
            raise FileNotFoundError("no such command")

        async def __aexit__(self, *exc):
            return False

    cfg = StdioServerConfig(command="does-not-exist")

    async def _no_sleep(_sec: float) -> None:
        return None

    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: DeadCM(),
        session_factory=lambda *a, **kw: None,
        reconnect_sleep_fn=_no_sleep,
    )
    await client.connect()
    assert client.status is McpServerStatus.failed
    assert attempt["n"] == 1, f"stdio 不应重试,实际尝试 {attempt['n']} 次"
    await client.disconnect()


async def test_client_disconnect_sets_status_disabled(make_mcp_tool) -> None:
    """clean disconnect 后 status 应语义化为 disabled(Plan A 遗留 —— 之前保 last-known)。

    这样 /mcp list 能区分\"运行时被 disable\"和\"用户没配\"。
    Manager 层的 disable() 也走这个路径,状态语义统一。
    """
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from agent_lg.mcp.config import StdioServerConfig

    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: FakeTransportCM(),
        session_factory=lambda *a, **kw: FakeSession(tools=[make_mcp_tool()]),
    )
    await client.connect()
    assert client.status is McpServerStatus.connected
    await client.disconnect()
    assert client.status is McpServerStatus.disabled, (
        f"disconnect 后 status 应为 disabled,实际 {client.status}"
    )
```

- [ ] **Step 8: 扩 conftest.py 的 FakeSession**

打开 `tests/unit/mcp/conftest.py`,给 `FakeSession` 加 Roots handler 记录能力。定位到 `FakeSession.__init__` 方法,追加:

```python
class FakeSession:
    def __init__(self, tools=None, tool_result=None):
        self._tools = tools or []
        self._tool_result = tool_result
        self.initialized = False
        self.calls: list[tuple[str, dict]] = []
        # Plan B Task 0: Roots handler 注册记录。McpClient.connect 里
        # 应向 session 注册一个 handler 让 server 能问 roots/list。
        # 具体 SDK API 名依赖版本;这里只关心\"handler 里返 [file://<cwd>]\"
        # 这一副作用被观测到。
        self.registered_roots: list[str] | None = None

    # ... 其他方法不变 ...
```

再加一个 helper 方法(实现方按 SDK 实际 API 选一种适配):

```python
    def set_roots_handler(self, handler):
        """SDK: session.set_roots_handler(async_callable) 或类似 API。

        FakeSession 保 handler 引用,并立刻同步跑一次拿到 roots URI 存到
        registered_roots,让测试能断言。
        """
        import asyncio
        # handler 可能 sync 也可能 async;各版本 SDK 不同
        result = handler() if not asyncio.iscoroutinefunction(handler) else asyncio.run(handler())
        # 期望 result 是 list[Root]-like,每个有 .uri 属性;也接受 list[str]
        self.registered_roots = [
            getattr(r, "uri", r) if not isinstance(r, str) else r
            for r in result
        ]
```

Implementer 需要根据 `uv run python -c "from mcp import ClientSession; print(dir(ClientSession))"` 确定实际 API 名,并调整。

- [ ] **Step 9: 跑测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_client.py -v
```

Expected: 4 new tests FAIL(未实现 Roots handler 注册和 reconnect 装配)。

- [ ] **Step 10: 实现 Roots handler + reconnect 装配 + disabled status**

打开 `src/agent_lg/mcp/client.py`,做以下修改:

**(a) `__init__` 加 `reconnect_sleep_fn` 参数**(测试注入用):

```python
def __init__(
    self,
    name: str,
    config: McpServerConfig,
    timeout_default: int,
    *,
    session_factory: Callable[..., Any] | None = None,
    transport_factory:
        Callable[[McpServerConfig], AbstractAsyncContextManager] | None = None,
    reconnect_sleep_fn: Callable[[float], Awaitable[None]] | None = None,
) -> None:
    ...
    # 保存 sleep 注入,None 表示走默认 asyncio.sleep(见 connect 里)
    self._reconnect_sleep_fn = reconnect_sleep_fn
```

**(b) 从 `agent_lg.mcp.reconnect` import `reconnect_with_backoff`**:

```python
from agent_lg.mcp.reconnect import reconnect_with_backoff
```

**(c) 改造 `connect()` 装 backoff + Roots handler + 语义化 disconnect status**:

先把当前 `connect()` 方法整体抽出一个内部 `_try_connect_once() -> None` 助手,让 backoff 能反复调它:

```python
async def _try_connect_once(self) -> None:
    """单次连接尝试。成功 → 设置 _stack / _session / _tools / 状态;
    失败抛异常给 caller(可能是 reconnect_with_backoff)。

    此方法不做异常吞咽:异常向上冒泡,由 connect() 判定重试或标 failed。
    """
    stack = AsyncExitStack()
    try:
        transport_cm = self._transport_factory(self._config)
        streams = await stack.enter_async_context(transport_cm)
        read_stream = streams[0]
        write_stream = streams[1]

        session = self._session_factory(read_stream, write_stream)
        self._session = await stack.enter_async_context(session)

        # Plan B Task 0: 注册 Roots handler,告诉 server \"agent 的 workspace\"。
        # 免费的安全边界:filesystem-like server 会用它作 sandbox 白名单。
        await self._register_roots_handler(self._session)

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
    except Exception:
        # 尽力清理已入栈的 CM,把异常向上抛
        try:
            await stack.aclose()
        except Exception:
            pass
        raise


async def _register_roots_handler(self, session: Any) -> None:
    """向 session 注册 roots/list handler,返回 [file://<cwd>]。

    SDK API 名依赖版本(可能是 session.set_roots_handler /
    add_capability_handler / register_notification_handler 等)。
    Implementer 查 `dir(ClientSession)` 确认。
    """
    from pathlib import Path

    cwd_uri = f"file://{Path.cwd()}"

    async def _roots_handler():
        # 返回 SDK 期望的 Root 列表结构;版本兼容处理见实现步骤
        return [cwd_uri]   # 或需要包成 SDK Root 类型

    # 使用装的 SDK 的实际 API 名。若 SDK 不支持,可 log warning 后跳过
    # (server 端会 fallback,与 Plan A 手测观察一致)。
    if hasattr(session, "set_roots_handler"):
        session.set_roots_handler(_roots_handler)
    elif hasattr(session, "register_roots_handler"):
        session.register_roots_handler(_roots_handler)
    else:
        _logger.debug(
            "mcp server %r: session doesn't support roots handler API",
            self._name,
        )
```

然后重写 `connect()` 用 backoff 包 `_try_connect_once`:

```python
async def connect(self) -> None:
    """建立连接、initialize、拉 tool 列表。

    - reconnect-safety 守护(Plan A Task 10):如已有 _stack,先 disconnect 排空
    - stdio: 单次尝试,失败即 failed(子进程死了重连意义不大)
    - remote(http/sse): reconnect_with_backoff 3 次(1s/2s/4s)
    - 所有异常 → 记 failed + error,不 raise(caller 是 Manager,
      它遍历所有 client 时不该被单个失败打断)
    """
    if self._stack is not None:
        # 重连路径:排空旧 stack 再建新
        await self.disconnect()

    is_remote = isinstance(self._config, (HttpServerConfig, SseServerConfig))

    if is_remote:
        sleep_fn = self._reconnect_sleep_fn or asyncio.sleep
        ok = await reconnect_with_backoff(
            self._try_connect_once,
            delays_sec=[1.0, 2.0, 4.0],
            sleep_fn=sleep_fn,
        )
        if not ok:
            # backoff 已用尽,已在 warning 日志里报过每次失败
            self._status = McpServerStatus.failed
            self._error = "connection failed after retries"
            self._tools = []
            self._session = None
            self._stack = None
            _logger.warning(
                "mcp server %r failed to connect after backoff", self._name,
            )
            return
    else:
        # stdio: 单次尝试
        try:
            await self._try_connect_once()
        except Exception as exc:
            self._status = McpServerStatus.failed
            self._error = str(exc)
            self._tools = []
            self._session = None
            self._stack = None
            _logger.warning(
                "mcp server %r failed to connect: %s", self._name, exc,
            )
            return

    _logger.info(
        "mcp server %r connected with %d tools",
        self._name, len(self._tools),
    )
```

**(d) `disconnect()` 结束时把 status 从"保留 last-known"改成 `disabled`**:

```python
async def disconnect(self) -> None:
    """关闭 session + transport。

    - 未连接 → no-op
    - 关闭后 status 显式设 disabled(Plan B Task 0 遗留清理):
      让 Manager 层能区分\"运行时被 disable\"vs\"failed\"vs\"从未 connect\"。
      failed 状态由 connect() 分支自己维护,不被 disconnect 覆盖。
    """
    if self._stack is None:
        # 但仍可能是 failed 状态(connect 失败后调 disconnect 是合法的)
        return
    try:
        await self._stack.aclose()
    except Exception as exc:
        _logger.warning(
            "mcp server %r disconnect error: %s", self._name, exc,
        )
    finally:
        self._stack = None
        self._session = None
        self._tools = []
        # 只在从 connected 走到关闭的路径上覆盖 status;
        # failed 状态由 connect() 自身设置,不动。
        if self._status is McpServerStatus.connected:
            self._status = McpServerStatus.disabled
```

**(e) 修 import 段**:

```python
from typing import Any, Awaitable, Callable    # 加 Awaitable

from agent_lg.mcp.config import (
    HttpServerConfig,
    McpServerConfig,
    SseServerConfig,
)
```

- [ ] **Step 11: 跑 client 测试确认通过**

```bash
uv run pytest tests/unit/mcp/test_client.py -v
```

Expected: 原 12 tests + 4 new tests = 16 passed。若 `test_client_connect_registers_roots_handler` 报"没 set_roots_handler 或 register_roots_handler 属性",查 SDK 实际 API:

```bash
uv run python -c "from mcp import ClientSession; print([n for n in dir(ClientSession) if 'root' in n.lower() or 'handler' in n.lower()])"
```

按实际 API 调整 `_register_roots_handler` 里的 `hasattr` 分支。若 SDK 完全不暴露 Roots handler(某些老版本),`_register_roots_handler` 走 `_logger.debug` 分支,测试改成断言 `session.registered_roots is None` 且 `_logger.debug` 被调 —— 这时 spec §关键设计决策 里 Roots 就退化为 "Best-effort" 而不是 "有装配"。**判定阈值**:SDK 版本 ≥ 1.0 应该都支持某种 Roots handler API,若真的不支持,以 spec §"Non-goals"里 Resources / Prompts 的\"架构留位置\"标准处理。

- [ ] **Step 12: 跑全项目回归**

```bash
uv run pytest -q
```

Expected: 全绿。Plan A 基线 877 + Task 0 新增 4 test = 881(允许 ±3 因 disabled 语义化调整既有测试断言;若某测试假设\"disconnect 后 status 保 connected\",需改成 `is McpServerStatus.disabled`)。

- [ ] **Step 13: 提交**

```bash
git add -A
git commit -m "chore(mcp): Plan A minor cleanup + Roots handler + remote reconnect backoff + disconnect→disabled"
```

---

### Task 1: `mcp/manager.py` — McpManager 骨架（构造 + start/stop 并行）

McpManager 是 Plan B 对外唯一 API。本 task 只做 constructor + start(configs → clients 并行 connect) + stop(并行 disconnect);list_tools / list_servers / reload / disable / enable / tail_logs 留后续 task。

**Files:**
- Modify: `src/agent_lg/mcp/manager.py`(替换占位)
- Test: `tests/unit/mcp/test_manager.py`(new)

**Interfaces:**
- Consumes: `agent_lg.mcp.McpClient`、`agent_lg.mcp.config.load_mcp_config`、`agent_lg.mcp.McpServerConfig`、`agent_lg.config.settings.Settings`
- Produces:
  - `class McpManager`:
    - `__init__(self, settings: Settings, cli_config_path: Path | None = None) -> None`
    - `async def start(self, progress_cb: Callable[[str, str, dict], None] | None = None) -> None`
      - `progress_cb(event_type, server_name, payload)` 其中 event_type ∈ {"start", "connected", "failed"};payload 是 dict(tool_count / error 等字段)
      - 并行调所有 enabled 且不在 `_disabled` 集合的 client 的 `connect()`;单点失败不阻断其他
    - `async def stop(self) -> None` — 并行 disconnect,graceful=True
    - `def servers(self) -> dict[str, McpClient]` — 只读访问器(测试用),不进 __all__

- [ ] **Step 1: 写失败测试**

Create `tests/unit/mcp/test_manager.py`:

```python
"""McpManager: 构造 + start(并行 connect) + stop(并行 disconnect)。

list_tools / list_servers / disable / enable / reload / tail_logs 见后续 task。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.config.settings import Settings
from agent_lg.mcp.manager import McpManager


def _fake_settings() -> Settings:
    """构造一个绕过 LLM_API_KEY 必填的 Settings。测试用。"""
    import os
    os.environ.setdefault("LLM_API_KEY", "test-key")
    return Settings()  # type: ignore[call-arg]


class TrackingClient:
    """替代 McpClient,记录 connect/disconnect 调用次序 + 可预设失败。"""

    def __init__(self, name: str, should_fail: bool = False) -> None:
        self.name = name
        self.should_fail = should_fail
        self.connected = False
        self.disconnected = False
        self.connect_order: int | None = None

    async def connect(self):
        if self.should_fail:
            raise ConnectionError(f"{self.name} refused")
        self.connected = True

    async def disconnect(self):
        self.disconnected = True

    @property
    def status(self):
        from agent_lg.mcp.types import McpServerStatus
        if self.should_fail:
            return McpServerStatus.failed
        return McpServerStatus.connected if self.connected else McpServerStatus.connecting


async def test_manager_start_stop_empty_config(monkeypatch, tmp_path):
    """空配置 → start/stop 是 no-op,不抛。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    manager = McpManager(settings=_fake_settings())
    await manager.start()
    assert manager.servers() == {}
    await manager.stop()


async def test_manager_start_connects_all_enabled(monkeypatch, tmp_path):
    """3 个 enabled server → 全部并行 connect;记录调用。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
            "c": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    created: list[TrackingClient] = []

    def _fake_client_factory(name, config, timeout_default, **kw):
        c = TrackingClient(name)
        created.append(c)
        return c

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_fake_client_factory,
    )
    await manager.start()

    servers = manager.servers()
    assert set(servers.keys()) == {"a", "b", "c"}
    assert all(c.connected for c in created), (
        "所有 client 都应 connect"
    )
    await manager.stop()
    assert all(c.disconnected for c in created)


async def test_manager_start_single_failure_isolated(monkeypatch, tmp_path):
    """一个 server 连接失败,其他应正常 connect。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "ok": {"type": "stdio", "command": "npx"},
            "bad": {"type": "stdio", "command": "no-such-cmd"},
        }
    }), encoding="utf-8")

    created: dict[str, TrackingClient] = {}

    def _fake_factory(name, config, timeout_default, **kw):
        c = TrackingClient(name, should_fail=(name == "bad"))
        created[name] = c
        return c

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_fake_factory,
    )
    # start 不应抛,单点失败被 client 内部吞
    await manager.start()

    # 但 TrackingClient.connect 直接 raise;真实 McpClient 会吞 exc + 标 failed
    # 所以这个测的语义是:manager 用 gather(return_exceptions=True) 
    # 或类似模式,不让单个 raise 冒到 start()。
    # ok 应 connected,bad 应 failed
    assert created["ok"].connected
    assert not created["bad"].connected  # raise 之后没 set connected
    await manager.stop()


async def test_manager_progress_cb_receives_events(monkeypatch, tmp_path):
    """progress_cb 应被调 3 类事件:start / connected / failed。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    def _fake_factory(name, config, timeout_default, **kw):
        return TrackingClient(name)

    events: list[tuple[str, str, dict]] = []

    def _cb(ev_type: str, server_name: str, payload: dict) -> None:
        events.append((ev_type, server_name, payload))

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_fake_factory,
    )
    await manager.start(progress_cb=_cb)
    await manager.stop()

    ev_types = [ev[0] for ev in events]
    # 至少应 emit start 和 connected;顺序由并行决定,但两个都得在
    assert "start" in ev_types
    assert "connected" in ev_types


async def test_manager_disabled_flag_skips_connect(monkeypatch, tmp_path):
    """config 里 enabled=False 的 server → 不 connect,不进 servers()。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "yes": {"type": "stdio", "command": "npx", "enabled": True},
            "no": {"type": "stdio", "command": "npx", "enabled": False},
        }
    }), encoding="utf-8")

    def _fake_factory(name, config, timeout_default, **kw):
        return TrackingClient(name)

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_fake_factory,
    )
    await manager.start()
    assert set(manager.servers().keys()) == {"yes"}
    await manager.stop()
```

- [ ] **Step 2: 跑测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_manager.py -v
```

Expected: `ImportError: cannot import name 'McpManager'`。

- [ ] **Step 3: 实现 `mcp/manager.py` 骨架**

写入 `src/agent_lg/mcp/manager.py`:

```python
"""McpManager: 聚合多 McpClient,对外暴露单 API。

对内:遍历 load_mcp_config() 结果建 McpClient,并行 connect/disconnect。
对外:tools/mcp_source.py + cli/slash_mcp.py 唯一入口。

设计准则:
- 单个 server 连接失败不阻断其他(遵循 Plan A McpClient.connect 已做的
  \"不 raise 语义\";Manager 层 gather 用 return_exceptions=True 兜)。
- progress_cb 是同步回调,payload 用 dict 保持向前兼容(未来加字段不改
  签名)。
- client_factory 参数允许测试注入 TrackingClient;默认走真 McpClient。
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Callable, Protocol

from agent_lg.config.settings import Settings
from agent_lg.mcp.client import McpClient
from agent_lg.mcp.config import McpServerConfig, load_mcp_config

_logger = logging.getLogger(__name__)


# progress_cb 签名:(event_type, server_name, payload_dict)
# event_type ∈ {"start", "connected", "failed"}
# payload:
#   "start"     → {}
#   "connected" → {"tool_count": int}
#   "failed"    → {"error": str}
ProgressCallback = Callable[[str, str, dict[str, object]], None]


class _ClientFactory(Protocol):
    def __call__(
        self,
        name: str,
        config: McpServerConfig,
        timeout_default: int,
    ) -> McpClient:
        ...


def _default_client_factory(
    name: str,
    config: McpServerConfig,
    timeout_default: int,
) -> McpClient:
    return McpClient(name=name, config=config, timeout_default=timeout_default)


class McpManager:
    """聚合多个 McpClient,提供生命周期编排 + 状态查询 + 运行时开关。

    Task 1 交付:__init__ / start / stop / servers。
    Task 2+ 追加:list_tools / list_servers / reload / disable / enable / tail_logs。
    """

    def __init__(
        self,
        settings: Settings,
        cli_config_path: Path | None = None,
        *,
        client_factory: _ClientFactory | None = None,
    ) -> None:
        self._settings = settings
        self._config_path = cli_config_path
        self._client_factory = client_factory or _default_client_factory

        # 已建的 client 实例(含 enabled/disabled 状态由 client 自己维护;
        # config.enabled=False 的 server 不进这个 dict)
        self._clients: dict[str, McpClient] = {}
        # 运行时被 `/mcp disable` 的 server 名。这些 server 有 config 但不
        # 建 client;下次 reload 若还在集合里也跳过。用户重启进程后重置。
        self._disabled: set[str] = set()

    # ---------- read-only accessors ----------

    def servers(self) -> dict[str, McpClient]:
        """只读返回当前 client 字典的浅拷贝。给测试和 slash 命令用。"""
        return dict(self._clients)

    # ---------- lifecycle ----------

    async def start(self, progress_cb: ProgressCallback | None = None) -> None:
        """加载配置 + 并行连接所有 enabled 且未被运行时 disable 的 server。

        - 单个 server connect 失败:client 内部标 failed,不 raise。
          Manager 用 gather(return_exceptions=True) 双重兜底
          (若 TrackingClient 之类的 fake 直接 raise 也不会拖垮 start)。
        - progress_cb 每 server 触发 start/connected/failed 事件。
        """
        configs = load_mcp_config(self._config_path)

        tasks: list[asyncio.Task] = []
        for name, cfg in configs.items():
            # 顶层 enabled=False:直接跳过,连 client 都不建
            if not cfg.enabled:
                continue
            if name in self._disabled:
                continue

            client = self._client_factory(
                name,
                cfg,
                self._settings.mcp_timeout_default_sec,
            )
            self._clients[name] = client

            async def _connect_one(n=name, c=client):
                if progress_cb is not None:
                    progress_cb("start", n, {})
                try:
                    await c.connect()
                except Exception as exc:
                    # client.connect 本应吞 exc + 标 failed;这里是兜底
                    # (TrackingClient 之类 fake 可能没走那条路径)
                    _logger.warning(
                        "mcp manager: unexpected exc from %r.connect: %s",
                        n, exc,
                    )
                    if progress_cb is not None:
                        progress_cb("failed", n, {"error": str(exc)})
                    return

                # 用 status 判定 connected 还是 failed
                from agent_lg.mcp.types import McpServerStatus
                if c.status is McpServerStatus.connected:
                    if progress_cb is not None:
                        progress_cb(
                            "connected", n,
                            {"tool_count": len(c.list_tools())},
                        )
                else:
                    if progress_cb is not None:
                        progress_cb(
                            "failed", n,
                            {"error": getattr(c, "error", None) or "unknown"},
                        )

            tasks.append(asyncio.create_task(_connect_one()))

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def stop(self) -> None:
        """并行 disconnect 所有 client。graceful=True(不强杀,依赖 SDK 关子进程)。"""
        if not self._clients:
            return
        tasks = [
            asyncio.create_task(c.disconnect())
            for c in self._clients.values()
        ]
        await asyncio.gather(*tasks, return_exceptions=True)
```

- [ ] **Step 4: 跑测试确认通过**

```bash
uv run pytest tests/unit/mcp/test_manager.py -v
```

Expected: 5 passed。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/manager.py tests/unit/mcp/test_manager.py
git commit -m "feat(mcp): manager — parallel start/stop skeleton with progress_cb"
```

---

### Task 2: McpManager — list_tools / list_servers

追加两个只读聚合方法。tools 走 client.list_tools() 拼接;servers 快照走 client.status_snapshot()。

**Files:**
- Modify: `src/agent_lg/mcp/manager.py` — APPEND `list_tools` + `list_servers`
- Modify: `tests/unit/mcp/test_manager.py` — APPEND 3 个测试

**Interfaces:**
- Consumes: `McpClient.list_tools()` + `McpClient.status_snapshot()`(Plan A)
- Produces:
  - `def list_tools(self) -> list[BaseTool]` — 所有 connected server 的 tool 聚合
  - `def list_servers(self) -> list[ServerStateSnapshot]` — 所有已建 client 的 status snapshot(含 connecting/failed/disabled)

- [ ] **Step 1: 追加测试**

在 `tests/unit/mcp/test_manager.py` 末尾追加:

```python
# ---------- list_tools / list_servers ----------


async def test_manager_list_tools_aggregates_from_connected(monkeypatch, tmp_path):
    """list_tools() 聚合所有 client 的 tool 列表。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    from langchain_core.tools import StructuredTool

    def _mk_tool(name: str) -> StructuredTool:
        async def _run(**kw):
            return "ok"
        return StructuredTool.from_function(
            coroutine=_run, name=name, description="fake",
            args_schema={"type": "object", "properties": {}},
        )

    class TrackingClientWithTools(TrackingClient):
        def __init__(self, name, tool_names):
            super().__init__(name)
            self._tools = [_mk_tool(f"mcp__{name}__{tn}") for tn in tool_names]

        def list_tools(self):
            return list(self._tools) if self.connected else []

    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    def _factory(name, config, timeout_default, **kw):
        tools = ["read", "write"] if name == "a" else ["ping"]
        return TrackingClientWithTools(name, tools)

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_factory,
    )
    await manager.start()

    all_tools = manager.list_tools()
    names = sorted(t.name for t in all_tools)
    assert names == [
        "mcp__a__read", "mcp__a__write", "mcp__b__ping"
    ]
    await manager.stop()


async def test_manager_list_tools_skips_failed(monkeypatch, tmp_path):
    """failed server 的 tool 不应出现在 list_tools()。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    from langchain_core.tools import StructuredTool

    class ClientWithMaybeTools(TrackingClient):
        def __init__(self, name, should_fail):
            super().__init__(name, should_fail=should_fail)

        def list_tools(self):
            if not self.connected:
                return []
            async def _r(**kw): return "x"
            return [StructuredTool.from_function(
                coroutine=_r, name=f"mcp__{self.name}__t",
                description="fake",
                args_schema={"type": "object", "properties": {}},
            )]

    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "ok": {"type": "stdio", "command": "npx"},
            "bad": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    def _factory(name, config, timeout_default, **kw):
        return ClientWithMaybeTools(name, should_fail=(name == "bad"))

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    names = sorted(t.name for t in manager.list_tools())
    assert names == ["mcp__ok__t"]
    await manager.stop()


async def test_manager_list_servers_returns_snapshots(monkeypatch, tmp_path):
    """list_servers() 返回每个 client 的 ServerStateSnapshot。"""
    from datetime import datetime, timezone

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "srv": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    from agent_lg.mcp.types import (
        McpServerStatus, ServerStateSnapshot, TransportKind,
    )

    class SnapshotClient(TrackingClient):
        def list_tools(self):
            return []

        def status_snapshot(self) -> ServerStateSnapshot:
            return ServerStateSnapshot(
                name=self.name,
                kind=TransportKind.stdio,
                status=McpServerStatus.connected if self.connected else McpServerStatus.failed,
                tool_count=0,
                error=None,
                started_at=datetime.now(tz=timezone.utc) if self.connected else None,
            )

    def _factory(name, config, timeout_default, **kw):
        return SnapshotClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()

    snapshots = manager.list_servers()
    assert len(snapshots) == 1
    assert snapshots[0].name == "srv"
    assert snapshots[0].kind is TransportKind.stdio
    assert snapshots[0].status is McpServerStatus.connected
    await manager.stop()
```

- [ ] **Step 2: 跑测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_manager.py -v
```

Expected: 3 new tests FAIL(list_tools / list_servers 未实现)。

- [ ] **Step 3: 追加实现**

在 `src/agent_lg/mcp/manager.py` 类末尾追加:

```python
    def list_tools(self) -> list[BaseTool]:
        """所有 connected client 的 tool 聚合。

        - failed / connecting / disabled 状态的 client 走 list_tools() 返 [],
          所以自然被过滤(依赖 Plan A McpClient.list_tools 的\"未连接返空\"契约)。
        - 顺序:按 self._clients 的插入顺序(等价于 configs 的迭代顺序)。
        """
        out: list[BaseTool] = []
        for client in self._clients.values():
            out.extend(client.list_tools())
        return out

    def list_servers(self) -> list[ServerStateSnapshot]:
        """所有已建 client 的 status_snapshot。

        - 只覆盖 self._clients 里的 client。运行时被 disable 的
          (在 self._disabled 但没 client 实例的)不返回,因为它们没 client
          实例 —— slash 命令要展示这些的话另外拼。
        """
        return [client.status_snapshot() for client in self._clients.values()]
```

顶部 import 段追加:

```python
from langchain_core.tools import BaseTool

from agent_lg.mcp.types import ServerStateSnapshot
```

- [ ] **Step 4: 跑测试确认通过**

```bash
uv run pytest tests/unit/mcp/test_manager.py -v
```

Expected: 8 passed(5 from Task 1 + 3 new)。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/manager.py tests/unit/mcp/test_manager.py
git commit -m "feat(mcp): manager — list_tools / list_servers aggregation"
```

---

### Task 3: McpManager — disable / enable / reload

Runtime 控制:disable(下线单个 server + 关闭其 client) / enable(下轮 start 时才生效) / reload(整体或单个)。

**Files:**
- Modify: `src/agent_lg/mcp/manager.py` — APPEND 3 个方法
- Modify: `tests/unit/mcp/test_manager.py` — APPEND 5 个测试

**Interfaces:**
- Produces:
  - `async def disable(self, name: str) -> None` — 若 client 存在则 disconnect;加进 `_disabled` 集合;下次 start/reload 不再建
  - `async def enable(self, name: str) -> None` — 从 `_disabled` 移除;不主动 connect(用户显式 `/mcp reload <name>` 或整体 reload)
  - `async def reload(self, name: str | None = None) -> None` — None → stop + start;指定 name → 单独 disconnect + reconnect 该 server
- 幂等契约:disable 已 disabled 的 no-op;enable 未 disabled 的 no-op;reload 不存在的 name 抛 `McpError` 或 log warning(选一)

- [ ] **Step 1: 追加测试**

在 `tests/unit/mcp/test_manager.py` 末尾追加:

```python
# ---------- disable / enable / reload ----------


async def test_manager_disable_disconnects_and_marks(monkeypatch, tmp_path):
    """disable('a') 后:client 被 disconnect;_disabled 集合含 a;list_tools 少 a 的部分。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    created: dict[str, TrackingClient] = {}

    def _factory(name, config, timeout_default, **kw):
        c = TrackingClient(name)
        created[name] = c
        return c

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    assert created["a"].connected

    await manager.disable("a")
    assert created["a"].disconnected
    # 客户端字典里可能删除,也可能保留但标记 disabled 状态 —— 具体见实现;
    # 但对外 list_tools() 一定不再包括 a 的
    all_tools = manager.list_tools()
    assert all(not t.name.startswith("mcp__a__") for t in all_tools)

    await manager.stop()


async def test_manager_disable_idempotent(monkeypatch, tmp_path):
    """已经 disable 的再 disable 不抛。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {"a": {"type": "stdio", "command": "npx"}}
    }), encoding="utf-8")

    def _factory(name, config, timeout_default, **kw):
        return TrackingClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    await manager.disable("a")
    await manager.disable("a")  # 第二次 no-op,不抛
    await manager.stop()


async def test_manager_enable_removes_from_disabled(monkeypatch, tmp_path):
    """enable('a') 后 _disabled 不再含 a;但不自动重连(用户需显式 reload)。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {"a": {"type": "stdio", "command": "npx"}}
    }), encoding="utf-8")

    connect_count = 0

    class CountingClient(TrackingClient):
        async def connect(self):
            nonlocal connect_count
            connect_count += 1
            await super().connect()

    def _factory(name, config, timeout_default, **kw):
        return CountingClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    assert connect_count == 1

    await manager.disable("a")
    await manager.enable("a")
    # enable 不主动 connect
    assert connect_count == 1, "enable 不应触发新 connect"

    await manager.stop()


async def test_manager_reload_all_recycles(monkeypatch, tmp_path):
    """reload(None) 应 stop + start,所有 client 重建。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {"a": {"type": "stdio", "command": "npx"}}
    }), encoding="utf-8")

    factory_calls: list[str] = []

    def _factory(name, config, timeout_default, **kw):
        factory_calls.append(name)
        return TrackingClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    assert factory_calls == ["a"]

    await manager.reload()
    # reload 应重新建 client
    assert factory_calls == ["a", "a"], "reload 应重新走 factory"
    await manager.stop()


async def test_manager_reload_single_server(monkeypatch, tmp_path):
    """reload('a') 只重启 a,不动 b。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    factory_calls: list[str] = []

    def _factory(name, config, timeout_default, **kw):
        factory_calls.append(name)
        return TrackingClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    # start 建了 a + b
    assert factory_calls == ["a", "b"] or factory_calls == ["b", "a"]

    initial_a_calls = factory_calls.count("a")
    initial_b_calls = factory_calls.count("b")

    await manager.reload("a")
    # a 被重建,b 不变
    assert factory_calls.count("a") == initial_a_calls + 1
    assert factory_calls.count("b") == initial_b_calls

    await manager.stop()
```

- [ ] **Step 2: 跑测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_manager.py -v -k "disable or enable or reload"
```

Expected: 5 new tests FAIL。

- [ ] **Step 3: 实现三个方法**

在 `src/agent_lg/mcp/manager.py` 类末尾追加:

```python
    async def disable(self, name: str) -> None:
        """本 session 临时禁用 server。

        - 若 client 存在:disconnect + 从 _clients 移除
        - 加进 _disabled 集合,下次 start/reload 时跳过
        - 已 disabled → no-op(幂等)
        """
        if name in self._disabled and name not in self._clients:
            return  # 已经 disable 且没有 client 实例
        client = self._clients.pop(name, None)
        self._disabled.add(name)
        if client is not None:
            try:
                await client.disconnect()
            except Exception as exc:
                _logger.warning(
                    "mcp manager: disable %r disconnect error: %s", name, exc,
                )

    async def enable(self, name: str) -> None:
        """撤销 disable。不自动 connect —— 用户需显式 `/mcp reload <name>`
        或整体 reload。

        - 未 disabled → no-op
        """
        self._disabled.discard(name)

    async def reload(self, name: str | None = None) -> None:
        """重启 server。

        - name=None:全 stop + start(全部重建)
        - name 指定:disconnect 该 client + 从配置重新建 + connect
        - name 不存在于配置 → log warning + 无动作(不抛,避免 slash 命令
          难用)
        """
        if name is None:
            await self.stop()
            self._clients.clear()
            await self.start()
            return

        # 从配置重新加载(用户可能改了 .agent-lg/mcp.json)
        configs = load_mcp_config(self._config_path)
        if name not in configs:
            _logger.warning(
                "mcp manager: reload(%r) but not found in config", name,
            )
            return

        cfg = configs[name]
        if not cfg.enabled:
            _logger.warning(
                "mcp manager: reload(%r) but enabled=False in config", name,
            )
            return
        if name in self._disabled:
            _logger.warning(
                "mcp manager: reload(%r) but runtime-disabled; call enable first",
                name,
            )
            return

        # 老 client 拆掉
        old = self._clients.pop(name, None)
        if old is not None:
            try:
                await old.disconnect()
            except Exception as exc:
                _logger.warning(
                    "mcp manager: reload old client %r disconnect error: %s",
                    name, exc,
                )

        # 新 client 建 + connect
        new_client = self._client_factory(
            name, cfg, self._settings.mcp_timeout_default_sec,
        )
        self._clients[name] = new_client
        try:
            await new_client.connect()
        except Exception as exc:
            _logger.warning(
                "mcp manager: reload %r new connect error: %s", name, exc,
            )
```

- [ ] **Step 4: 跑测试确认通过**

```bash
uv run pytest tests/unit/mcp/test_manager.py -v
```

Expected: 13 passed(8 previous + 5 new)。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/manager.py tests/unit/mcp/test_manager.py
git commit -m "feat(mcp): manager — disable / enable / reload runtime control"
```

---

### Task 4: McpManager — tail_logs

给 `/mcp logs <name>` 命令用。走 Plan A 的 `StderrCollector.tail(n)`(如果 client 挂了 collector)或直接读文件(如果没挂)。

**背景**：Plan A 的 `McpClient` 目前**未装 `StderrCollector`** —— stderr 采集从来没接上过。Plan A 的 `StderrCollector` 是独立设施,client 层没调用。Plan B 决定在 `McpManager.tail_logs` 里**直接读文件**(`logs/mcp/<name>.log`),避免改 client 装配 —— 反正文件是 collector 写出去的,不必走 collector 实例的 `tail()`。

如果未来 Plan B/C 里补装 collector 到 client(比如手测发现文件从来没写),可以再切成走 collector.tail;当前直接读文件的语义更简单可测。

**Files:**
- Modify: `src/agent_lg/mcp/manager.py` — APPEND `tail_logs`
- Modify: `tests/unit/mcp/test_manager.py` — APPEND 3 个测试

**Interfaces:**
- Produces:
  - `def tail_logs(self, name: str, lines: int = 200) -> str` — 读 `logs/mcp/<name>.log` 最后 N 行;文件不存在 → 空串
- 实现用 Plan A 的 `_rotate` / `tail` 中相同的 `deque(maxlen=N)` 内存安全模式

- [ ] **Step 1: 追加测试**

在 `tests/unit/mcp/test_manager.py` 末尾追加:

```python
# ---------- tail_logs ----------


async def test_manager_tail_logs_reads_file(monkeypatch, tmp_path):
    """tail_logs 读 logs/mcp/<name>.log 最后 N 行。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    log_dir = tmp_path / "logs" / "mcp"
    log_dir.mkdir(parents=True)
    (log_dir / "fs.log").write_text(
        "\n".join(f"line {i}" for i in range(50)) + "\n",
        encoding="utf-8",
    )

    manager = McpManager(settings=_fake_settings())
    tail = manager.tail_logs("fs", lines=3)
    assert "line 47" in tail
    assert "line 48" in tail
    assert "line 49" in tail
    assert "line 46" not in tail


async def test_manager_tail_logs_missing_file_returns_empty(monkeypatch, tmp_path):
    """log 文件不存在 → 空串,不抛。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    manager = McpManager(settings=_fake_settings())
    assert manager.tail_logs("never-attached", lines=100) == ""


async def test_manager_tail_logs_respects_log_dir_setting(monkeypatch, tmp_path):
    """tail_logs 读的目录应跟随 settings.log_dir(不硬编 'logs/')。

    Settings.log_dir='custom-logs' → 读 <cwd>/custom-logs/mcp/<name>.log。
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOG_DIR", "custom-logs")
    monkeypatch.chdir(tmp_path)

    # 清 Settings 的 lru_cache(get_settings 有 @lru_cache;这里不用它就绕开了)
    log_dir = tmp_path / "custom-logs" / "mcp"
    log_dir.mkdir(parents=True)
    (log_dir / "srv.log").write_text("hello\n", encoding="utf-8")

    import os
    os.environ["LLM_API_KEY"] = "test"
    from agent_lg.config.settings import Settings
    settings = Settings()  # type: ignore[call-arg]
    assert settings.log_dir == "custom-logs"

    manager = McpManager(settings=settings)
    assert "hello" in manager.tail_logs("srv", lines=10)
```

- [ ] **Step 2: 跑测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_manager.py -v -k tail
```

Expected: 3 FAIL。

- [ ] **Step 3: 追加实现**

在 `src/agent_lg/mcp/manager.py` 类末尾追加:

```python
    def tail_logs(self, name: str, lines: int = 200) -> str:
        """读 <log_dir>/mcp/<name>.log 最后 N 行。文件不存在 → 空串。

        用 collections.deque(maxlen) 内存安全,不整个 slurp 大文件。
        跟 Plan A logs.StderrCollector.tail 用同一模式。
        """
        from collections import deque
        from pathlib import Path

        log_path = Path(self._settings.log_dir) / "mcp" / f"{name}.log"
        if not log_path.exists():
            return ""
        buf: deque[str] = deque(maxlen=lines)
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                buf.append(ln)
        return "".join(buf)
```

- [ ] **Step 4: 跑测试**

```bash
uv run pytest tests/unit/mcp/test_manager.py -v
```

Expected: 16 passed(13 previous + 3 new)。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/mcp/manager.py tests/unit/mcp/test_manager.py
git commit -m "feat(mcp): manager — tail_logs reads logs/mcp/<name>.log via deque"
```

---

### Task 5: `tools/mcp_source.py` — McpSource + get_tool_timeout

`ToolSource` Protocol 的第三个实现(除 `BuiltinSource` 和 `RagSource` 外)。薄壳:load() 走 manager.list_tools;get_tool_timeout(tool_name) 查该 tool 所属 server 的 timeout。

**Files:**
- Create: `src/agent_lg/tools/mcp_source.py`
- Test: `tests/unit/tools/test_mcp_source.py`(new)

**Interfaces:**
- Consumes: `agent_lg.mcp.McpManager`(仅顶层 import)
- Produces:
  - `class McpSource`:
    - `name = "mcp"`
    - `__init__(self, manager: McpManager | None)` — 可空(--no-mcp 时 None)
    - `async def load(self) -> list[BaseTool]` — None 或空 manager → 返 [];否则 manager.list_tools()
    - `def get_tool_timeout(self, tool_name: str, default: float) -> float` — 从 `mcp__<server>__<tool>` 前缀 parse server name,查 manager.servers()[server].config.timeout(None 走 default);tool_name 不含 mcp__ 前缀 → 返 default(防御)

- [ ] **Step 1: 建测试目录 + 写测试**

```bash
mkdir -p /Users/I605103/codes/agents/agents-langgraph/tests/unit/tools
touch /Users/I605103/codes/agents/agents-langgraph/tests/unit/tools/__init__.py
```

Create `tests/unit/tools/test_mcp_source.py`:

```python
"""McpSource: ToolSource 契约 + per-server timeout 查询。"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from langchain_core.tools import StructuredTool

from agent_lg.tools.mcp_source import McpSource


def _mk_tool(name: str) -> StructuredTool:
    async def _r(**kw): return "ok"
    return StructuredTool.from_function(
        coroutine=_r, name=name, description="fake",
        args_schema={"type": "object", "properties": {}},
    )


async def test_mcp_source_no_manager_returns_empty() -> None:
    """--no-mcp 场景:manager=None → load 返空。"""
    src = McpSource(manager=None)
    assert src.name == "mcp"
    assert await src.load() == []


async def test_mcp_source_with_manager_returns_tools() -> None:
    """有 manager → load 返 manager.list_tools()。"""
    manager = MagicMock()
    tools = [_mk_tool("mcp__fs__read"), _mk_tool("mcp__gh__issue")]
    manager.list_tools.return_value = tools

    src = McpSource(manager=manager)
    result = await src.load()
    assert result == tools


def test_get_tool_timeout_uses_per_server_override() -> None:
    """server config.timeout=120 → tool 拿 120。"""
    manager = MagicMock()
    fake_client = MagicMock()
    fake_client.config.timeout = 120
    manager.servers.return_value = {"fs": fake_client}

    src = McpSource(manager=manager)
    assert src.get_tool_timeout("mcp__fs__read_file", default=60) == 120.0


def test_get_tool_timeout_falls_back_to_default() -> None:
    """server config.timeout=None → tool 拿 default。"""
    manager = MagicMock()
    fake_client = MagicMock()
    fake_client.config.timeout = None
    manager.servers.return_value = {"fs": fake_client}

    src = McpSource(manager=manager)
    assert src.get_tool_timeout("mcp__fs__read_file", default=60) == 60.0


def test_get_tool_timeout_unknown_server_returns_default() -> None:
    """tool_name 里的 server 不在 manager.servers() → default。"""
    manager = MagicMock()
    manager.servers.return_value = {}

    src = McpSource(manager=manager)
    assert src.get_tool_timeout("mcp__ghost__t", default=60) == 60.0


def test_get_tool_timeout_non_mcp_name_returns_default() -> None:
    """tool_name 不以 mcp__ 开头 → 直接返 default(防御性)。"""
    manager = MagicMock()
    src = McpSource(manager=manager)
    assert src.get_tool_timeout("read_file", default=60) == 60.0
    assert src.get_tool_timeout("mcp__missing_only_one_underscore", default=60) == 60.0


def test_get_tool_timeout_when_manager_none() -> None:
    """manager=None → 直接返 default。"""
    src = McpSource(manager=None)
    assert src.get_tool_timeout("mcp__fs__read_file", default=60) == 60.0
```

- [ ] **Step 2: 跑测试确认失败**

```bash
uv run pytest tests/unit/tools/test_mcp_source.py -v
```

Expected: `ImportError`。

- [ ] **Step 3: 实现 `mcp_source.py`**

写入 `src/agent_lg/tools/mcp_source.py`:

```python
"""MCP 工具来源。ToolSource 契约的第三个实现(除 BuiltinSource / RagSource)。

设计准则(与 Plan A 的\"依赖方向\"契约对齐):
- 仅从 agent_lg.mcp 顶层 import(不戳 agent_lg.mcp.manager / client 内部)
- 双职责:
    load()                        —— ToolSource Protocol 契约
    get_tool_timeout(name, default) —— assemble_tools 层查 per-server timeout 用

为什么不把 timeout 直接挂在 tool 对象上(比如 BaseTool.metadata):这样耦合更浅
—— tool 对象保持原生,只在 assemble_tools 里由这个 source 提供 timeout 查询。
"""
from __future__ import annotations

from langchain_core.tools import BaseTool

from agent_lg.mcp import McpManager


class McpSource:
    """ToolSource 契约实现。manager=None 时是完全 no-op(--no-mcp 逃生舱场景)。"""

    name = "mcp"

    def __init__(self, manager: McpManager | None) -> None:
        self._manager = manager

    async def load(self) -> list[BaseTool]:
        """返回 manager 里所有 connected server 的 tool 聚合。None → []。"""
        if self._manager is None:
            return []
        return self._manager.list_tools()

    def get_tool_timeout(
        self, tool_name: str, default: float
    ) -> float:
        """查 tool 所属 server 的 timeout。

        - manager=None → default
        - tool_name 不以 `mcp__` 开头 → default(防御)
        - server 不在 manager.servers() → default(比如 tool 是旧快照,server 已 disable)
        - server.config.timeout=None → default
        - server.config.timeout=<int> → float(timeout)
        """
        if self._manager is None:
            return default
        if not tool_name.startswith("mcp__"):
            return default
        # tool_name = "mcp__<server>__<original>",按第 2 个 "__" 切
        # 注意:server_name 里 Plan A config 加载已过滤含 "__" 的,所以下面
        # split 后前两段是 ["mcp", server_name],第 3 段起是 original tool
        parts = tool_name.split("__", 2)
        if len(parts) < 3:
            return default
        server_name = parts[1]
        client = self._manager.servers().get(server_name)
        if client is None:
            return default
        per_server = client.config.timeout
        if per_server is None:
            return default
        return float(per_server)
```

- [ ] **Step 4: 跑测试**

```bash
uv run pytest tests/unit/tools/test_mcp_source.py -v
```

Expected: 7 passed。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/tools/mcp_source.py tests/unit/tools/test_mcp_source.py tests/unit/tools/__init__.py
git commit -m "feat(tools): McpSource + get_tool_timeout for per-server MCP timeout lookup"
```

---

### Task 6: `tools/assembly.py` 改造 — 分组 wrap timeout

`assemble_tools` 签名加 `mcp_manager: McpManager | None = None`。内置+RAG 一批走统一 timeout(现状);MCP tool 逐个 wrap 用 `McpSource.get_tool_timeout` 查 per-server timeout。

**Files:**
- Modify: `src/agent_lg/tools/assembly.py`
- Modify: `tests/unit/tools/test_assembly.py`(可能已存在;否则 create)

**Interfaces:**
- Consumes: `McpSource`(Task 5) + `McpManager`(Task 1-4) + Plan A 的 `wrap_tool` / `wrap_tools`
- Produces:
  - `async def assemble_tools(settings, mcp_manager: McpManager | None = None) -> tuple[list[BaseTool], ToolRegistry]`
  - 内部逻辑:
    1. registry 依次 register BuiltinSource / RagSource / McpSource(mcp_manager)
    2. 从 registry 收集 tools 时区分来源(BuiltinSource + RagSource 一组、McpSource 单独一组)
    3. 内置组 wrap_tools(list, timeout=settings.tool_timeout_default_sec) 走批处理
    4. MCP 组:遍历 tool,对每个 tool wrap_tool(t, timeout=mcp_source.get_tool_timeout(t.name, default=settings.mcp_timeout_default_sec))

- [ ] **Step 1: 看现状测试(如存在)**

```bash
ls tests/unit/tools/
```

若 `test_assembly.py` 已存在,读它:

```bash
cat tests/unit/tools/test_assembly.py
```

若不存在,在下面 Step 里直接新建。

- [ ] **Step 2: 写(或追加)失败测试**

若 `tests/unit/tools/test_assembly.py` 不存在,create it。若存在则追加。核心新测试:

```python
"""assemble_tools 分组 wrap timeout 语义。"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.tools import StructuredTool


def _fake_settings():
    """绕过 LLM_API_KEY 必填。"""
    os.environ.setdefault("LLM_API_KEY", "test")
    from agent_lg.config.settings import Settings
    return Settings()  # type: ignore[call-arg]


def _mk_tool(name: str) -> StructuredTool:
    async def _r(**kw): return "ok"
    return StructuredTool.from_function(
        coroutine=_r, name=name, description="fake",
        args_schema={"type": "object", "properties": {}},
    )


async def test_assemble_tools_without_mcp_manager_matches_baseline() -> None:
    """mcp_manager=None → 行为等同 Plan A 的 assemble_tools。"""
    from agent_lg.tools.assembly import assemble_tools

    tools, registry = await assemble_tools(_fake_settings(), mcp_manager=None)
    # 至少内置工具都在
    names = {t.name for t in tools}
    assert "read_file" in names
    assert "write_file" in names
    # 没有 mcp__ 前缀的
    assert not any(n.startswith("mcp__") for n in names)


async def test_assemble_tools_with_mcp_manager_appends_mcp_tools() -> None:
    """mcp_manager 有 tool → 追加到 tools 列表尾部。"""
    from agent_lg.tools.assembly import assemble_tools

    fake_manager = MagicMock()
    fake_manager.list_tools.return_value = [_mk_tool("mcp__fs__read_file")]

    fake_client = MagicMock()
    fake_client.config.timeout = None
    fake_manager.servers.return_value = {"fs": fake_client}

    tools, _reg = await assemble_tools(_fake_settings(), mcp_manager=fake_manager)
    names = {t.name for t in tools}
    assert "mcp__fs__read_file" in names
    assert "read_file" in names  # 内置也在


async def test_assemble_tools_mcp_uses_per_server_timeout() -> None:
    """MCP tool 的 wrap timeout 应用 per-server config.timeout;
    内置 tool 走 settings.tool_timeout_default_sec。

    验证方式:mock wrap_tool 记录每次调用的 timeout 参数。
    """
    from agent_lg.tools import assembly as assembly_module

    fake_manager = MagicMock()
    fake_manager.list_tools.return_value = [_mk_tool("mcp__fs__read_file")]
    fake_client = MagicMock()
    fake_client.config.timeout = 120  # per-server override
    fake_manager.servers.return_value = {"fs": fake_client}

    wrap_calls: list[dict] = []

    def _spy_wrap_tool(t, *, timeout):
        wrap_calls.append({"name": t.name, "timeout": timeout})
        return t

    def _spy_wrap_tools(lst, *, timeout):
        return [_spy_wrap_tool(t, timeout=timeout) for t in lst]

    # monkeypatch wrap_tool + wrap_tools
    original_wrap_tool = assembly_module.wrap_tools
    monkeypatch_target = getattr(assembly_module, "wrap_tool", None)
    assembly_module.wrap_tools = _spy_wrap_tools
    if monkeypatch_target is not None:
        assembly_module.wrap_tool = _spy_wrap_tool
    else:
        # 若 assembly 只 import wrap_tools 没 import wrap_tool,implementer
        # 需要加 import
        pass

    settings = _fake_settings()
    try:
        tools, _ = await assembly_module.assemble_tools(
            settings, mcp_manager=fake_manager,
        )
    finally:
        assembly_module.wrap_tools = original_wrap_tool
        if monkeypatch_target is not None:
            assembly_module.wrap_tool = monkeypatch_target

    # 内置 tool 走 settings.tool_timeout_default_sec
    builtin_calls = [c for c in wrap_calls if not c["name"].startswith("mcp__")]
    assert builtin_calls, "至少应该有内置 tool 被 wrap"
    for c in builtin_calls:
        assert c["timeout"] == settings.tool_timeout_default_sec

    # MCP tool 走 per-server timeout(120)
    mcp_calls = [c for c in wrap_calls if c["name"].startswith("mcp__")]
    assert len(mcp_calls) == 1
    assert mcp_calls[0]["timeout"] == 120.0


async def test_assemble_tools_mcp_no_per_server_uses_default() -> None:
    """server.config.timeout=None → 用 settings.mcp_timeout_default_sec 而非
    settings.tool_timeout_default_sec。这两个默认值可能不同。"""
    from agent_lg.tools import assembly as assembly_module

    fake_manager = MagicMock()
    fake_manager.list_tools.return_value = [_mk_tool("mcp__fs__read")]
    fake_client = MagicMock()
    fake_client.config.timeout = None
    fake_manager.servers.return_value = {"fs": fake_client}

    wrap_calls: list[dict] = []

    def _spy_wrap_tool(t, *, timeout):
        wrap_calls.append({"name": t.name, "timeout": timeout})
        return t

    def _spy_wrap_tools(lst, *, timeout):
        return [_spy_wrap_tool(t, timeout=timeout) for t in lst]

    original_wrap = assembly_module.wrap_tools
    assembly_module.wrap_tools = _spy_wrap_tools
    if hasattr(assembly_module, "wrap_tool"):
        original_wrap_single = assembly_module.wrap_tool
        assembly_module.wrap_tool = _spy_wrap_tool
    else:
        original_wrap_single = None

    settings = _fake_settings()
    try:
        await assembly_module.assemble_tools(settings, mcp_manager=fake_manager)
    finally:
        assembly_module.wrap_tools = original_wrap
        if original_wrap_single is not None:
            assembly_module.wrap_tool = original_wrap_single

    mcp_calls = [c for c in wrap_calls if c["name"].startswith("mcp__")]
    assert len(mcp_calls) == 1
    # 应该是 mcp_timeout_default_sec,而不是 tool_timeout_default_sec
    assert mcp_calls[0]["timeout"] == float(settings.mcp_timeout_default_sec)
```

- [ ] **Step 3: 跑测试确认失败**

```bash
uv run pytest tests/unit/tools/test_assembly.py -v
```

Expected: 至少 `test_assemble_tools_with_mcp_manager_appends_mcp_tools` 等 3 个新 test FAIL,因为 `assemble_tools` 目前不接收 mcp_manager 参数。

- [ ] **Step 4: 改造 `tools/assembly.py`**

替换 `src/agent_lg/tools/assembly.py` 全文:

```python
"""CLI 共享工具装配:registry 构造 → 加 BuiltinSource + RagSource + McpSource → 分组 wrap。

oneshot 和 repl 都走这一条路径,保证装配语义单点定义。

Plan B 新增:mcp_manager 参数可选(--no-mcp / oneshot 场景可空)。
分组 wrap timeout:
- 内置 + RAG 一批 wrap_tools(timeout=settings.tool_timeout_default_sec)
- MCP tool 逐个 wrap_tool,用 McpSource.get_tool_timeout(name, default=settings.mcp_timeout_default_sec)
  可查 per-server 覆盖(mcp.json 里 server.timeout 字段)。
"""

from __future__ import annotations

from langchain_core.tools import BaseTool

from agent_lg.config.settings import Settings
from agent_lg.mcp import McpManager
from agent_lg.tools.mcp_source import McpSource
from agent_lg.tools.registry import BuiltinSource, RagSource, ToolRegistry
from agent_lg.tools.wrap import wrap_tool, wrap_tools


async def assemble_tools(
    settings: Settings,
    mcp_manager: McpManager | None = None,
) -> tuple[list[BaseTool], ToolRegistry]:
    """构造 registry,挂三类 source,分组 wrap。返回 (wrapped_tools, registry)。

    分组 wrap 的理由:MCP tool 天然比内置慢(网络 / 浏览器 / 大 API 查询),
    默认 60s(mcp_timeout_default_sec)vs 内置 30s(tool_timeout_default_sec)。
    per-server 还可以再覆盖,极端场景用 mcp.json 里 server.timeout 字段。

    返回 registry 是为了让调用方打 banner 时能取 source count——避免把 banner
    输出耦合进装配函数(各 CLI 的 visibility 偏好不同)。
    """
    registry = ToolRegistry()
    registry.register(BuiltinSource())
    registry.register(RagSource())

    # McpSource(None) 时 load() 返 [];也允许显式挂 None manager 保持 3-source
    # 布局稳定(banner 显 3 sources 而不是有时 2 有时 3)。
    mcp_source = McpSource(manager=mcp_manager)
    registry.register(mcp_source)

    # 走 registry.list_tools 收集全部原生 tool
    raw = await registry.list_tools()

    # 分组
    builtin_and_rag = [t for t in raw if not t.name.startswith("mcp__")]
    mcp_tools = [t for t in raw if t.name.startswith("mcp__")]

    # 内置 + RAG 走批处理 wrap
    wrapped_builtin = wrap_tools(
        builtin_and_rag,
        timeout=settings.tool_timeout_default_sec,
    )

    # MCP 逐个 wrap,查 per-server timeout
    wrapped_mcp: list[BaseTool] = []
    for t in mcp_tools:
        timeout = mcp_source.get_tool_timeout(
            t.name,
            default=float(settings.mcp_timeout_default_sec),
        )
        wrapped_mcp.append(wrap_tool(t, timeout=timeout))

    # 拼在一起,内置在前(与 Plan A 顺序契约一致)
    return wrapped_builtin + wrapped_mcp, registry
```

- [ ] **Step 5: 跑测试**

```bash
uv run pytest tests/unit/tools/test_assembly.py -v
```

Expected: 4 passed。

- [ ] **Step 6: 跑全项目回归**

```bash
uv run pytest -q
```

Expected: 全绿。因为 assemble_tools 新参数有默认值 None,现有 caller(oneshot / repl)不改也能工作。

- [ ] **Step 7: 提交**

```bash
git add src/agent_lg/tools/assembly.py tests/unit/tools/test_assembly.py
git commit -m "feat(tools): assemble_tools grouped wrap — MCP per-server timeout"
```

---

### Task 7: Settings 新增 3 字段 + `.env.example` 更新

**Files:**
- Modify: `src/agent_lg/config/settings.py`
- Modify: `.env.example`
- Modify: `tests/unit/config/test_settings.py`(如存在;否则不新建)

**Interfaces:**
- Produces(Settings 新字段):
  - `mcp_enabled: bool = Field(default=True, alias="MCP_ENABLED", description=...)`
  - `mcp_timeout_default_sec: int = Field(default=60, alias="MCP_TIMEOUT_DEFAULT_SEC", gt=0, description=...)`
  - `mcp_debug: bool = Field(default=False, alias="MCP_DEBUG", description=...)`

- [ ] **Step 1: 定位插入点**

```bash
grep -n "^    tool_timeout_default_sec\|^    tool_timeout_max_sec" /Users/I605103/codes/agents/agents-langgraph/src/agent_lg/config/settings.py
```

在这两行后紧接着插入 MCP 三字段(按语义分组)。

- [ ] **Step 2: 写字段(若测试文件存在,先在 test 里加断言;否则跳到 Step 3 直接 edit)**

如果 `tests/unit/config/test_settings.py` 存在,追加:

```python
def test_settings_mcp_enabled_default_true() -> None:
    import os
    os.environ.setdefault("LLM_API_KEY", "test")
    from agent_lg.config.settings import Settings
    s = Settings()  # type: ignore[call-arg]
    assert s.mcp_enabled is True


def test_settings_mcp_timeout_default_60() -> None:
    import os
    os.environ.setdefault("LLM_API_KEY", "test")
    from agent_lg.config.settings import Settings
    s = Settings()  # type: ignore[call-arg]
    assert s.mcp_timeout_default_sec == 60


def test_settings_mcp_debug_default_false() -> None:
    import os
    os.environ.setdefault("LLM_API_KEY", "test")
    from agent_lg.config.settings import Settings
    s = Settings()  # type: ignore[call-arg]
    assert s.mcp_debug is False


def test_settings_mcp_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("MCP_ENABLED", "false")
    monkeypatch.setenv("MCP_TIMEOUT_DEFAULT_SEC", "120")
    monkeypatch.setenv("MCP_DEBUG", "true")
    from agent_lg.config.settings import Settings
    s = Settings()  # type: ignore[call-arg]
    assert s.mcp_enabled is False
    assert s.mcp_timeout_default_sec == 120
    assert s.mcp_debug is True


def test_settings_mcp_timeout_rejects_zero_and_negative() -> None:
    import os
    from pydantic import ValidationError
    os.environ["LLM_API_KEY"] = "test"
    os.environ["MCP_TIMEOUT_DEFAULT_SEC"] = "0"
    from agent_lg.config.settings import Settings
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]
```

- [ ] **Step 3: 编辑 `settings.py`**

在 `tool_timeout_max_sec` 字段后(约 line 140 附近)插入:

```python
    # MCP 集成配置(Plan B)
    mcp_enabled: bool = Field(
        default=True, alias="MCP_ENABLED",
        description=(
            "是否启用 MCP 子系统。False = --no-mcp 等效(启动时不建 McpManager,"
            "tools 装配不含 mcp__ 前缀工具)。"
        ),
    )
    mcp_timeout_default_sec: int = Field(
        default=60, alias="MCP_TIMEOUT_DEFAULT_SEC", gt=0,
        description=(
            "MCP tool 全局默认 timeout(秒)。mcp.json 每个 server 可 timeout 字段"
            "覆盖。硬上限沿用 tool_timeout_max_sec。默认 60s(网络 tool 平均比"
            "本地慢,内置 30s 不够用)。"
        ),
    )
    mcp_debug: bool = Field(
        default=False, alias="MCP_DEBUG",
        description=(
            "MCP 详细日志。等价 --mcp-debug flag(cli 优先)。True → banner"
            "失败时展开 traceback 到台面,logs/mcp/*.log 保留完整 stderr 输出。"
        ),
    )
```

- [ ] **Step 4: 更新 `.env.example`**

在 `.env.example` 末尾追加:

```env

# MCP (Model Context Protocol) 集成
# 配 .agent-lg/mcp.json 后 REPL 自动加载对应 MCP server
# 全部字段可选,不配走下面默认值

# 是否启用 MCP;禁用等价 --no-mcp
# MCP_ENABLED=true

# MCP tool 全局默认 timeout(秒),mcp.json 每个 server 可 timeout 字段覆盖
# MCP_TIMEOUT_DEFAULT_SEC=60

# MCP 详细日志;失败 traceback 展开到台面
# MCP_DEBUG=false
```

- [ ] **Step 5: 跑测试**

```bash
uv run pytest tests/unit/config/test_settings.py -v 2>/dev/null || uv run pytest -q
```

Expected: 若 test_settings.py 存在,新加的 5 个测试 pass;否则全项目回归绿即可。

- [ ] **Step 6: 提交**

```bash
git add src/agent_lg/config/settings.py .env.example tests/unit/config/test_settings.py 2>/dev/null
git commit -m "feat(config): settings.mcp_enabled / mcp_timeout_default_sec / mcp_debug"
```

---

### Task 8: CLI argparse — --no-mcp / --mcp-config / --mcp-debug

**Files:**
- Modify: `src/agent_lg/cli/main.py`
- Test: `tests/unit/cli/test_main.py`(如存在追加,否则新建)

**Interfaces:**
- Produces(argparse 新参数):
  - `--no-mcp` (action="store_true") — 覆盖 Settings.mcp_enabled=False
  - `--mcp-config PATH` (type=Path, default=None) — 额外的 CLI 层 mcp.json 路径
  - `--mcp-debug` (action="store_true") — 覆盖 Settings.mcp_debug=True

- [ ] **Step 1: 定位 argparse**

```bash
grep -n "def build_parser\|parser.add_argument" /Users/I605103/codes/agents/agents-langgraph/src/agent_lg/cli/main.py | head -20
```

- [ ] **Step 2: 追加 3 个 argument**

在 `build_parser()` 内的现有 `add_argument` 段尾部(`--debug` 之后)追加:

```python
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help=(
            "跳过 MCP 子系统加载(oneshot 快速启动 / 纯本地任务用)。"
            "等价 MCP_ENABLED=false。"
        ),
    )
    parser.add_argument(
        "--mcp-config",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "额外的 MCP 配置文件,覆盖 project / user 配置(层级 CLI > project > user)。"
        ),
    )
    parser.add_argument(
        "--mcp-debug",
        action="store_true",
        help=(
            "MCP 详细日志。失败时台面展开 traceback,不只是 [red]✗ name[/red] 短消息。"
        ),
    )
```

顶部 import 段加:

```python
from pathlib import Path
```

- [ ] **Step 3: 单元测 argparse 解析**

若 `tests/unit/cli/test_main.py` 存在,追加:

```python
def test_parser_accepts_no_mcp():
    from agent_lg.cli.main import build_parser
    parser = build_parser()
    args = parser.parse_args(["--no-mcp"])
    assert args.no_mcp is True


def test_parser_accepts_mcp_config():
    from pathlib import Path
    from agent_lg.cli.main import build_parser
    parser = build_parser()
    args = parser.parse_args(["--mcp-config", "/tmp/x.json"])
    assert args.mcp_config == Path("/tmp/x.json")


def test_parser_accepts_mcp_debug():
    from agent_lg.cli.main import build_parser
    parser = build_parser()
    args = parser.parse_args(["--mcp-debug"])
    assert args.mcp_debug is True


def test_parser_default_no_mcp_false():
    from agent_lg.cli.main import build_parser
    parser = build_parser()
    args = parser.parse_args([])
    assert args.no_mcp is False
    assert args.mcp_config is None
    assert args.mcp_debug is False
```

若测试文件不存在,单元测这个不算最优先(argparse 是标准库),跳过 test 步骤,提交 argparse 变更即可。

- [ ] **Step 4: 跑测试 + 全项目回归**

```bash
uv run pytest tests/unit/cli/test_main.py -v 2>/dev/null || uv run pytest -q
```

Expected: 全绿。

- [ ] **Step 5: 提交**

```bash
git add src/agent_lg/cli/main.py tests/unit/cli/test_main.py 2>/dev/null
git commit -m "feat(cli): argparse --no-mcp / --mcp-config / --mcp-debug"
```

---

### Task 9: REPL + Oneshot — McpManager 起停接入

真正把 McpManager 挂进主流程。REPL:`run_repl` 顶层构造 manager + start + 传给 Repl + finally stop;Repl 转手把 manager 传给 assemble_tools。Oneshot:同样构造 + try/finally 保 stop。

**Files:**
- Modify: `src/agent_lg/cli/repl.py`
- Modify: `src/agent_lg/cli/oneshot.py`
- Test: `tests/unit/cli/test_repl.py` / `test_oneshot.py`(如存在则追加断言)

**Interfaces:**
- Consumes: `McpManager`(Task 1-4)、`assemble_tools`(Task 6 已改造)
- Produces:
  - `Repl.__init__` 加 `mcp_manager: McpManager | None = None` 参数(可空,不改现有测试)
  - `run_repl(args)` 顶层构造 manager(除非 args.no_mcp)+ start + finally stop
  - `run_oneshot(args, prompt)` 同上

- [ ] **Step 1: 读 run_repl 结构**

```bash
sed -n '439,530p' /Users/I605103/codes/agents/agents-langgraph/src/agent_lg/cli/repl.py
```

- [ ] **Step 2: 改 `run_repl(args)`**

在 `run_repl` 函数内、`Repl(...)` 实例化之前:

```python
async def run_repl(args: argparse.Namespace) -> None:
    ...  # 现有 load_dotenv / settings 加载等
    settings = get_settings()
    
    # Plan B:CLI flag 覆盖 Settings
    if getattr(args, "mcp_debug", False):
        settings.mcp_debug = True  # 仅本 session 生效(不写回 .env)
    
    # 构造 McpManager(除非 --no-mcp 或 MCP_ENABLED=false)
    mcp_disabled = getattr(args, "no_mcp", False) or not settings.mcp_enabled
    mcp_manager: McpManager | None = None
    if not mcp_disabled:
        cli_path = getattr(args, "mcp_config", None)
        mcp_manager = McpManager(settings=settings, cli_config_path=cli_path)

    # 组装 tools(Task 6 改造后接受 mcp_manager)
    tools, registry = await assemble_tools(settings, mcp_manager=mcp_manager)

    # Task 10 会在这里加 banner 打印;Task 9 先跳过
    # (先让主流程通,banner 之后单独测)

    # 生命周期:manager.start 在 Repl.run 里(为了跟 banner 一起做);
    # stop 在 finally 兜底,不管 Repl.run 里挂没挂
    try:
        # ... 建 llm / app / renderer / source(现有代码) ...
        repl = Repl(
            app=app,
            console=console,
            renderer_factory=default_renderer_factory(console, debug=args.debug),
            source=source,
            llm=llm,
            settings=settings,
            tools=tools,
            mcp_manager=mcp_manager,  # ← 新增
        )
        repl_holder["repl"] = repl
        await repl.run()
    finally:
        if mcp_manager is not None:
            await mcp_manager.stop()
```

顶部 import:

```python
from agent_lg.mcp import McpManager
```

- [ ] **Step 3: 改 `Repl.__init__` 收 mcp_manager**

在 `Repl.__init__` 参数列表末尾加:

```python
    def __init__(
        self,
        app: CompiledStateGraph,
        console: Console,
        renderer_factory: RendererFactory,
        source: InputSource,
        *,
        llm: BaseChatModel | None = None,
        settings: Settings | None = None,
        tools: list[BaseTool] | None = None,
        system_prompt: str | None = None,
        mcp_manager: McpManager | None = None,   # ← 新增
    ) -> None:
```

方法体开头存到 self:

```python
        self._mcp_manager = mcp_manager
```

顶部 import:

```python
from agent_lg.mcp import McpManager
```

`Repl.run()` 方法首行加 `manager.start`(banner 逻辑 Task 10 补,先只挂裸 start):

```python
    async def run(self) -> None:
        # Plan B: MCP 生命周期 —— manager 由 caller(run_repl)构造并 stop 兜底,
        # 我们在 run() 开头 start。banner 打印在 Task 10 补。
        if self._mcp_manager is not None:
            await self._mcp_manager.start()
        # ... 现有 run 逻辑不动 ...
```

- [ ] **Step 4: 改 `oneshot.py::run_oneshot`**

现有 `_build_oneshot_app` 结构简单;把它拆:

```python
async def run_oneshot(args: argparse.Namespace, prompt: str) -> None:
    """Oneshot 入口(现有函数,加 MCP 生命周期挂钩)。"""
    load_dotenv()
    settings = get_settings()
    if getattr(args, "mcp_debug", False):
        settings.mcp_debug = True

    mcp_disabled = getattr(args, "no_mcp", False) or not settings.mcp_enabled
    mcp_manager: McpManager | None = None
    if not mcp_disabled:
        cli_path = getattr(args, "mcp_config", None)
        mcp_manager = McpManager(settings=settings, cli_config_path=cli_path)

    tools, registry = await assemble_tools(settings, mcp_manager=mcp_manager)
    _logger.info("loaded %d tools from %d sources", len(tools), len(registry))

    try:
        if mcp_manager is not None:
            await mcp_manager.start()  # Task 10 banner 会包这个 start
        app = build_react_graph(
            llm=create_chat_model(),
            tools=tools,
            checkpointer=None,   # oneshot 无状态
        )
        # ... 现有 run_turn 逻辑 ...
    finally:
        if mcp_manager is not None:
            await mcp_manager.stop()
```

原来 `_build_oneshot_app` 里没接受 args 参数,需要看现有 caller 是怎么走的。**Implementer 需先读完整的 oneshot.py**(约 100 行),按现有 caller 模式改动最小侵入。若 `_build_oneshot_app` 已被 `run_oneshot` 调用,把 mcp_manager 从 run_oneshot 层向下透:

```python
async def _build_oneshot_app(
    settings: Settings,
    tools: list[BaseTool],
) -> CompiledStateGraph:
    return build_react_graph(
        llm=create_chat_model(),
        tools=tools,
        checkpointer=None,
    )
```

**关键:所有 tool 装配集中在 run_oneshot 顶层做一次,不下沉到 _build_oneshot_app**。

- [ ] **Step 5: 跑测试(oneshot / repl 单元测,如存在)**

```bash
uv run pytest tests/unit/cli/ -v
```

Expected: 现有测试应仍绿。若有断言 `assemble_tools` 单参数调用的地方失败,那是签名变了 —— 但 Task 6 加了默认 mcp_manager=None,应向后兼容;若挂,implementer 需要检查 mock 层。

- [ ] **Step 6: 手测(不写单元,读代码验证 lifecycle 正确挂钩)**

```bash
# 设置 mcp.json 为空(避免真起 npx),测启动不炸
mkdir -p /tmp/planb-test/.agent-lg
echo '{"mcpServers":{}}' > /tmp/planb-test/.agent-lg/mcp.json
cd /tmp/planb-test
LLM_API_KEY=fake-for-quick-startup-only uv run agent-lg "just testing startup" 2>&1 | head -20
```

Expected: 启动不炸。可能 LLM 调用会因假 API key 失败,但那是预期的 —— 我们只验 MCP 生命周期没挂到主 run。

- [ ] **Step 7: 提交**

```bash
git add src/agent_lg/cli/repl.py src/agent_lg/cli/oneshot.py tests/unit/cli/ 2>/dev/null
git commit -m "feat(cli): McpManager lifecycle hooked into repl.run and run_oneshot with finally stop"
```

---

### Task 10: REPL banner — Rich Live 逐 server tick

启动阶段用 `rich.live.Live` 逐 server 打 "⏳ / ✓ / ✗" 状态;失败 UX 遵循用户决策 —— 只打 `[red]✗ github (msg)[/red]` 短消息,完整 traceback 只进 `logs/mcp/<name>.log`(`--mcp-debug` 打开也 stderr 打完整 traceback)。

**Files:**
- Create: `src/agent_lg/cli/banner.py` — `print_mcp_banner(console, manager, debug=False)` 函数
- Test: `tests/unit/cli/test_banner.py`
- Modify: `src/agent_lg/cli/repl.py` — 在 `Repl.run` 里替换 Task 9 的裸 `manager.start()`,改成走 banner
- Modify: `src/agent_lg/cli/oneshot.py` — 同上

**Interfaces:**
- Produces:
  - `async def print_mcp_banner(console: Console, manager: McpManager, debug: bool = False) -> None`
    - 内部逻辑:开 `Live` 显示动态表 → 传 `progress_cb` 给 `manager.start(progress_cb=...)` → 每次 cb 更新表格 → start 完成后 close Live 保留最终态

**渲染契约**:
- 每 server 一行:`⏳/✓/✗ <name>  <status_message>`
- ⏳:灰色,message="connecting..."
- ✓:绿色,message="14 tools"
- ✗:红色,message="<one-line-error>";--mcp-debug 打开时 message 末尾加 " (see logs/mcp/<name>.log)"

- [ ] **Step 1: 建 banner.py 骨架 + 写测试**

Create `tests/unit/cli/test_banner.py`:

```python
"""banner 输出格式(不真起 Live,断言 rich 输出字符串)。"""
from __future__ import annotations

from io import StringIO
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console


def _fake_settings():
    import os
    os.environ.setdefault("LLM_API_KEY", "test")
    from agent_lg.config.settings import Settings
    return Settings()  # type: ignore[call-arg]


async def test_banner_prints_start_and_connected(monkeypatch, tmp_path):
    """manager.start 依次触发 start / connected 事件,banner 应逐条更新并打最终态。

    验证方式:替 manager.start 为一个立即调 progress_cb 3 次的实现,断言
    console 输出包含 "✓ fs" 字样。
    """
    from agent_lg.cli.banner import print_mcp_banner

    console = Console(file=StringIO(), force_terminal=True, width=100)

    class FakeManager:
        async def start(self, progress_cb=None):
            if progress_cb is not None:
                progress_cb("start", "fs", {})
                progress_cb("connected", "fs", {"tool_count": 14})

    await print_mcp_banner(console, FakeManager(), debug=False)
    out = console.file.getvalue()
    assert "fs" in out
    assert "14" in out
    # tick 前缀之一应出现
    assert any(tok in out for tok in ("✓", "OK", "connected"))


async def test_banner_prints_failed_short_message(monkeypatch, tmp_path):
    """失败 server → 红色 ✗ + 短消息;debug=False 时不含 traceback。"""
    from agent_lg.cli.banner import print_mcp_banner

    console = Console(file=StringIO(), force_terminal=True, width=100)

    class FakeManager:
        async def start(self, progress_cb=None):
            if progress_cb is not None:
                progress_cb("start", "github", {})
                progress_cb("failed", "github", {"error": "connection refused"})

    await print_mcp_banner(console, FakeManager(), debug=False)
    out = console.file.getvalue()
    assert "github" in out
    assert "connection refused" in out
    # debug=False 时不该输出 Traceback / stacktrace 词
    assert "Traceback" not in out


async def test_banner_debug_appends_log_pointer(monkeypatch, tmp_path):
    """debug=True 时消息末尾提示查看 logs/mcp/<name>.log。"""
    from agent_lg.cli.banner import print_mcp_banner

    console = Console(file=StringIO(), force_terminal=True, width=200)

    class FakeManager:
        async def start(self, progress_cb=None):
            if progress_cb is not None:
                progress_cb("failed", "gh", {"error": "boom"})

    await print_mcp_banner(console, FakeManager(), debug=True)
    out = console.file.getvalue()
    assert "logs/mcp/gh.log" in out


async def test_banner_zero_servers_prints_nothing_or_minimal(tmp_path):
    """空配置(0 server)→ banner 不打大段面板,最多一行 hint 或完全静默。"""
    from agent_lg.cli.banner import print_mcp_banner

    console = Console(file=StringIO(), force_terminal=True, width=100)

    class FakeManager:
        async def start(self, progress_cb=None):
            pass  # 零 server → 不 emit 任何事件

    await print_mcp_banner(console, FakeManager(), debug=False)
    out = console.file.getvalue()
    # 允许输出为空,也允许输出简短提示(比如 "No MCP servers configured")
    # 但不该有 ✓ ✗ 或 tool count 之类
    assert "✓" not in out
    assert "✗" not in out
```

- [ ] **Step 2: 跑测试确认失败**

```bash
uv run pytest tests/unit/cli/test_banner.py -v
```

Expected: `ImportError`。

- [ ] **Step 3: 实现 `banner.py`**

Create `src/agent_lg/cli/banner.py`:

```python
"""MCP server 启动 banner。用 rich.live.Live 逐 server tick 显示 connect 状态。

设计要点:
- 空配置 → 完全静默(不打\"No MCP servers\"之类噪音,零 server 是常态)
- 失败 UX 默认收敛:banner 只打 [red]✗ name (short-msg)[/red],完整
  traceback 只进 logs/mcp/<name>.log
- debug=True → 短消息末尾加 (see logs/mcp/<name>.log) 提示

Live 底层:
- Table 3 列: icon + name + message
- progress_cb 每被调更新对应行,Live.refresh() 触发重绘
- start() 完成后 Live.stop(),保留最终表在屏幕
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Console
from rich.live import Live
from rich.table import Table

if TYPE_CHECKING:
    from agent_lg.mcp import McpManager


async def print_mcp_banner(
    console: Console,
    manager: "McpManager",
    debug: bool = False,
) -> None:
    """启动 manager 并逐 server 更新 Live 表格。

    Live 表在 manager.start() 全部返回后 stop();最终状态保留在屏幕。
    如果 start() 一个 progress_cb 都没触发(零 server 配置),函数不打任何
    输出(避免\"没配 MCP\"的用户看到无用面板)。
    """
    # 用字典累积每 server 的当前行,progress_cb 更新它
    rows: dict[str, tuple[str, str, str]] = {}  # name → (icon, style, message)

    def _render_table() -> Table:
        table = Table.grid(padding=(0, 1))
        table.add_column()
        table.add_column()
        table.add_column()
        for name, (icon, style, msg) in rows.items():
            table.add_row(
                f"[{style}]{icon}[/{style}]",
                f"[{style}]{name}[/{style}]",
                msg,
            )
        return table

    with Live(_render_table(), console=console, refresh_per_second=10, transient=False) as live:
        def _cb(event: str, name: str, payload: dict[str, object]) -> None:
            if event == "start":
                rows[name] = ("⏳", "dim", "connecting...")
            elif event == "connected":
                count = payload.get("tool_count", "?")
                rows[name] = ("✓", "green", f"{count} tools")
            elif event == "failed":
                err = str(payload.get("error", "unknown"))
                # 短消息:第一行,截断 80 字
                first_line = err.split("\n", 1)[0]
                short = first_line if len(first_line) <= 80 else first_line[:77] + "..."
                if debug:
                    short = f"{short} (see logs/mcp/{name}.log)"
                rows[name] = ("✗", "red", short)
            live.update(_render_table())

        await manager.start(progress_cb=_cb)

        # 收尾:如果 zero-row 直接把 Live 内容清空(transient=False 会留一个空 grid)
        if not rows:
            return
```

- [ ] **Step 4: 跑测试**

```bash
uv run pytest tests/unit/cli/test_banner.py -v
```

Expected: 4 passed。若 rich Live 在 StringIO(non-tty)下不打表,implementer 检查 rich 版本或改用 console.print 直接打(把 Live 做成 conditional)。fallback 实现:

```python
# 若 console 非 tty(测试环境),Live 直接静默不显示 → 改为顺序 console.print
if not console.is_terminal:
    def _cb(event, name, payload):
        if event == "start":
            console.print(f"[dim]⏳ {name}[/dim]  connecting...")
        elif event == "connected":
            console.print(f"[green]✓ {name}[/green]  {payload.get('tool_count', '?')} tools")
        elif event == "failed":
            ...
    await manager.start(progress_cb=_cb)
    return

# tty 走 Live 路径 ...
```

- [ ] **Step 5: 把 banner 挂到 REPL / oneshot**

编辑 `src/agent_lg/cli/repl.py::Repl.run`:

```python
    async def run(self) -> None:
        # Plan B Task 10: 启动 MCP 走 banner
        if self._mcp_manager is not None:
            from agent_lg.cli.banner import print_mcp_banner
            debug = self.settings.mcp_debug if self.settings is not None else False
            await print_mcp_banner(self.console, self._mcp_manager, debug=debug)
        # ...(现有 run 逻辑) ...
```

替换 Task 9 里的裸 `await self._mcp_manager.start()`。

同样改 `oneshot.py::run_oneshot` 里 Task 9 加的 `await mcp_manager.start()`,改成:

```python
if mcp_manager is not None:
    from agent_lg.cli.banner import print_mcp_banner
    await print_mcp_banner(console, mcp_manager, debug=settings.mcp_debug)
```

- [ ] **Step 6: 跑全项目测试**

```bash
uv run pytest -q
```

Expected: 全绿。

- [ ] **Step 7: 提交**

```bash
git add src/agent_lg/cli/banner.py tests/unit/cli/test_banner.py src/agent_lg/cli/repl.py src/agent_lg/cli/oneshot.py
git commit -m "feat(cli): banner — rich.Live per-server tick + failure short-msg + logs pointer"
```

---

### Task 11: `cli/slash_mcp.py` — /mcp 系列命令

REPL 内运行时可控。5 个 slash 命令:`/mcp`(列 server 状态)、`/mcp reload [name]`、`/mcp enable <name>`、`/mcp disable <name>`、`/mcp logs <name>`。

**Files:**
- Create: `src/agent_lg/cli/slash_mcp.py`
- Modify: `src/agent_lg/cli/slash.py` — 末尾 `import agent_lg.cli.slash_mcp  # noqa: F401` 触发 @_register 副作用
- Test: `tests/unit/cli/test_slash_mcp.py`

**Interfaces:**
- Consumes: 现有的 `agent_lg.cli.slash._register` 装饰器
- Slash 命令(全部 async def,签名 `(repl: Repl, args: list[str]) -> bool`,返 False 保持 REPL 存活):
  - `/mcp` → 列所有 server 状态表(rich Table)
  - `/mcp reload [name]` → `await repl._mcp_manager.reload(name)`;不带 name 全部 reload
  - `/mcp enable <name>` → `await manager.enable(name)`
  - `/mcp disable <name>` → `await manager.disable(name)`
  - `/mcp logs <name>` → 打印 `manager.tail_logs(name, lines=200)`;文件不存在则打友好提示
- `repl._mcp_manager is None` 时:所有子命令打 "MCP 已禁用(--no-mcp 或 MCP_ENABLED=false)"

- [ ] **Step 1: 写测试**

Create `tests/unit/cli/test_slash_mcp.py`:

```python
"""slash /mcp 系列命令。"""
from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console


def _fake_repl(manager=None):
    """造一个最小的 repl mock,只提供 console + _mcp_manager。"""
    repl = MagicMock()
    repl.console = Console(file=StringIO(), force_terminal=True, width=120)
    repl._mcp_manager = manager
    return repl


async def test_slash_mcp_no_manager_prints_disabled_msg():
    """--no-mcp 场景 → /mcp 输出 'disabled' 提示。"""
    # 触发 slash_mcp 模块加载(注册 @_register)
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    repl = _fake_repl(manager=None)
    result = await _COMMANDS["mcp"](repl, [])
    assert result is False
    out = repl.console.file.getvalue()
    assert "disabled" in out.lower() or "no-mcp" in out.lower()


async def test_slash_mcp_prints_server_table():
    """/mcp 列每个 server 一行:name + status + tool_count。"""
    from agent_lg.mcp.types import (
        McpServerStatus, ServerStateSnapshot, TransportKind,
    )
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.list_servers.return_value = [
        ServerStateSnapshot(
            name="fs", kind=TransportKind.stdio,
            status=McpServerStatus.connected, tool_count=14,
            error=None, started_at=datetime.now(tz=timezone.utc),
        ),
        ServerStateSnapshot(
            name="gh", kind=TransportKind.http,
            status=McpServerStatus.failed, tool_count=0,
            error="dns fail", started_at=None,
        ),
    ]
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, [])
    out = repl.console.file.getvalue()
    assert "fs" in out
    assert "gh" in out
    assert "14" in out
    assert "dns fail" in out or "failed" in out.lower()


async def test_slash_mcp_reload_all():
    """/mcp reload → manager.reload(None)。"""
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.reload = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["reload"])
    manager.reload.assert_awaited_once_with(None)


async def test_slash_mcp_reload_single():
    """/mcp reload github → manager.reload('github')。"""
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.reload = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["reload", "github"])
    manager.reload.assert_awaited_once_with("github")


async def test_slash_mcp_enable():
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.enable = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["enable", "github"])
    manager.enable.assert_awaited_once_with("github")


async def test_slash_mcp_disable():
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.disable = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["disable", "github"])
    manager.disable.assert_awaited_once_with("github")


async def test_slash_mcp_logs():
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.tail_logs.return_value = "line1\nline2\nline3\n"
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["logs", "github"])
    out = repl.console.file.getvalue()
    assert "line2" in out


async def test_slash_mcp_enable_requires_name():
    """/mcp enable(不带 name)→ 打 usage 提示,不调 manager."""
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.enable = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["enable"])
    manager.enable.assert_not_awaited()
    out = repl.console.file.getvalue()
    assert "usage" in out.lower() or "缺" in out or "需要" in out


async def test_slash_mcp_unknown_subcommand():
    """/mcp foobar → 打 help / usage,不抛。"""
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    repl = _fake_repl(manager=manager)
    result = await _COMMANDS["mcp"](repl, ["foobar"])
    assert result is False  # REPL 不退出
```

- [ ] **Step 2: 跑测试确认失败**

```bash
uv run pytest tests/unit/cli/test_slash_mcp.py -v
```

Expected: `ImportError`。

- [ ] **Step 3: 实现 `slash_mcp.py`**

Create `src/agent_lg/cli/slash_mcp.py`:

```python
"""MCP 相关 slash 命令。

注册进 slash.py 的 _COMMANDS 全局字典 —— 一个 /mcp 命令内部再分派子命令
(reload / enable / disable / logs / (无参 = 列表))。这样 slash.py 那边只加
一个 command 而不是 5 个,顺手做\"help 里显示子命令列表\"。
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from rich.table import Table

from agent_lg.cli.slash import _register

if TYPE_CHECKING:
    from agent_lg.cli.repl import Repl

_logger = logging.getLogger(__name__)


_USAGE = (
    "用法: /mcp                  列 server 状态\n"
    "      /mcp reload [name]   重启全部或单个 server\n"
    "      /mcp enable <name>   撤销运行时禁用(不主动 connect)\n"
    "      /mcp disable <name>  运行时禁用(即刻 disconnect)\n"
    "      /mcp logs <name>     显示 logs/mcp/<name>.log 最后 200 行"
)


@_register("mcp", "MCP server 管理;子命令 reload/enable/disable/logs")
async def _cmd_mcp(repl: "Repl", args: list[str]) -> bool:
    """/mcp 系列子命令入口。见 _USAGE。"""
    manager = getattr(repl, "_mcp_manager", None)
    if manager is None:
        repl.console.print(
            "[yellow]MCP disabled (--no-mcp / MCP_ENABLED=false)[/yellow]"
        )
        return False

    if not args:
        _print_status_table(repl, manager)
        return False

    sub = args[0]
    rest = args[1:]

    if sub == "reload":
        name = rest[0] if rest else None
        await manager.reload(name)
        repl.console.print(
            f"[green]reloaded {name or 'all servers'}[/green]"
        )
        return False

    if sub == "enable":
        if not rest:
            repl.console.print(f"[red]usage:[/red] {_USAGE}")
            return False
        await manager.enable(rest[0])
        repl.console.print(f"[green]enabled {rest[0]} (call /mcp reload {rest[0]} to connect)[/green]")
        return False

    if sub == "disable":
        if not rest:
            repl.console.print(f"[red]usage:[/red] {_USAGE}")
            return False
        await manager.disable(rest[0])
        repl.console.print(f"[green]disabled {rest[0]}[/green]")
        return False

    if sub == "logs":
        if not rest:
            repl.console.print(f"[red]usage:[/red] {_USAGE}")
            return False
        content = manager.tail_logs(rest[0], lines=200)
        if not content:
            repl.console.print(
                f"[dim]no logs for {rest[0]} (file logs/mcp/{rest[0]}.log missing)[/dim]"
            )
        else:
            repl.console.print(content)
        return False

    repl.console.print(f"[red]unknown subcommand '{sub}'[/red]\n{_USAGE}")
    return False


def _print_status_table(repl: "Repl", manager) -> None:
    """列所有 server 一行状态。"""
    snapshots = manager.list_servers()
    if not snapshots:
        repl.console.print("[dim]No MCP servers configured or connected.[/dim]")
        return

    table = Table(title="MCP Servers")
    table.add_column("Name", style="bold")
    table.add_column("Kind")
    table.add_column("Status")
    table.add_column("Tools", justify="right")
    table.add_column("Error / Uptime")

    from datetime import datetime, timezone
    from agent_lg.mcp.types import McpServerStatus

    now = datetime.now(tz=timezone.utc)

    for snap in snapshots:
        if snap.status is McpServerStatus.connected:
            status_str = "[green]✓ connected[/green]"
            if snap.started_at is not None:
                delta = (now - snap.started_at).total_seconds()
                aux = f"up {int(delta)}s"
            else:
                aux = ""
        elif snap.status is McpServerStatus.failed:
            status_str = "[red]✗ failed[/red]"
            aux = snap.error or ""
        elif snap.status is McpServerStatus.disabled:
            status_str = "[dim]disabled[/dim]"
            aux = ""
        else:
            status_str = "[yellow]⏳ connecting[/yellow]"
            aux = ""
        table.add_row(
            snap.name, snap.kind.value, status_str, str(snap.tool_count), aux,
        )

    repl.console.print(table)
```

- [ ] **Step 4: 修 `slash.py` 触发 slash_mcp 加载**

在 `src/agent_lg/cli/slash.py` **末尾**(所有 `@_register` 之后、`dispatch` 函数之前)追加:

```python
# 触发 slash_mcp 里的 @_register 副作用(装饰器往 _COMMANDS 塞项)
# 放在最后是为了保证前面 slash.py 自身的命令注册先完成。
import agent_lg.cli.slash_mcp  # noqa: F401
```

**注意:import 语句必须在函数级别以外,否则 `_COMMANDS` 装饰不生效。**

- [ ] **Step 5: 跑测试**

```bash
uv run pytest tests/unit/cli/test_slash_mcp.py -v
```

Expected: 9 passed。

- [ ] **Step 6: 全项目回归**

```bash
uv run pytest -q
```

Expected: 全绿。

- [ ] **Step 7: 提交**

```bash
git add src/agent_lg/cli/slash_mcp.py src/agent_lg/cli/slash.py tests/unit/cli/test_slash_mcp.py
git commit -m "feat(cli): /mcp reload/enable/disable/logs slash commands + status table"
```

---

### Task 12: Renderer 集成 — MCP tool call 摘要 + [MCP] 前缀展示

`_format_tool_call_summary` 加 MCP 通用分支(前缀 `mcp__` 识别)。错误消息 `[MCP <server>]` 前缀在 tool_result panel 里已经透传(不用改),这个 task 只做 tool_call 摘要。

**Files:**
- Modify: `src/agent_lg/cli/render.py`
- Modify: `tests/unit/cli/test_render.py`(如存在)或 create

**Interfaces:**
- Produces:
  - `def _render_mcp_generic(args: dict) -> str` — MCP tool 通用摘要 fallback。取 args 第一个 str/int/path-like value 作 preview,截断到 60 字
  - `_format_tool_call_summary` 增加 MCP 分支:`name.startswith("mcp__")` → 走 `_render_mcp_generic(args)`,前缀 `<server>:<tool_name>` 显示

- [ ] **Step 1: 写测试**

追加到 `tests/unit/cli/test_render.py`(若不存在则 create,只放 3 个 render summary 测试):

```python
"""_format_tool_call_summary 对 MCP tool 的分支。"""
from __future__ import annotations

from agent_lg.cli.render import _format_tool_call_summary


def test_mcp_tool_summary_shows_server_and_tool():
    """mcp__filesystem__read_file → 摘要含 'filesystem: read_file' + arg 值。"""
    s = _format_tool_call_summary(
        "mcp__filesystem__read_file",
        {"path": "/tmp/x.txt"},
    )
    # 具体格式由 implementer 定,但两个关键信息必须在
    assert "filesystem" in s
    assert "read_file" in s
    assert "/tmp/x.txt" in s


def test_mcp_tool_summary_empty_args():
    """无 args → 只显示 server:tool 也 OK,不抛。"""
    s = _format_tool_call_summary("mcp__gh__list_issues", {})
    assert "gh" in s
    assert "list_issues" in s


def test_mcp_tool_summary_long_arg_truncated():
    """arg 值过长 → 截断到 60 字。"""
    long_val = "x" * 200
    s = _format_tool_call_summary("mcp__srv__do", {"query": long_val})
    assert len(s) < 120  # 大致上限,给格式化留余量


def test_mcp_tool_summary_falls_back_on_unusual_args():
    """args 含嵌套 dict / list → fallback 不抛。"""
    s = _format_tool_call_summary(
        "mcp__srv__do",
        {"nested": {"a": [1, 2, 3]}},
    )
    assert "srv" in s
    assert "do" in s


def test_non_mcp_tool_uses_existing_renderer():
    """回归:read_file 走原本的表分派(不因加了 MCP 分支破坏)。"""
    s = _format_tool_call_summary("read_file", {"path": "/tmp/x"})
    assert s == "/tmp/x"
```

- [ ] **Step 2: 跑测试确认失败**

```bash
uv run pytest tests/unit/cli/test_render.py -v -k mcp_tool
```

Expected: 4 mcp_tool tests FAIL。

- [ ] **Step 3: 改 `render.py`**

在 `src/agent_lg/cli/render.py` 里,找到 `_fallback_summary` 之后、`_format_tool_call_summary` 之前的位置,加:

```python
def _render_mcp_generic(name: str, args: dict) -> str:
    """MCP tool 通用摘要。name 是原始工具名(不含前缀),args 是入参 dict。

    - 取 args 第一个 str/int/path-like 值作为 preview
    - 值超过 60 字截断
    - 空 args → 只显示 tool 名
    """
    if not args:
        return name
    try:
        first_key, first_val = next(iter(args.items()))
    except (TypeError, AttributeError, StopIteration):
        return name
    # 只取标量作 preview;嵌套 dict/list 用 <...> 占位
    if isinstance(first_val, (str, int, float, bool)):
        v_str = str(first_val)
    else:
        v_str = f"<{type(first_val).__name__}>"
    if len(v_str) > 60:
        v_str = v_str[:57] + "..."
    return f"{name}({first_key}={v_str})"
```

然后改 `_format_tool_call_summary`:

```python
def _format_tool_call_summary(name: str, args: dict) -> str:
    """按工具名查表渲染单行摘要;未知工具或渲染器异常走 fallback。

    分派规则:
    1. mcp__<server>__<tool>  → \"<server>: <mcp_generic_summary>\"
    2. 表里有 → 查表
    3. 都不匹配 → _fallback_summary

    红线:表落在入口层(render.py),不污染 tools/。键是工具名字符串。
    """
    # (a) MCP 前缀分派 —— 覆盖所有 mcp__ 工具,不硬编具体 server
    if name.startswith("mcp__"):
        parts = name.split("__", 2)
        if len(parts) >= 3:
            server_name = parts[1]
            original_tool = parts[2]
            try:
                inner = _render_mcp_generic(original_tool, args if isinstance(args, dict) else {})
            except Exception:  # noqa: BLE001
                inner = original_tool
            return f"{server_name}: {inner}"
        # 前缀异常(不应发生,Plan A adapter 保证) → fallback
        return _fallback_summary(args if isinstance(args, dict) else {})

    # (b) 现有表分派 (Plan A 之前的逻辑)
    fn = _TOOL_CALL_RENDERERS.get(name)
    if fn is not None:
        try:
            return fn(args)
        except (KeyError, TypeError, AttributeError):
            return _fallback_summary(args if isinstance(args, dict) else {})
    return _fallback_summary(args if isinstance(args, dict) else {})
```

- [ ] **Step 4: 跑测试**

```bash
uv run pytest tests/unit/cli/test_render.py -v
```

Expected: 5 passed(4 new + 1 regression)。

- [ ] **Step 5: 全项目回归**

```bash
uv run pytest -q
```

Expected: 全绿。

- [ ] **Step 6: 提交**

```bash
git add src/agent_lg/cli/render.py tests/unit/cli/test_render.py
git commit -m "feat(cli): render — _format_tool_call_summary MCP branch (server: tool(arg=preview))"
```

---

### Task 13: `mcp/__init__.py` 追加 McpManager + 手测 + 收尾

Plan B 最后一步:公开 API 追加 `McpManager`;跑一遍手测确认端到端能用;更新 changelog/todo。

**Files:**
- Modify: `src/agent_lg/mcp/__init__.py` — `__all__` 加 `McpManager`
- Modify: `tests/unit/mcp/test_public_api.py` — 断言 10 个符号(9 → 10)

**Interfaces:**
- Produces: `from agent_lg.mcp import McpManager` 可用(Task 5 已用了但走的是内部 module import;这里正式在 __all__ 里挂上)

- [ ] **Step 1: 修 `test_public_api.py` 断言**

打开 `tests/unit/mcp/test_public_api.py`,把 `expected` 集合从 9 个改成 10 个:

```python
def test_public_api_exports_expected_symbols() -> None:
    import agent_lg.mcp as mod

    expected = {
        "McpClient",
        "McpManager",           # ← 新增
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
```

- [ ] **Step 2: 跑测试确认失败**

```bash
uv run pytest tests/unit/mcp/test_public_api.py -v
```

Expected: FAIL,因为 `McpManager` 未在 `__all__`。

- [ ] **Step 3: 改 `__init__.py`**

在 `src/agent_lg/mcp/__init__.py`,加 import 和 __all__:

```python
from agent_lg.mcp.manager import McpManager   # ← 新增

__all__ = [
    "McpClient",
    "McpManager",             # ← 新增(放在 McpClient 之后,按类别归类)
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

同时更新模块 docstring:

```python
"""agent-lg MCP (Model Context Protocol) 集成子系统。

Plan A 交付:配置加载、SDK 适配、transport 工厂、生命周期、日志、断线重连、
McpClient 单 server 完整生命周期。

Plan B 追加:McpManager 聚合多 client + 生命周期编排;tools/mcp_source.py
McpSource(不在此 __init__ 暴露 —— 它是 tools 层的实现细节)。

依赖方向规则:除 tools/mcp_source.py 和 cli/slash_mcp.py 外,禁止其他模块
import agent_lg.mcp 的内部子模块;所有外部消费只能从 agent_lg.mcp 顶层
拿 __all__ 列出的符号。
"""
```

- [ ] **Step 4: 跑测试**

```bash
uv run pytest tests/unit/mcp/test_public_api.py -v
```

Expected: 2 passed。

- [ ] **Step 5: 全项目回归**

```bash
uv run pytest -q
```

Expected: 全绿。总测试数应在 Plan A 基线 877 之上 +50~+60(Plan B 各 task 新增单元测试)。

- [ ] **Step 6: 手测 —— 起真 filesystem MCP server 走一遍 REPL 全链路**

```bash
# 建配置 + 启动
mkdir -p ~/.agent-lg
cat > ~/.agent-lg/mcp.json <<'EOF'
{
  "mcpServers": {
    "fs": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    }
  }
}
EOF

# 启 REPL(需要真实 LLM_API_KEY;至少能看到 banner + /mcp 命令能用)
uv run agent-lg
```

在 REPL 内至少验证:
1. 启动 banner 有 "✓ fs (14 tools)" 或类似
2. `/mcp` 打印 server 状态表
3. `/mcp logs fs` 打印(可能为空,取决于 filesystem server 有没有 stderr 输出)
4. `/mcp disable fs` 后再 `/mcp` 显示 fs 消失或标 disabled
5. `/mcp enable fs` + `/mcp reload fs` → 重新出现

若有 API key + 网络:让 LLM 调 mcp__fs__read_file 试一下,tool_call panel 应该显示 `fs: read_file(path=...)`。

**手测完成后**,清理配置文件避免污染下次开发:

```bash
rm ~/.agent-lg/mcp.json
rmdir ~/.agent-lg 2>/dev/null || true
```

- [ ] **Step 7: 提交 + 更新文档**

```bash
git add src/agent_lg/mcp/__init__.py tests/unit/mcp/test_public_api.py
git commit -m "feat(mcp): __init__ — export McpManager (Plan B public API closure)"
```

追加 `docs/changelog.md` 段(不写具体日期,让 implementer 用施工那天的日期):

```markdown
### MCP 集成 Plan B —— 装配 & CLI 接入(`feat/mcp-integration` 分支续 Plan A,共 <N> commits)

**里程碑**:REPL 启动就能看见 MCP banner 逐 server tick;LLM 能调 MCP tool(面板走 `<server>: <tool>(arg=...)` 摘要,错误带 `[MCP <server>]` 前缀);`/mcp reload github` 能单独重启;`--no-mcp` 逃生舱;`--mcp-debug` 展开 traceback。集成测试 + 端到端手测清单留 Plan C。

**架构**:`McpManager` 聚合多 `McpClient`,并行 start/stop;`tools/mcp_source.py::McpSource` 是 ToolSource 契约实现 + per-server timeout 查询;`tools/assembly.py` 分组 wrap timeout(内置+RAG 一批,MCP 逐个);`cli/banner.py` 用 `rich.live.Live` 逐 server tick;`cli/slash_mcp.py` 一个 `/mcp` 命令内部分派子命令。

**Plan A 遗留清理**:6 个 Minor findings + 3 个明确延期装配项(reconnect 装配到 client、Roots handler 注册、disconnect 后 status → disabled)在 Task 0 一次收干净。

**分支处置**:待 Plan C 完成集成测试 + 文档一起合入 main。
```

更新 `docs/todo.md`:把 "Plan B" 待办项移到"上一 phase";"Plan C" 保持在 TODO。

- [ ] **Step 8: 最终 commit + 分支状态**

```bash
git add docs/changelog.md docs/todo.md
git commit -m "docs(mcp): Plan B changelog + todo status update"
git log --oneline main..HEAD | wc -l   # 应比 Plan A 的 15 多 12-14 个 commit
```

---

## Plan B 完成态验证清单

Plan B 全部完工时,以下断言都应成立:

- [ ] `feat/mcp-integration` 分支上 commits 数 = Plan A(15)+ Plan B(约 14)= 29 左右
- [ ] `uv run pytest tests/unit/ -v` 全绿,MCP 相关测试从 Plan A 的 76 增到约 120+
- [ ] `uv run pytest -q` 项目全部测试绿
- [ ] `uv run agent-lg --no-mcp "hello"` 启动跳过 MCP,现有内置工具照常
- [ ] `uv run agent-lg` REPL 里 `/mcp` 打表(如配了 mcp.json)
- [ ] `grep -rn "from agent_lg.mcp" src/agent_lg/` 只在 `mcp/` 内 + `tools/mcp_source.py` + `cli/slash_mcp.py` + `cli/repl.py` + `cli/oneshot.py` + `cli/banner.py` + `tools/assembly.py` 出现(集中在装配 / CLI 两个入口面)
- [ ] `agent_lg.mcp.__all__` 精确 10 个符号

Plan B **不覆盖**(进 Plan C):
- ❌ 集成测试 `tests/integration/mcp/test_filesystem_e2e.py`(起真 filesystem server 自动化)
- ❌ 手测清单 10 条形式化(spec §6.3)
- ❌ README MCP 使用段
- ❌ Plan B 里手测走过的东西不算 automated,Plan C 补 `pytest.mark.integration` gate

## Self-Review

**1. Spec coverage(Plan B 范围内)**:

| Spec §2 / §3 / §5 / §8 Step | Plan B 对应 task |
|---|---|
| §2 `manager.py` McpManager 生命周期 | Task 1-4 |
| §2 `tools/mcp_source.py` McpSource + get_tool_timeout | Task 5 |
| §3.1 Settings 新增字段(3 个) | Task 7 |
| §3.2 CLI flag(3 个)| Task 8 |
| §3.3 assemble_tools 分组 wrap timeout 改造 | Task 6 |
| §3.4 REPL / oneshot 集成 | Task 9 |
| §4 Cancel 传播 | 无新代码(Plan A 已保 `asyncio.wait_for` + wrap_tool 兜底路径) |
| §5.2/5.3 错误处理(banner + slash 输出层)| Task 10 + 11 |
| §6.3 手测清单 | Task 13 Step 6(部分)+ Plan C(完整清单) |
| §决策 15 Banner(中等详细 Rich Live)| Task 10 |
| §决策 16 Slash 命令集 | Task 11 |
| §决策 8 Timeout(mcp_timeout_default_sec 新字段 + per-server 覆盖)| Task 7 + Task 5-6 |
| Roots handler 注册 | Task 0(明确延期装配项) |
| reconnect_with_backoff 装配到 client | Task 0(明确延期装配项) |
| Plan A 6 个 Minor findings 清理 | Task 0 |

**Spec §5.3 里"session 中途断线 → 重连(remote)"**:Plan B Task 0 在 `McpClient.connect` 首连失败装了 backoff,但**运行中途 session 断线的自动重连**没做 —— 那需要在 `_call_tool_impl` 或独立 heartbeat 检测,是更大的工作,归 Plan C 或 Future Work。Plan B 完工后,运行中断线会抛 `ToolError("[MCP <name>] {exc}")`,LLM 下轮尝试;下次 `/mcp reload <name>` 用户手动恢复。这在 spec §决策 11 里也是"reconnect 是首连场景"的语义。

**Spec §决策 14"健康检查:不做"**:Plan B 遵循,不加定期 ping。

**2. Placeholder scan**:

搜了一遍 plan 全文:无 "TBD" / "fill in details" / "similar to Task N"。每个 code 步骤都给了完整代码块。Task 13 Step 7 里的 changelog 段落写\"用施工那天的日期\"是 implementer 显式的指令,不是 placeholder。

Task 0 Step 11 提到"若 SDK 不暴露 Roots handler API,退化为 log warning" —— 是**分支决策指引**,不是 placeholder;test 里给了具体断言。

**3. Type consistency**:

- `McpManager` 构造签名:Task 1 定义,Task 3/4 使用一致(`settings: Settings, cli_config_path: Path | None = None`,`client_factory` 关键字)
- `progress_cb` 签名 `(event_type: str, server_name: str, payload: dict[str, object]) -> None`:Task 1 定义,Task 10 消费(banner)一致
- `McpSource.get_tool_timeout(name: str, default: float) -> float`:Task 5 定义,Task 6 消费(assembly)一致
- `settings.mcp_timeout_default_sec` 是 `int`,Task 6 里用 `float(settings.mcp_timeout_default_sec)` 转成 float — 保持类型一致
- `list_servers() -> list[ServerStateSnapshot]`:Task 2 定义,Task 11 消费(slash_mcp)一致
- `tail_logs(name: str, lines: int = 200) -> str`:Task 4 定义,Task 11 消费一致
- `reload(name: str | None = None) -> None`:Task 3 定义,Task 11 消费一致

一致性检查通过。

## 执行手法(推荐)

- 逐 task 用 `superpowers:subagent-driven-development` 派 subagent
- Task 0 特殊,是 Plan A 尾巴清扫 + 3 个装配 —— 建议一个 subagent 一次完成,不再拆细;若 subagent 反馈"太大",拆成 Task 0a(minor 清理)+ Task 0b(Roots + reconnect + disabled)
- Task 9-10 是 REPL 集成入口层,涉及现有代码微创手术;建议这两个用能力更强的 subagent(现有代码理解需要读 30-50 行上下文)
- Task 11 Slash 是 UI 层,验证方式是 mock console 输出字符串,单元测试即可

## 与 Plan C 的接壤点

**Plan B → Plan C 的固定契约**(Plan C 消费):
- `agent_lg.mcp.__all__` 里 10 个符号
- CLI flag:`--no-mcp` / `--mcp-config` / `--mcp-debug`
- Slash 命令:`/mcp` / `reload` / `enable` / `disable` / `logs`
- Banner UX:Rich Live 逐 server tick;失败短消息;debug 展开
- Settings:`mcp_enabled` / `mcp_timeout_default_sec` / `mcp_debug`
- `.agent-lg/mcp.json` 三层配置(user / project / cli)

**Plan C 会做**:
- `tests/integration/mcp/test_filesystem_e2e.py` 起真 filesystem server
- 手测清单 10 条形式化 + `pytest.mark.integration` gate
- README 加 MCP 使用段
- `docs/changelog.md` 补条目
- 潜在:运行中断线自动重连(如果 Plan B 手测发现真的很痛)

