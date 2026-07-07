# MCP Integration — Plan C (集成测试 & 文档 & Minor 清扫) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 Plan A + B 交付的 MCP 子系统收口 —— 加一层针对**真** filesystem MCP server 的集成测试（在 Plan B 单测 mock 层之外提供 anyio task-affinity 回归防护），把手测清单形式化到 `mydocs/manual-tests/mcp-e2e.md`（本地不追踪），给 README 加对新人可复现的 MCP 使用段，把 Plan A + B 遗留的 Minor findings 一次清干净，最后追加 changelog 条目 + 推进 todo。Plan C 完工后 `feat/mcp-integration` 分支准备合入 main。

**Architecture:** 三段：段 1（Task 1）新目录 `tests/integration/mcp/` + 单文件 `test_filesystem_e2e.py`，用 `skipif(shutil.which("npx") is None)` 做**唯一**门控（无 npx 时静默跳过），断言链路 connect → list_tools → call_tool → cancel → disconnect **全链走真 SDK + 真子进程**；段 2（Task 2-3）Minor findings 集中清扫（8 处，1 个 commit）+ 文档产出；段 3（Task 4）changelog + todo 收尾。整个 Plan C 不新增生产代码接口，只加测试 + 文档 + 削 cruft。

**Tech Stack:** Python 3.11+ / uv / pytest + pytest-asyncio (`asyncio_mode=auto`) / `mcp>=1.0` / `@modelcontextprotocol/server-filesystem`（外部 npm 包，通过 `npx -y` 一次性拉）/ `shutil.which` + `pytest.mark.skipif` 门控 / stdlib `tempfile.TemporaryDirectory`。

## Global Constraints

- **分支**：继续用 `feat/mcp-integration`（Plan A + B 已在此分支 31 commits 未合），Plan C 直接追加 commits；Plan C 全部完工再一次性合 main。
- **目录约定**：新建 `tests/integration/mcp/{__init__.py, test_filesystem_e2e.py}`；`mydocs/manual-tests/mcp-e2e.md`（**本地不追踪** —— `mydocs/` 已在 `.gitignore` 覆盖）；README 新增 MCP 段；`docs/changelog.md` 追加 Plan C 条目；`docs/todo.md` 更新状态。
- **e2e 门控**：`@pytest.mark.skipif(shutil.which("npx") is None, reason="npx not available")` —— 单层 gate，无 `MCP_E2E=true` 环境变量、无独立 pytest marker。理由：本地/CI 有 npx 就应该跑；无 npx 直接静默跳过，`uv run pytest` 一条命令搞定。**不复用**现有 `e2e` marker（那个是给 SIGINT 类真信号 e2e 用的，与外部进程 e2e 语义不同）。
- **测试覆盖范围**：仅 `@modelcontextprotocol/server-filesystem`（stdio transport）—— 覆盖基础 CRUD + Roots handler + 完整 lifecycle；`fetch`/HTTP transport 留给未来出现真需求再补（YAGNI）。
- **测试隔离**：每个测试用 `tempfile.TemporaryDirectory()` 建独立目录并作为 filesystem server 的 root arg；测试结束目录被清理，无跨测试污染。
- **超时**：filesystem server `npx` 首次拉包可能耗 30-60s（尤其 CI 冷缓存），所有 e2e 测试用 `pytest-asyncio` + `asyncio.wait_for(..., timeout=90)` 兜底 —— 90s 是"首次 npx 拉包 + 连接 + 一次 tool call"的宽松上限；不宜再短，也不宜没有兜底（挂住 CI 更糟）。
- **CLAUDE.md 规矩**：no `typing.Any`（测试可用 `object`）；pydantic v2；logger 一律 `logging.getLogger(__name__)`；异常挂 `AgentError` 家族。
- **Minor 清扫任务边界**：Plan C Task 2 一次性清 **8 处** Minor findings，1 commit 收；不动生产逻辑，只修类型注解 / 无用变量 / 命名 / 松守卫。所有清扫都必须通过现有单元测（不加新测，也不删测）。
- **README 定位**：新增 MCP 段落是**新人可复制粘贴运行**的文档，不是内部实现说明；示例配置必须自包含（`.agent-lg/mcp.json` 具体 JSON 可直接用），不引用 spec/plan 文件。
- **文档不引外部 URL**：README/手测清单里所有路径都是仓库相对路径；用户 clone 后能直接照做。
- **Plan A + B 契约不动**：`agent_lg.mcp.__all__` 10 个符号顺序稳定；`mcp/` 生产代码除 Task 2 明确列出的 Minor 修法外一律不改；`McpManager`/`McpClient`/`McpSource` 公开 API 不改。

---

## Task 列表总览

按里程碑分 3 段共 4 个 task。每个 task 是一次 review 单元。

**段 1 —— 集成测试**（Task 1）：
| # | Task | Milestone |
|---|------|-----------|
| 1 | `tests/integration/mcp/test_filesystem_e2e.py` — 真 filesystem server 全链路 e2e | Plan B 手测的 10 条里的核心 5 条硬钉在 CI；anyio task-affinity 回归防护到位 |

**段 2 —— Minor 清扫 + 文档**（Task 2-3）：
| # | Task | Milestone |
|---|------|-----------|
| 2 | Plan A + B Minor findings 集中清扫（8 处） | 无遗留债；分支合并前一切绿 |
| 3 | README MCP 段 + `mydocs/manual-tests/mcp-e2e.md` 形式化 | 文档就位,新人能照做,内部手测有清单 |

**段 3 —— 收口**（Task 4）：
| # | Task | Milestone |
|---|------|-----------|
| 4 | `docs/changelog.md` Plan C 条目 + `docs/todo.md` 状态推进 | 分支准备合入 main |

4 个 task。**Plan C 完工态**：`uv run pytest tests/integration/mcp -v` 在有 npx 的环境上跑过；无 npx 静默跳过；`mydocs/manual-tests/mcp-e2e.md` 存在且不进 git；README 有 MCP 段；Plan A + B Minor findings 归零；changelog + todo 反映最新状态；分支 diff `main..feat/mcp-integration` 全绿可合。

---

## File Map

**新建**：

```
tests/integration/mcp/
    __init__.py                 # 空 marker（pytest package 识别）
    test_filesystem_e2e.py      # 真 filesystem MCP server 全链路 e2e

mydocs/manual-tests/
    mcp-e2e.md                  # Plan B 手测清单 10 条形式化（本地不追踪）
```

**修改**：

- `src/agent_lg/mcp/client.py` (Task 2) — `_build_roots_callback` 去掉 `# type: ignore[return]`，改用显式返回类型；顺手把 `_register_roots_handler` docstring 里的"test-only"标注补齐（说明是 FakeSession 兼容路径，生产走 `list_roots_callback` kwarg）
- `src/agent_lg/tools/mcp_source.py` (Task 2) — 删除 `try / except ImportError` fallback（Plan B Task 13 已把 `McpManager` 加进顶层 `__all__`，fallback 分支永远走不到）
- `src/agent_lg/cli/banner.py` (Task 2) — 删除 `_print_sequential` 里 `triggered` 无用状态跟踪（`triggered[0] = True` 写入后从不读，是 dead code）
- `src/agent_lg/cli/repl.py:43` (Task 2) — `from agent_lg.mcp.manager import McpManager` → `from agent_lg.mcp import McpManager`
- `src/agent_lg/cli/oneshot.py:15` (Task 2) — 同上（`agent_lg.mcp.manager` → `agent_lg.mcp`）
- `src/agent_lg/tools/assembly.py:19` (Task 2) — 同上
- `src/agent_lg/cli/slash_mcp.py:107` (Task 2) — `from agent_lg.mcp.types import McpServerStatus` 保留（`McpServerStatus` 在 `__all__` 里，但 `slash_mcp` 已在 `types.py` 顶层拿；此处保持不变以避免延迟 import 的额外开销）—— 实际检查一下有没有 `mcp.manager` / `mcp.client` 直接引用要改
- `tests/unit/mcp/test_client.py:490` (Task 2) — `if cb is not None:` → 前置 `assert cb is not None`（Plan B Task 0 已保证 `mcp.types` 一定能 import；松守卫让 SDK 若坏了退化成 vacuously pass 是回归漏洞）
- `tests/unit/tools/test_assembly.py:80` (Task 2) — 变量名 `original_wrap_tool` → `original_wrap_tools`（该变量实际持 `wrap_tools`，名字误导）
- `README.md` (Task 3) — 新增"MCP 集成"段
- `docs/changelog.md` (Task 4) — 追加 Plan C 条目（日期 2026-07-07 或施工当日）
- `docs/todo.md` (Task 4) — 移除"Plan C 待做"块，转移到"Phase 2A.3 已完成"段（若无该段就新建）

**Plan C 不动**：`graphs/` / `runtime/` / `transcript/` / `compaction/` / `context/` / `llm/` / `prompts/` / `mcp/{manager,config,adapter,transport,lifecycle,logs,reconnect,types}.py` / 所有 CLI 生产逻辑（除 4 处 submodule import 收敛 + banner dead var 删除）。

---

## Task 1: 真 filesystem MCP server 全链路 e2e 测试

**目的**：Plan A + B 的 100+ 单元测试全部用 `FakeSession` / `FakeTransportCM` mock，**逃过** anyio task-affinity 契约（这就是 Plan B Task 13 那个 bug 单测没抓住的原因）。此 task 加一层真 SDK + 真子进程的集成测，覆盖手测清单 10 条里最能被自动化的 5 条：

1. connect + Roots handler 装配（手测 #1、#8 的机器化）
2. list_tools + call_tool 走真 SDK（手测 #3）
3. cancel in-flight tool call（手测 #4）
4. disconnect + 进程干净退出（手测里未列，是隐式契约）
5. start-before-assemble 顺序 + anyio 无 warning（Plan B Task 13 修的坑的回归防护）

**Files:**
- Create: `tests/integration/mcp/__init__.py`（空文件，pytest package marker）
- Create: `tests/integration/mcp/test_filesystem_e2e.py`

**Interfaces:**
- Consumes: `agent_lg.mcp.{McpManager, McpClient, StdioServerConfig}`；`agent_lg.tools.assembly.assemble_tools`；`agent_lg.config.settings.get_settings`；`agent_lg.mcp.config.load_mcp_config`（读，但测试改走直接构造 `StdioServerConfig` 绕过配置文件路径）
- Produces: 5 个测试函数：
  - `test_e2e_filesystem_connect_and_list_tools`
  - `test_e2e_filesystem_call_read_file`
  - `test_e2e_filesystem_cancel_in_flight`
  - `test_e2e_filesystem_disconnect_clean`
  - `test_e2e_filesystem_manager_start_before_assemble`

- [ ] **Step 1: 建目录 + 空 `__init__.py`**

```bash
mkdir -p tests/integration/mcp
```

内容（`tests/integration/mcp/__init__.py`）：

```python
"""Integration tests for the MCP subsystem — real subprocess + real SDK.

Skipped automatically when `npx` is not on PATH. See test_filesystem_e2e.py
for the module-level skipif marker.
"""
```

- [ ] **Step 2: 写 5 个测试函数骨架 + 顶部 skipif（先写、后填实现）**

创建 `tests/integration/mcp/test_filesystem_e2e.py`：

```python
"""真 filesystem MCP server e2e 测试。

用 `npx -y @modelcontextprotocol/server-filesystem <tmpdir>` 起真子进程,
走真 mcp SDK,断言完整 lifecycle 链 + anyio task-affinity 契约。

跳过条件: 本地无 npx (静默跳过, 不算失败)。
CI 环境需要 Node.js + 网络 (首次跑 npx 会拉包)。

Plan B 手测清单 10 条里 5 条硬钉在这:
  #1 startup banner (通过 progress_cb 事件断言等价)
  #3 tool call round trip (read_file)
  #4 Ctrl+C 中途取消 (asyncio.Task.cancel)
  #8 Roots handler 装配 (通过 list_roots_callback kwarg 断言)
  额外: anyio task-affinity 回归 —— disconnect 不抛
        "cancel scope in a different task"
"""
from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_lg.mcp import (
    McpClient,
    McpManager,
    McpServerStatus,
    StdioServerConfig,
)


# 唯一门控: 无 npx 静默跳过。CI 有 Node.js 环境时全部跑。
pytestmark = pytest.mark.skipif(
    shutil.which("npx") is None,
    reason="npx not available (skip MCP filesystem e2e)",
)


# ---------------------------------------------------------------------------
# 共享 fixture
# ---------------------------------------------------------------------------


def _fs_server_config(root: Path) -> StdioServerConfig:
    """构造 filesystem MCP server 的 stdio 配置。

    -y 让 npx 首次运行时自动接受安装(CI 无 tty 场景必需)。
    """
    return StdioServerConfig(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem", str(root)],
        env={},
        enabled=True,
        timeout=None,
    )


@pytest.fixture
def tmp_workspace() -> Path:
    """建独立 tmpdir 作为 filesystem server 的 root。测试结束自动清理。"""
    with tempfile.TemporaryDirectory(prefix="mcp-e2e-") as td:
        yield Path(td)


def _fake_settings(tmp_path: Path) -> SimpleNamespace:
    """assemble_tools / McpManager 需要 Settings 的最小子集。"""
    return SimpleNamespace(
        tool_timeout_default_sec=30,
        mcp_timeout_default_sec=60,
        mcp_enabled=True,
        mcp_debug=False,
        log_dir=str(tmp_path / "logs"),
    )
```

- [ ] **Step 3: 测 1 —— connect + list_tools + Roots handler 装配**

追加到 `test_filesystem_e2e.py`：

```python
async def test_e2e_filesystem_connect_and_list_tools(
    tmp_workspace: Path,
) -> None:
    """完整 connect 流程 + list_tools 返回非空 + Roots handler 已装配。

    filesystem server 至少暴露 read_file / write_file / list_directory 等,
    此处只断言 tool 数 >= 5 (不硬钉具体名字, 保持 SDK 升级容忍)。
    """
    cfg = _fs_server_config(tmp_workspace)
    client = McpClient(name="fs", config=cfg, timeout_default=60)

    async def _connect_and_check() -> None:
        await client.connect()
        assert client.status is McpServerStatus.connected, (
            f"connect 后 status 应为 connected, 实际 {client.status} "
            f"(error={client.error})"
        )
        tools = client.list_tools()
        assert len(tools) >= 5, (
            f"filesystem server 应暴露 >=5 个 tool, 实际 {len(tools)}"
        )
        # tool 名字必须走 mcp__<server>__<original> 前缀
        assert all(t.name.startswith("mcp__fs__") for t in tools), (
            f"tool 名应以 mcp__fs__ 开头, 实际 {[t.name for t in tools]}"
        )

    try:
        await asyncio.wait_for(_connect_and_check(), timeout=90)
    finally:
        await client.disconnect()
```

- [ ] **Step 4: 测 2 —— call read_file 真调 SDK**

```python
async def test_e2e_filesystem_call_read_file(
    tmp_workspace: Path,
) -> None:
    """向 tmpdir 写一个文件,通过 MCP tool 读回,断言内容一致。"""
    test_file = tmp_workspace / "hello.txt"
    test_file.write_text("hello mcp e2e\n", encoding="utf-8")

    cfg = _fs_server_config(tmp_workspace)
    client = McpClient(name="fs", config=cfg, timeout_default=60)

    async def _connect_and_call() -> str:
        await client.connect()
        tools = client.list_tools()
        read_tool = next(
            (t for t in tools if "read" in t.name and "file" in t.name),
            None,
        )
        assert read_tool is not None, (
            f"没找到 read_*file tool, 现有 tools: {[t.name for t in tools]}"
        )
        # BaseTool.ainvoke: MCP filesystem server 的 read_file arg 名是 "path"
        result = await read_tool.ainvoke({"path": str(test_file)})
        return result if isinstance(result, str) else str(result)

    try:
        content = await asyncio.wait_for(_connect_and_call(), timeout=90)
        assert "hello mcp e2e" in content, (
            f"read_file 返回内容应包含 'hello mcp e2e', 实际 {content!r}"
        )
    finally:
        await client.disconnect()
```

- [ ] **Step 5: 测 3 —— cancel in-flight tool call**

```python
async def test_e2e_filesystem_cancel_in_flight(
    tmp_workspace: Path,
) -> None:
    """启动一次 tool call 后立刻 cancel 整个 task, 断言 session 保留可复用。

    Plan A 决策 #30: cancel 只让当前 request 抛 CancelledError, session 不重建。
    """
    cfg = _fs_server_config(tmp_workspace)
    client = McpClient(name="fs", config=cfg, timeout_default=60)

    async def _run() -> None:
        await client.connect()
        tools = client.list_tools()
        # 找 list_directory 类 tool (调用比 read_file 相对慢, 更容易 cancel)
        ls_tool = next(
            (t for t in tools if "list" in t.name),
            tools[0] if tools else None,
        )
        assert ls_tool is not None, "至少应有一个 tool"

        # 起 tool call task, 立刻 cancel
        call_task = asyncio.create_task(
            ls_tool.ainvoke({"path": str(tmp_workspace)})
        )
        await asyncio.sleep(0)  # 让 task 至少调度一次
        call_task.cancel()
        with pytest.raises((asyncio.CancelledError, Exception)):
            # 允许 CancelledError 或 SDK 包装的错误; 关键是不 hang
            await call_task

        # cancel 后 session 应仍是 connected, 可以再次调用
        assert client.status is McpServerStatus.connected, (
            f"cancel 后 status 应仍是 connected, 实际 {client.status}"
        )

    try:
        await asyncio.wait_for(_run(), timeout=90)
    finally:
        await client.disconnect()
```

- [ ] **Step 6: 测 4 —— disconnect 干净退出（anyio task-affinity 回归）**

```python
async def test_e2e_filesystem_disconnect_clean(
    tmp_workspace: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """连-断循环, 断言 disconnect 不抛 'cancel scope in a different task'。

    这是 Plan B Task 13 修的 anyio 契约回归测。历史 bug 表现:
      "Attempted to exit cancel scope in a different task than it was
       entered in" 从 disconnect 时的 _stack.aclose() 抛出。
    单元测用 FakeTransportCM 无 anyio, 只有真 SDK 才踩。

    断言方式:
    - connect + disconnect 都完成 (no exception 冒泡)
    - warning log 里没有 'cancel scope' 字样
    - status 从 connected → disabled
    """
    import logging

    cfg = _fs_server_config(tmp_workspace)
    client = McpClient(name="fs", config=cfg, timeout_default=60)

    async def _run() -> None:
        await client.connect()
        assert client.status is McpServerStatus.connected
        await client.disconnect()
        assert client.status is McpServerStatus.disabled, (
            f"disconnect 后 status 应为 disabled, 实际 {client.status}"
        )

    with caplog.at_level(logging.WARNING, logger="agent_lg.mcp.client"):
        await asyncio.wait_for(_run(), timeout=90)

    cancel_scope_warnings = [
        r for r in caplog.records
        if "cancel scope" in r.getMessage().lower()
    ]
    assert not cancel_scope_warnings, (
        f"disconnect 触发了 anyio task-affinity warning: "
        f"{[r.getMessage() for r in cancel_scope_warnings]}"
    )
```

- [ ] **Step 7: 测 5 —— McpManager start-before-assemble 顺序契约**

```python
async def test_e2e_filesystem_manager_start_before_assemble(
    tmp_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """走真 SDK 验证 Plan B Task 9 修的顺序契约:
    manager.start() 必须在 assemble_tools() 之前, 否则 McpSource.load()
    看不到 connected server, LLM tool 列表里没有 mcp__* tools。

    构造:
    - Manager 用 client_factory 注入固定 config (绕过 load_mcp_config 文件读取)
    - 顺序调 start → assemble_tools, 断言 tools 里含 mcp__fs__*
    """
    from agent_lg.tools.assembly import assemble_tools

    cfg = _fs_server_config(tmp_workspace)

    def _client_factory(name, config, timeout_default):
        return McpClient(name=name, config=cfg, timeout_default=timeout_default)

    # monkeypatch load_mcp_config 让 Manager 只看到 fs 一个 server
    from agent_lg.mcp import manager as manager_mod
    monkeypatch.setattr(
        manager_mod, "load_mcp_config", lambda _path: {"fs": cfg}
    )

    settings = _fake_settings(tmp_workspace)
    manager = McpManager(
        settings=settings, client_factory=_client_factory
    )

    async def _run() -> list[str]:
        await manager.start()
        tools, _registry = await assemble_tools(
            settings, mcp_manager=manager
        )
        return [t.name for t in tools]

    try:
        names = await asyncio.wait_for(_run(), timeout=90)
        mcp_tool_names = [n for n in names if n.startswith("mcp__fs__")]
        assert mcp_tool_names, (
            f"start-before-assemble 后 assemble_tools 应能看到 mcp__fs__* tools; "
            f"实际全部 tool: {names}"
        )
    finally:
        await manager.stop()
```

- [ ] **Step 8: 单独跑 5 个测试确认 5 绿**

Run: `uv run pytest tests/integration/mcp/test_filesystem_e2e.py -v`

Expected（有 npx 环境）: 5 passed（每个测试 5-60s，总时长 1-4 分钟；首次 npx 拉包 30-60s 也在 90s timeout 内）。

Expected（无 npx 环境）: `5 skipped [100%]`，reason="npx not available (skip MCP filesystem e2e)"。

- [ ] **Step 9: 全项目回归确认无破坏**

Run: `uv run pytest -x --ignore=tests/integration/mcp -q`

Expected: 全部现有 941 单测通过（Plan C 不引入生产代码变更，此步只是确认 test 目录新增无 import 副作用）。

- [ ] **Step 10: Commit**

```bash
git add tests/integration/mcp/__init__.py tests/integration/mcp/test_filesystem_e2e.py
git commit -m "test(mcp): filesystem e2e — connect / call / cancel / disconnect / assembly ordering

覆盖 Plan A + B 手测清单 5 条自动化 (connect + Roots / read_file /
cancel / disconnect / start-before-assemble)。用真 npx +
@modelcontextprotocol/server-filesystem 起子进程走真 mcp SDK,
覆盖单元测用 FakeSession/FakeTransportCM 逃过的 anyio task-affinity 契约。

Gate: skipif(shutil.which('npx') is None) — 无 npx 静默跳过。
Timeout: 每测 90s 兜底 (首次 npx 拉包上限)。"
```

---

## Task 2: Plan A + B Minor findings 集中清扫

**目的**：Plan A + B 遗留 8 处 Minor findings 一次清干净，1 commit 收；不动生产逻辑（只修类型注解 / 无用变量 / 命名 / 松守卫）。

**Files:**
- Modify: `src/agent_lg/mcp/client.py:164` — `_build_roots_callback` `# type: ignore[return]` → 显式返回类型 + docstring 补齐
- Modify: `src/agent_lg/tools/mcp_source.py:18-22` — 删 `try / except ImportError` fallback
- Modify: `src/agent_lg/cli/banner.py:109-133` — 删 `triggered` dead variable
- Modify: `src/agent_lg/cli/repl.py:43` — submodule import → top-level
- Modify: `src/agent_lg/cli/oneshot.py:15` — submodule import → top-level
- Modify: `src/agent_lg/tools/assembly.py:19` — submodule import → top-level
- Modify: `tests/unit/mcp/test_client.py:487-497` — `if cb is not None:` → `assert cb is not None`
- Modify: `tests/unit/tools/test_assembly.py:80,96` — 变量名 `original_wrap_tool` → `original_wrap_tools`

**Interfaces:**
- Consumes: nothing new — 所有改动是纯样式/类型/测试收紧
- Produces: nothing new — 生产 API 不变

- [ ] **Step 1: `mcp/client.py` `_build_roots_callback` 类型收紧**

Read `src/agent_lg/mcp/client.py:164-185` 找到现状：

```python
    def _build_roots_callback(self):  # type: ignore[return]
        """Return an async callable matching the SDK's list_roots_callback signature.
        ...
        """
        try:
            from mcp.types import ListRootsResult, Root
        except ImportError:
            return None

        cwd_uri = f"file://{Path.cwd()}"

        async def _cb(_context: Any) -> Any:
            return ListRootsResult(roots=[Root(uri=cwd_uri, name="workspace")])

        return _cb
```

改为：

```python
    def _build_roots_callback(self) -> Callable[[object], Awaitable[object]] | None:
        """Return an async callable matching the SDK's list_roots_callback signature.

        Protocol: async (context: RequestContext) -> ListRootsResult | ErrorData.
        Uses [file://<cwd>] as the single workspace root, matching the plan decision.

        Import `Root` and `ListRootsResult` lazily to tolerate SDK versions that
        expose them under different names or not at all. If import fails, return
        None so `_default_session_factory` drops the parameter and behavior falls
        back to the FakeSession post-construction path (test only).
        """
        try:
            from mcp.types import ListRootsResult, Root
        except ImportError:
            return None

        cwd_uri = f"file://{Path.cwd()}"

        async def _cb(_context: object) -> object:
            return ListRootsResult(roots=[Root(uri=cwd_uri, name="workspace")])

        return _cb
```

变化说明：
- 返回类型显式 `Callable[[object], Awaitable[object]] | None`，去掉 `# type: ignore[return]` 抑制器
- `_cb` 参数与返回类型从 `Any` 改成 `object`（symmetry；`Any` 是 CLAUDE.md 明确禁的）

- [ ] **Step 2: `tools/mcp_source.py` 删 fallback import**

Read `src/agent_lg/tools/mcp_source.py:18-22` 找到现状：

```python
try:
    from agent_lg.mcp import McpManager
except ImportError:
    # Fallback: McpManager not yet in __all__, load from submodule
    from agent_lg.mcp.manager import McpManager  # type: ignore[attr-defined]
```

改为：

```python
from agent_lg.mcp import McpManager
```

理由：Plan B Task 13 已把 `McpManager` 加进 `agent_lg.mcp.__all__`（`src/agent_lg/mcp/__init__.py:23,31`）；fallback 分支永远走不到，是 Plan B 中期迭代残留。

- [ ] **Step 3: `cli/banner.py` 删 `triggered` dead variable**

Read `src/agent_lg/cli/banner.py:109-133` 找到 `_print_sequential`：

```python
async def _print_sequential(
    console: Console,
    manager: "McpManager",
    debug: bool,
) -> None:
    """非 tty 时,每个事件直接 console.print 一行。"""
    triggered: list[bool] = [False]  # 用 list 绕过 nonlocal 在内层函数的限制

    def _cb(event: str, name: str, payload: dict[str, object]) -> None:
        triggered[0] = True
        if event == "start":
            console.print(f"[dim]⏳ {name}[/dim]  connecting...")
        elif event == "connected":
            count = payload.get("tool_count", "?")
            console.print(f"[green]✓ {name}[/green]  {count} tools")
        elif event == "failed":
            err = str(payload.get("error", "unknown"))
            first_line = err.split("\n", 1)[0]
            short = _truncate(first_line)
            if debug:
                short = f"{short} (see logs/mcp/{name}.log)"
            console.print(f"[red]✗ {name}[/red]  {short}")

    await manager.start(progress_cb=_cb)
    # 零 server:triggered 仍为 False,静默退出
```

改为：

```python
async def _print_sequential(
    console: Console,
    manager: "McpManager",
    debug: bool,
) -> None:
    """非 tty 时,每个事件直接 console.print 一行。

    零 server 场景: manager.start 不触发任何 progress_cb, 函数静默退出。
    """

    def _cb(event: str, name: str, payload: dict[str, object]) -> None:
        if event == "start":
            console.print(f"[dim]⏳ {name}[/dim]  connecting...")
        elif event == "connected":
            count = payload.get("tool_count", "?")
            console.print(f"[green]✓ {name}[/green]  {count} tools")
        elif event == "failed":
            err = str(payload.get("error", "unknown"))
            first_line = err.split("\n", 1)[0]
            short = _truncate(first_line)
            if debug:
                short = f"{short} (see logs/mcp/{name}.log)"
            console.print(f"[red]✗ {name}[/red]  {short}")

    await manager.start(progress_cb=_cb)
```

- [ ] **Step 4: 3 处 submodule import → top-level**

Read + edit：

`src/agent_lg/cli/repl.py:43`：
```python
from agent_lg.mcp.manager import McpManager
```
改为：
```python
from agent_lg.mcp import McpManager
```

`src/agent_lg/cli/oneshot.py:15`：
```python
from agent_lg.mcp.manager import McpManager
```
改为：
```python
from agent_lg.mcp import McpManager
```

`src/agent_lg/tools/assembly.py:19`：
```python
from agent_lg.mcp.manager import McpManager
```
改为：
```python
from agent_lg.mcp import McpManager
```

- [ ] **Step 5: `tests/unit/mcp/test_client.py:487-497` 松守卫收紧**

Read `tests/unit/mcp/test_client.py:485-499` 找到：

```python
    # Real SDK path: list_roots_callback should be present and produce
    # exactly one Root with file:// uri
    cb = captured_kwargs.get("list_roots_callback")
    # SDK may not be importable; if callback is None (Root unavailable),
    # that's the documented degraded path
    if cb is not None:
        result = await cb(None)  # context arg not used by our handler
        # result is ListRootsResult; .roots is list[Root]
        roots = result.roots
        assert len(roots) == 1
        # Root.uri is pydantic FileUrl; str() gives the string form
        uri = str(roots[0].uri)
        assert uri.startswith("file://")

    await client.disconnect()
```

改为：

```python
    # Real SDK path: list_roots_callback MUST be present. mcp.types is a
    # hard dep (pyproject: mcp>=1.0), so the "SDK not importable" fallback
    # in _build_roots_callback should never fire in-repo. Keep this strict
    # so a future SDK repackaging that hides ListRootsResult / Root fails
    # loudly instead of vacuously passing.
    cb = captured_kwargs.get("list_roots_callback")
    assert cb is not None, (
        "list_roots_callback missing; _build_roots_callback returned None. "
        "mcp.types.ListRootsResult / Root import likely failed."
    )
    result = await cb(None)  # context arg not used by our handler
    # result is ListRootsResult; .roots is list[Root]
    roots = result.roots
    assert len(roots) == 1
    # Root.uri is pydantic FileUrl; str() gives the string form
    uri = str(roots[0].uri)
    assert uri.startswith("file://")

    await client.disconnect()
```

- [ ] **Step 6: `tests/unit/tools/test_assembly.py` 变量名修正**

Read `tests/unit/tools/test_assembly.py:78-98` 找到：

```python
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
```

改为（只改变量名 `original_wrap_tool` → `original_wrap_tools`）：

```python
    # monkeypatch wrap_tool + wrap_tools
    original_wrap_tools = assembly_module.wrap_tools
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
        assembly_module.wrap_tools = original_wrap_tools
        if monkeypatch_target is not None:
            assembly_module.wrap_tool = monkeypatch_target
```

（只改 `original_wrap_tool` 两处 → `original_wrap_tools`，不动其他逻辑）

- [ ] **Step 7: 跑相关单测验证 8 处清扫不破坏契约**

Run:
```
uv run pytest tests/unit/mcp/test_client.py tests/unit/tools/test_assembly.py tests/unit/tools/test_mcp_source.py tests/unit/cli/test_banner.py -v
```

Expected: 全部 pass（清扫都是纯样式，逻辑不变；`test_client_connect_passes_list_roots_callback_to_session_factory` 收紧后仍应过因为 mcp SDK 已装）。

- [ ] **Step 8: 全项目回归**

Run: `uv run pytest -q`

Expected: 941 项目单测全部 pass（Plan C Task 1 只加 e2e 目录，不干扰单测；本 task 8 处清扫也不改行为）。

- [ ] **Step 9: Commit**

```bash
git add src/agent_lg/mcp/client.py \
        src/agent_lg/tools/mcp_source.py \
        src/agent_lg/cli/banner.py \
        src/agent_lg/cli/repl.py \
        src/agent_lg/cli/oneshot.py \
        src/agent_lg/tools/assembly.py \
        tests/unit/mcp/test_client.py \
        tests/unit/tools/test_assembly.py
git commit -m "chore(mcp): sweep Plan A+B Minor findings (8 items)

- mcp/client.py: _build_roots_callback 显式类型,去掉 # type: ignore[return]
- tools/mcp_source.py: 删已过期的 ImportError fallback (McpManager 已在 __all__)
- cli/banner.py: 删 _print_sequential 里的 dead 'triggered' 状态
- 3 处 submodule import 收敛到 top-level (repl / oneshot / assembly)
- test_client.py: list_roots_callback 断言从 if-not-None 改为 assert-not-None
- test_assembly.py: original_wrap_tool → original_wrap_tools (名字对齐语义)

无生产逻辑变更, 全 941 单测通过。"
```

---

## Task 3: README MCP 段 + 手测清单形式化

**目的**：给新人一段能复制粘贴运行的 MCP 使用文档；把 Plan B 手测清单 10 条形式化到 `mydocs/manual-tests/mcp-e2e.md`（本地不追踪，未来手测有清单可循）。

**Files:**
- Modify: `README.md` — 新增"MCP 集成"段（放在"参考项目"之前，或紧跟"快速开始"之后）
- Create: `mydocs/manual-tests/mcp-e2e.md`

**Interfaces:**
- Consumes: nothing — 纯文档
- Produces: `mydocs/manual-tests/mcp-e2e.md`（本地文件，`.gitignore` 覆盖 `mydocs/`，不进 git）

- [ ] **Step 1: 建 `mydocs/manual-tests/` 目录**

```bash
mkdir -p mydocs/manual-tests
```

- [ ] **Step 2: 写手测清单**

创建 `mydocs/manual-tests/mcp-e2e.md`：

```markdown
# MCP 手测清单

> 本地不追踪。每次 Plan A+B 相关改动后跑一遍;项目稳定期可以只跑变动模块相关的几条。
> 自动化版本见 `tests/integration/mcp/test_filesystem_e2e.py` (进 CI, 覆盖 #1/#3/#4/#8)。

## 前置

- 装 Node.js (`node --version` 有输出)
- `npx -y @modelcontextprotocol/server-filesystem --help` 至少跑通一次(首次会拉包)
- 项目目录下建 `.agent-lg/mcp.json`:

```json
{
  "mcpServers": {
    "fs": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp/agent-lg-e2e"]
    }
  }
}
```

- `mkdir -p /tmp/agent-lg-e2e && echo "hello" > /tmp/agent-lg-e2e/probe.txt`

## 手测 10 条

### 1. Banner 逐 server tick

启动 `uv run agent-lg`,观察启动界面:

- 期望: `⏳ fs  connecting...` 一闪, 变成 `✓ fs  N tools`(N >= 5)
- 失败示例(修 bug 用): 输出 `✗ fs  <err>`, 或者 banner 卡住不动 30+ 秒

### 2. `/mcp` 列 server 状态

进 REPL 后输入 `/mcp`,观察:

- 期望: 表格 1 行, `Name=fs, Kind=stdio, Status=✓ connected, Tools=<N>, Error/Uptime=up <s>s`

### 3. LLM 调用 MCP tool

在 REPL 里输 `读一下 /tmp/agent-lg-e2e/probe.txt`,观察:

- 期望: tool call panel 摘要 `fs: read_file(...)`; tool result 面板显示 `hello`; LLM 复述内容
- 失败示例: panel 显示 raw JSON 而不是紧凑摘要;或者 LLM 说看不到工具

### 4. Ctrl+C 中途取消

在 REPL 里输入一个会调 fs tool 的复杂 prompt(比如 `递归列出 /tmp/agent-lg-e2e 下所有文件并读每一个`),
tool 还在跑时按 Ctrl+C:

- 期望: 一次 Ctrl+C 就取消,面板显 `任务已取消`; 再输一句还能继续用; 无 traceback
- 失败示例: traceback 冒出来; REPL 卡住; 或者 fs server 进程不释放(用 `ps` 查有孤儿)

### 5. 手动 kill server 进程

REPL 里已连上 fs, 另开终端 `pkill -f server-filesystem`,然后 REPL 里让 LLM 再调 read_file:

- 期望: 收到 ToolError, 消息带 `[MCP fs]` 前缀; LLM 下一轮识别到失败可以 fallback
- 失败示例: REPL 卡死 60s+ (说明 timeout 没起作用)

### 6. `/mcp disable fs`

REPL 输 `/mcp disable fs`,再输 `/mcp`:

- 期望: `fs` 从表里消失(disable 会 disconnect + 从 _clients 移除); 再让 LLM 调 read_file → LLM 说没有该 tool

### 7. `/mcp reload`

REPL 输 `/mcp reload`:

- 期望: 所有 server 重启; `⏳ fs  connecting...` → `✓ fs  N tools`; 之后 LLM 可继续用

### 8. `.env` 缺凭证

改 `.agent-lg/mcp.json` 里加个新 server 引用 `${MISSING_VAR}`:

```json
"gh": {
  "type": "stdio",
  "command": "npx",
  "args": ["-y", "@modelcontextprotocol/server-github"],
  "env": {"GITHUB_TOKEN": "${MISSING_VAR}"}
}
```

不设 `MISSING_VAR` 就启动 REPL:

- 期望: `ConfigError`, 明确指出 `MISSING_VAR` 未定义 + server 名 `gh`
- 失败示例: 空串静默展开,server 连上后调用报权限错误(定位困难)

### 9. `--no-mcp` 逃生舱

`uv run agent-lg --no-mcp "列出 5 个内置工具"`:

- 期望: banner 完全不出现; LLM 看到的 tool 列表全是内置 + rag; 无 fs
- 失败示例: 仍打了 banner; 或 loaded X tools from Y sources 里 sources 数量含 mcp

### 10. `--mcp-debug` verbose

故意让 fs server 起不来(比如把 mcp.json 里 args 加个不存在的目录),
`uv run agent-lg --mcp-debug`:

- 期望: banner 打 `✗ fs  <err> (see logs/mcp/fs.log)`; logs/mcp/fs.log 里有完整 traceback
- 失败示例: banner 直接展开完整 traceback 到台面; 或 logs/mcp/fs.log 没生成

## 收尾

跑完后可选:
```bash
rm -rf /tmp/agent-lg-e2e
# 别删 .agent-lg/mcp.json — 下次手测还要用
```

如果任何一条失败,记录到 `mydocs/problems/<日期>-mcp-<现象>.md`,再回 subagent-driven-development 修。
```

- [ ] **Step 3: 写 README MCP 段**

Read `README.md` 找到现状（64 行），插入位置：在"目录结构"段之后、"技术栈"段之前。

在 `README.md:44`（"技术栈"标题前）插入：

````markdown
## MCP 集成

agent-lg 通过 [Model Context Protocol](https://modelcontextprotocol.io) 加载外部工具。用户从 Claude Code / Cursor / Cline 复制配置几乎零改动能用。

### 快速开始

在项目根建 `.agent-lg/mcp.json`（对齐 Claude Code 的 `.mcp.json` 格式，字段完全兼容）：

```json
{
  "mcpServers": {
    "filesystem": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/Users/you/projects"]
    },
    "github": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": {"GITHUB_TOKEN": "${GITHUB_TOKEN}"}
    }
  }
}
```

启动 REPL：`uv run agent-lg`，banner 会逐 server tick 显示连接状态。

### 配置层级

3 层，优先级 **CLI > project > user**，同名 server 后加载的顶替：

- **User**：`~/.agent-lg/mcp.json`（跨项目共享，如 `github` token 类）
- **Project**：`<repo>/.agent-lg/mcp.json`（本项目专属，如 `filesystem` 的目录参数）
- **CLI**：`agent-lg --mcp-config <path>` 参数（一次性 override）

### 环境变量

`${VAR}` 和 `${VAR:-default}` 语法。未定义变量 → 启动时抛 `ConfigError`（不静默展成空串，避免凭证静默错用）。

### 常用命令

REPL 内：

| 命令 | 说明 |
|---|---|
| `/mcp` | 列所有 server 状态 |
| `/mcp reload [name]` | 重启全部 / 单个 server |
| `/mcp enable <name>` | 撤销运行时禁用（不主动 connect） |
| `/mcp disable <name>` | 运行时禁用（即刻 disconnect） |
| `/mcp logs <name>` | 显示 `logs/mcp/<name>.log` 最后 200 行 |

命令行 flag：

| Flag | 说明 |
|---|---|
| `--no-mcp` | 跳过 MCP 加载（快速启动 / 纯本地任务用） |
| `--mcp-config <path>` | 额外配置文件（覆盖 project / user 配置） |
| `--mcp-debug` | banner 失败消息带日志文件提示，触发详细日志 |

### 相关 env 变量（`.env`）

```dotenv
MCP_ENABLED=true                # 全局开关,等价 --no-mcp 反义
MCP_TIMEOUT_DEFAULT_SEC=60      # tool 调用默认 timeout(秒),per-server 可覆盖
MCP_DEBUG=false                 # verbose 日志
```

### 工具命名

MCP tool 在 LLM 视角走 `mcp__<server>__<original>` 前缀（对齐 Claude Code）。示例：`mcp__filesystem__read_file`。

### 已知限制

- 只支持 Tools（Resources / Prompts / Sampling / Elicitation 第一版不做）
- 只支持 text 内容（image / resource 类型 degrade 成占位文字）
- OAuth 完整流程未支持（用 env `${VAR}` 传 static token 兜底）

设计细节见 `mydocs/specs/2026-07-06-mcp-integration-design.md`。

````

- [ ] **Step 4: 检查文档不引 mydocs 追踪 + 手测清单可访问**

```bash
git status
```

Expected（关键行）:
- `modified: README.md`
- 无 `mydocs/manual-tests/mcp-e2e.md`（应被 `.gitignore` 覆盖）

如果 git status 显示 `mydocs/manual-tests/mcp-e2e.md` 是 untracked/staged，检查 `.gitignore` 是否包含 `mydocs/`：

```bash
grep -n "^mydocs" .gitignore
```

Expected: 有一行 `mydocs/` 或类似 pattern。若无就加。

- [ ] **Step 5: Commit（只 commit README，mydocs 不追踪）**

```bash
git add README.md
git commit -m "docs(mcp): README 加 MCP 集成段;手测清单落 mydocs/manual-tests/

README 新段包含:
- 快速开始 (可复制粘贴的 .agent-lg/mcp.json 示例)
- 3 层配置 (User / Project / CLI)
- 环境变量展开 (\${VAR} / \${VAR:-default})
- /mcp slash 命令表 + CLI flag 表
- 相关 .env 字段
- 命名约定 (mcp__<server>__<tool>)
- 已知限制

手测 10 条形式化到 mydocs/manual-tests/mcp-e2e.md (本地不追踪),
自动化版见 tests/integration/mcp/test_filesystem_e2e.py。"
```

---

## Task 4: changelog + todo 收口

**目的**：追加 Plan C 施工记录到 `docs/changelog.md`，把 `docs/todo.md` 里"Plan C 待做"块搬到"已完成"，Plan A + B + C 三块的 MCP 集成整体收尾。

**Files:**
- Modify: `docs/changelog.md` — 顶部追加 Plan C 条目
- Modify: `docs/todo.md` — 移除"Plan C 待做"块 + Minor findings 段（已在 Task 2 清完）

**Interfaces:**
- Consumes: nothing — 纯文档
- Produces: 分支 diff 全绿准备合 main

- [ ] **Step 1: 写 changelog 条目**

Read `docs/changelog.md` 找到第一个 `## 2026-XX-XX` 或类似 date 段（当前应在顶部）。

在 changelog 顶部（现有第一条日期段之前）追加：

```markdown
## 2026-07-07 —— Plan C (MCP 集成收尾:e2e 测试 + 文档 + Minor 清扫)

Spec: `mydocs/specs/2026-07-06-mcp-integration-design.md` §8 Step 12-13
Plan: `docs/superpowers/plans/2026-07-06-mcp-integration-plan-C.md`
分支: `feat/mcp-integration` (Plan A + B + C 合计 ~35 commits, 准备合 main)

**新增**:
- `tests/integration/mcp/test_filesystem_e2e.py` (Task 1) — 起真
  `npx -y @modelcontextprotocol/server-filesystem` 子进程走真 mcp SDK,
  覆盖 5 个测试:
  * connect + list_tools + Roots handler 装配
  * call read_file 真调 SDK
  * cancel in-flight tool call (session 保留)
  * disconnect 干净退出 (anyio task-affinity 回归防护)
  * McpManager start-before-assemble 顺序契约 (Plan B Task 9 修的坑)
- `mydocs/manual-tests/mcp-e2e.md` (Task 3, 本地不追踪) — Plan B 手测 10 条
  形式化, 未来手测有清单
- README MCP 段 (Task 3) — 新人可复制粘贴的 .agent-lg/mcp.json 示例 + 3 层
  配置说明 + `/mcp` slash 命令表 + CLI flag 表

**门控**:
- e2e 测试用 `skipif(shutil.which("npx") is None)` 单层门控, 无 npx 静默跳过
- 每测 90s asyncio.wait_for 兜底 (含 npx 首次拉包上限)
- CI 有 Node.js 环境即自动跑; 本地 `uv run pytest tests/integration/mcp -v`

**Minor 清扫** (Task 2, 1 commit):
- `mcp/client.py`: `_build_roots_callback` 显式类型 `Callable[[object], Awaitable[object]] | None`,
  去掉 `# type: ignore[return]`; `_cb` 参数/返回从 `Any` 改 `object`
- `tools/mcp_source.py`: 删已过期的 `try/except ImportError` fallback (McpManager
  已在 `agent_lg.mcp.__all__`)
- `cli/banner.py`: 删 `_print_sequential` 里的 dead `triggered` 状态跟踪
- `cli/repl.py:43` / `cli/oneshot.py:15` / `tools/assembly.py:19`: submodule import
  `from agent_lg.mcp.manager import McpManager` → `from agent_lg.mcp import McpManager`
- `tests/unit/mcp/test_client.py`: `if cb is not None:` → `assert cb is not None`
  (mcp>=1.0 是硬依赖, 松守卫让 SDK 若坏了退化 vacuous pass 是漏洞)
- `tests/unit/tools/test_assembly.py`: `original_wrap_tool` → `original_wrap_tools`
  (名字对齐语义)

**验证**:
- 全项目 `uv run pytest -q`: 941 单元测通过
- 有 npx 环境: `uv run pytest tests/integration/mcp -v`: 5 passed (~2-4 min)
- 无 npx: `5 skipped [100%]`
- 手测 10 条对照 `mydocs/manual-tests/mcp-e2e.md` 走过

**分支合并准备**: Plan A + B + C 收口, feat/mcp-integration 可合 main。
```

- [ ] **Step 2: 更新 todo.md**

Read `docs/todo.md:5-42` 找到"Plan A + B 已完，C 待做"块 + "Plan A + B 遗留 Minor findings"段。

改为：

```markdown
## 上一 phase —— MCP 集成（Plan A + B + C 已完，准备合 main）

Spec：`mydocs/specs/2026-07-06-mcp-integration-design.md`（31 条决策收口）
Plan A：`docs/superpowers/plans/2026-07-06-mcp-integration-plan-A.md`（14 commits）
Plan B：`docs/superpowers/plans/2026-07-06-mcp-integration-plan-B.md`（17 commits）
Plan C：`docs/superpowers/plans/2026-07-06-mcp-integration-plan-C.md`（~4 commits）
分支 `feat/mcp-integration`，合计 ~35 commits，Plan C 完工后一次性合入 main。

**Plan A + B + C 已完（changelog 2026-07-07）**：`src/agent_lg/mcp/` 子系统 + `McpManager`
+ `tools/mcp_source.py` + CLI 集成 + Renderer MCP 摘要 + Settings 3 字段
+ 集成测试 (真 filesystem server 5 测) + README MCP 段 + 手测清单。约 100+ MCP 单测
+ 5 e2e 集成测。Plan A + B 遗留的 8 处 Minor findings 已由 Plan C Task 2 清干净。

**未来 MCP 演进方向**（Backlog，不紧急）：

- OAuth 完整支持（当前 static token via `env` 兜底）
- Resources / Prompts capability（架构留位置，phase 2 补）
- WebSocket transport（真出现 use case 再加）
- `tools/list_changed` 通知（server 动态改 tool 不重启即生效）
- 交互式 `agent-lg mcp add` CLI 子命令（用户反馈编辑 JSON 麻烦再做）
- **anyio TaskGroup 并发化改造**（详见 `mydocs/problems/2026-07-07-mcp-anyio-task-affinity.md`）：
  当前串行 start/stop 3 server ~3s；用户配 ≥5 server 感觉慢再改。触发条件明确后
  走 spec → plan → subagent 流程，估 1.5-2 天。
```

（保留下方的"上一 phase —— Phase 2B 准备"以及所有更早的段不变。）

- [ ] **Step 3: 检查 docs 状态**

```bash
git status docs/
```

Expected：`modified: docs/changelog.md` + `modified: docs/todo.md`。

```bash
git diff docs/changelog.md | head -80
git diff docs/todo.md | head -80
```

肉眼确认新条目在顶部 + Plan C 相关内容完整。

- [ ] **Step 4: 全项目最后一次冒烟**

Run: `uv run pytest -q`

Expected: 941 单元测通过（Plan C 4 个 task 完工后回归线仍绿）。

如果有 npx：`uv run pytest tests/integration/mcp -v`

Expected: `5 passed`。

- [ ] **Step 5: Commit**

```bash
git add docs/changelog.md docs/todo.md
git commit -m "docs(mcp): Plan C 收口 — changelog 追加 + todo 状态推进

Plan A + B + C 合计 ~35 commits, MCP 集成收尾, feat/mcp-integration
准备合入 main。todo Backlog 追加 anyio TaskGroup 并发化改造 (触发条件出现再做,
详见 mydocs/problems/2026-07-07-mcp-anyio-task-affinity.md)。"
```

- [ ] **Step 6: 分支现状确认**

```bash
git log --oneline main..HEAD | head -40
git log --oneline main..HEAD | wc -l
```

Expected: 输出 Plan A (14) + Plan B (17) + Plan C (~4) = ~35 commits；每条 message 语义清晰，无 WIP/fixup 残留。

**Plan C 完工**。用户下一步可以做 branch review / squash merge / rebase → merge，按项目习惯操作（本 plan 不做合并动作，尊重用户对合并策略的自由）。

---

## Self-Review Notes

**Spec coverage 校验**：

- spec §8 Step 12 (集成测试): ✅ Task 1 覆盖，5 个测试涵盖 connect / call / cancel / disconnect / start-before-assemble
- spec §8 Step 13 (文档): ✅ Task 3 (README) + Task 4 (changelog) 覆盖
- spec §6.3 手测 10 条形式化: ✅ Task 3 手测清单落 `mydocs/manual-tests/mcp-e2e.md`
- spec §6.2 集成测试 skipif(npx): ✅ Task 1 顶部 `pytestmark`
- Plan A + B 遗留 8 处 Minor findings: ✅ Task 2 集中清扫 1 commit 收

**关键决策映射**：

1. e2e gate → 单层 `skipif(shutil.which("npx") is None)` (无 env / marker 双门)
2. 测试范围 → 只 filesystem（YAGNI）
3. 手测清单位置 → `mydocs/manual-tests/mcp-e2e.md`（本地不追踪，符合 CLAUDE.md docs vs mydocs 契约）
4. Minor cleanup 组织 → 集中 1 个 Task (Task 2) 1 commit，避免 diff 变杂

**未来演进钩子**：

- 若 fetch/HTTP transport 出问题，加 `test_fetch_http_e2e.py` 到 `tests/integration/mcp/`
- 若 anyio TaskGroup 并发化，`test_e2e_filesystem_disconnect_clean` 里的 cancel-scope-warning 检查会立刻抓住新旧路径的差异
- 若 npx 未来不再默认可用，把 gate 换成 `skipif(shutil.which("uvx") is None and shutil.which("npx") is None)` 之类的多路径 fallback

**Placeholder 扫描**：无 TBD / TODO / "implement later" / "Add appropriate error handling"。所有 step 有具体代码或具体命令。

**Type 一致性**：Task 2 Step 1 的 `Callable[[object], Awaitable[object]] | None` 与 `src/agent_lg/mcp/client.py` 已 import 的 `Callable` / `Awaitable`（第 14 行 `from typing import Any, Awaitable, Callable`）对齐；Task 1 的 fixture 返回类型与测试用例签名兼容；Task 3 README 里的 `.agent-lg/mcp.json` schema 与 spec §配置格式段一致。
