"""真 filesystem MCP server e2e 测试。

用 `npx -y @modelcontextprotocol/server-filesystem <tmpdir>` 起真子进程,
走真 mcp SDK,断言完整 lifecycle 链 + anyio task-affinity 契约。

跳过条件: 本地无 npx (静默跳过, 不算失败)。
CI 环境需要 Node.js + 网络 (首次跑 npx 会拉包)。

Plan B 手测清单 10 条里 5 条硬钉在这:
  #3 tool call round trip (read_file — test 2)
  #4 Ctrl+C 中途取消 (asyncio.Task.cancel — test 3)
  额外: anyio task-affinity 回归 —— disconnect 不抛
        "cancel scope in a different task" (test 4)

手测清单 #1 / #8 的等价性由行为断言覆盖:
  - server 接受 tmp_workspace 为 root → Roots 已装配 (connect 成功即证明)
  - connect 成功 + tool 列表非空 → lifecycle / banner 路径 green
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_lg.media.blob import FileBlobStore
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
    """建独立 tmpdir 作为 filesystem server 的 root。测试结束自动清理。

    关键决策: tmpdir 必须在 **cwd 内部**,原因:
    - filesystem server 从 stdio args 拿到 root = <tmpdir>
    - McpClient._build_roots_callback 告诉 server 允许 = cwd (spec 契约)
    - server 取两者交集; 若 tmpdir 不在 cwd 下, 交集空 → "Access denied"
    - 这匹配生产使用姿态: 用户在项目目录起 agent, mcp.json 里配的路径就
      在项目下。e2e 测试也应遵守同一契约。

    路径 resolve() 消除符号链接不确定性 (macOS /tmp → /private/tmp)。
    """
    base = (Path.cwd() / ".pytest-mcp-e2e").resolve()
    base.mkdir(exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix="ws-", dir=str(base))).resolve()
    try:
        yield td
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _fake_settings(workspace: Path) -> SimpleNamespace:
    """assemble_tools / McpManager 需要 Settings 的最小子集。"""
    return SimpleNamespace(
        tool_timeout_default_sec=30,
        mcp_timeout_default_sec=60,
        mcp_connect_timeout_sec=15,
        mcp_enabled=True,
        mcp_debug=False,
        log_dir=str(workspace / "logs"),
        archive_dir="",
    )


# ---------------------------------------------------------------------------
# Test 1: connect + list_tools + Roots handler 装配
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Test 2: call read_file 真调 SDK
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Test 3: cancel in-flight tool call
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Test 4: disconnect 干净退出 (anyio task-affinity 回归)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Test 5: McpManager start-before-assemble 顺序契约
# ---------------------------------------------------------------------------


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

    def _client_factory(name, _config, timeout_default):
        del _config  # 意图未用:工厂用外层闭包 cfg 固定注入 fs config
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
        tools, _registry, _skill_registry = await assemble_tools(
            settings, FileBlobStore(tmp_workspace), mcp_manager=manager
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


# ---------------------------------------------------------------------------
# Test 6: Manager 并行连两个真 server（anyio task-affinity 回归）
# ---------------------------------------------------------------------------


async def test_e2e_manager_parallel_connect_two_servers(
    tmp_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Manager 并行连两个真 filesystem server：都 connected + 无 'cancel scope' warning。

    验证形态① + 并行 gather 在真 anyio SDK 下无 task-affinity 违规。
    """
    import logging

    # 两个不同 root 的 fs server
    root_b = (tmp_workspace.parent / (tmp_workspace.name + "-b")).resolve()
    root_b.mkdir(exist_ok=True)
    cfg_a = _fs_server_config(tmp_workspace)
    cfg_b = _fs_server_config(root_b)

    from agent_lg.mcp import manager as manager_mod
    monkeypatch.setattr(
        manager_mod, "load_mcp_config", lambda _path: {"a": cfg_a, "b": cfg_b}
    )

    settings = _fake_settings(tmp_workspace)
    manager = McpManager(settings=settings)

    async def _run() -> None:
        with caplog.at_level(logging.WARNING, logger="agent_lg.mcp"):
            await manager.start()

    try:
        await asyncio.wait_for(_run(), timeout=120)
        servers = manager.servers()
        assert set(servers.keys()) == {"a", "b"}
        assert all(
            c.status is McpServerStatus.connected for c in servers.values()
        ), f"两个 server 都应 connected: {[(n, c.status) for n, c in servers.items()]}"
        assert all(len(c.list_tools()) >= 5 for c in servers.values())
        cancel_scope = [
            r for r in caplog.records if "cancel scope" in r.getMessage().lower()
        ]
        assert not cancel_scope, (
            f"并行 connect 触发 anyio task-affinity warning: "
            f"{[r.getMessage() for r in cancel_scope]}"
        )
    finally:
        await manager.stop()
        import shutil
        shutil.rmtree(root_b, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 7: 连接超时后无僵尸子进程
# ---------------------------------------------------------------------------


async def test_e2e_connect_timeout_no_zombie_subprocess(
    tmp_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """连接超时后无僵尸子进程。

    用 `sleep 600` 作 command：子进程能起，但 stdio 上永远收不到 MCP initialize
    响应,connect() 卡在 _ready.wait() 直到 mcp_connect_timeout_sec 超时。验证
    超时收尾链:wait_for cancel connect 协程 → 显式 disconnect → lifecycle task
    回收 + 子进程终止。区别于"连接失败"(命令不存在/协议错,快速返回,单元测 3 覆盖)。
    """
    import os
    import signal

    # sleep 子进程:起得来,但不说 MCP 协议 → initialize 永不完成 → connect 挂到超时
    hang_cfg = StdioServerConfig(
        command="sleep", args=["600"], env={}, enabled=True, timeout=None,
    )

    from agent_lg.mcp import manager as manager_mod
    monkeypatch.setattr(
        manager_mod, "load_mcp_config", lambda _path: {"hang": hang_cfg}
    )

    # 短连接超时,别真等 15s
    settings = _fake_settings(tmp_workspace)
    settings.mcp_connect_timeout_sec = 2

    manager = McpManager(settings=settings)

    # 记录 start 期间冒出来的 sleep 子进程 pid(在收尾前抓)
    def _find_sleep_pids() -> set[int]:
        import subprocess
        try:
            out = subprocess.run(
                ["pgrep", "-f", "sleep 600"],
                capture_output=True, text=True, timeout=5,
            )
        except Exception:
            return set()
        return {int(p) for p in out.stdout.split() if p.strip().isdigit()}

    async def _run() -> set[int]:
        # 后台起 start;connect 会挂 2s
        start_task = asyncio.create_task(manager.start())
        # 给子进程起来的时间(< 超时)
        await asyncio.sleep(1.0)
        pids_mid = _find_sleep_pids()
        assert pids_mid, (
            "sleep 600 子进程应在 1s 内启动(若此处为空说明 sleep 进程未启动,测试无法验证僵尸清理)"
        )
        # 等 start 完成(超时收尾)
        await start_task
        return pids_mid

    try:
        pids_during = await asyncio.wait_for(_run(), timeout=30)
        # hang server 应标 failed
        hang_client = manager.servers().get("hang")
        assert hang_client is not None
        assert hang_client.status is McpServerStatus.failed, (
            f"超时后应 failed,实际 {hang_client.status}"
        )
        # 关键:超时收尾后,start 期间起的 sleep 子进程应已终止(无僵尸)
        # 给收尾一点时间
        await asyncio.sleep(0.5)
        still_alive = set()
        for pid in pids_during:
            try:
                os.kill(pid, 0)  # 存活探测
                still_alive.add(pid)
            except (ProcessLookupError, PermissionError):
                pass
        assert not still_alive, (
            f"超时收尾后 sleep 子进程仍存活(僵尸): {still_alive}。"
            f"说明 disconnect 未收掉 lifecycle task 的子进程。"
        )
    finally:
        await manager.stop()
        # 兜底清理:万一测失败,别把 sleep 600 留在系统里
        for pid in _find_sleep_pids():
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
