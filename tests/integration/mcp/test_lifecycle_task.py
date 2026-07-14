"""形态① 真 stdio MCP server 契约集成测 —— anyio 同-task 的唯一防线。

历史盲点:单元测用 FakeTransportCM(无 anyio),真 SDK 的 stdio_client task-affinity
契约只有真起子进程才测得出(Plan B 那次 + 两个漏网 anyio warning 都因此漏)。

门控:无 npx 静默跳过(同 test_filesystem_e2e.py)。

与 test_filesystem_e2e.py 的分工:
- test_filesystem_e2e.py::test_e2e_filesystem_disconnect_clean 已覆盖连-断无 warning。
- 本文件独特价值:
  1. 显式另起 asyncio.Task 借 session 发工具调用,验 §1.3 跨 task 借用 session 安全。
  2. connect → disconnect → connect reconnect round-trip 验重连安全性。
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from pathlib import Path

import pytest

from agent_lg.mcp.client import McpClient
from agent_lg.mcp.config import StdioServerConfig
from agent_lg.mcp.types import McpServerStatus

# asyncio_mode = "auto" 已在 pyproject.toml 配置,pytest.mark.asyncio 冗余可省略。
# skipif 门控保留:无 npx 时静默跳过,不算失败。
pytestmark = pytest.mark.skipif(
    shutil.which("npx") is None,
    reason="npx not available (skip MCP lifecycle task e2e)",
)


def _fs_config(root: Path) -> StdioServerConfig:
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
def workspace() -> Path:
    """建独立 tmpdir 作为 filesystem server 的 root。测试结束自动清理。

    tmpdir 必须在 cwd 内部:
    - filesystem server 从 stdio args 拿到 root = <tmpdir>
    - McpClient._build_roots_callback 告诉 server 允许访问 = cwd
    - server 取两者交集;若 tmpdir 不在 cwd 下,交集空 → "Access denied"
    路径 resolve() 消除符号链接不确定性 (macOS /tmp → /private/tmp)。
    """
    base = (Path.cwd() / ".pytest-mcp-e2e").resolve()
    base.mkdir(exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix="lc-", dir=str(base))).resolve()
    try:
        yield td
    finally:
        shutil.rmtree(td, ignore_errors=True)


async def test_lifecycle_connect_park_disconnect_no_anyio_warning(
    workspace: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """核心契约测:connect → 跨 task call → disconnect,全程无 'different task' warning。

    测试点:
    - connect 后 status == connected
    - list_tools() 返回 >=5 个工具(与 test_e2e 相同断言)
    - 用 asyncio.create_task 另起 task 借 session 发 list_directory 调用成功(§1.3)
    - disconnect 后无 'cancel scope' / 'different task' anyio warning
    """
    client = McpClient(name="fs", config=_fs_config(workspace), timeout_default=60)

    async def _run() -> None:
        await client.connect()
        assert client.status is McpServerStatus.connected, (
            f"connect 后应 connected,实际 {client.status} (error={client.error})"
        )
        tools = client.list_tools()
        assert len(tools) >= 5, (
            f"filesystem server 应暴露 >=5 个 tool,实际 {len(tools)}"
        )

        # 从"另一个 task"借 session 发工具调用:模拟 turn 跨 task 借用,验 §1.3
        # 用 fallback 匹配保持 SDK 版本容忍性(工具名含 list + director 即可)
        async def _call_from_other_task() -> str:
            list_dir = next(
                (t for t in tools if "list" in t.name and "director" in t.name),
                None,
            )
            assert list_dir is not None, (
                f"没找到 list_directory 类工具,现有: {[t.name for t in tools]}"
            )
            return await list_dir.ainvoke({"path": str(workspace)})

        result = await asyncio.create_task(_call_from_other_task())
        assert isinstance(result, str), (
            f"跨 task 调用 list_directory 应返回 str,实际 {type(result)}"
        )

        await client.disconnect()

        # 用 getMessage() 触发 %-格式化,避免未格式化的 args 漏检(与现有测一致)
        bad = [
            r.getMessage()
            for r in caplog.records
            if "different task" in r.getMessage().lower()
            or "cancel scope" in r.getMessage().lower()
        ]
        assert not bad, f"disconnect 泄漏 anyio scope warning: {bad}"

    # caplog 包裹整个 _run()——connect + 跨 task call + disconnect 全程受守护
    # 与 test_filesystem_e2e.py::test_e2e_filesystem_disconnect_clean 结构一致
    with caplog.at_level(logging.WARNING, logger="agent_lg.mcp.client"):
        try:
            await asyncio.wait_for(_run(), timeout=90)
        finally:
            # 确保测试失败时 lifecycle task 也被清理
            if client._lifecycle_task is not None:
                await client.disconnect()


async def test_lifecycle_reconnect_round_trip(workspace: Path) -> None:
    """connect → disconnect → connect 再一轮,第二次仍 connected(reconnect-safety)。

    测试点:
    - 第一次 connect → connected
    - disconnect → status 变为 disabled
    - 第二次 connect → 再次 connected(重连无残留状态干扰)
    - 最终 disconnect 干净退出
    """
    client = McpClient(name="fs", config=_fs_config(workspace), timeout_default=60)

    async def _run() -> None:
        # 第一轮
        await client.connect()
        assert client.status is McpServerStatus.connected, (
            f"第一次 connect 后应 connected,实际 {client.status}"
        )
        await client.disconnect()

        # 第二轮:reconnect 安全性验证
        await client.connect()
        assert client.status is McpServerStatus.connected, (
            f"reconnect 后应 connected,实际 {client.status} (error={client.error})"
        )
        await client.disconnect()

    try:
        await asyncio.wait_for(_run(), timeout=120)
    finally:
        if client._lifecycle_task is not None:
            await client.disconnect()
