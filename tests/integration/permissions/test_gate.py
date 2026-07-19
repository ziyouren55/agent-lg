import asyncio
import pytest
from agent_lg.permissions.rules import Ruleset
from agent_lg.permissions.pending import get_pending
from agent_lg.permissions.models import ApprovalReply
from agent_lg.permissions.gate import check_permission

@pytest.mark.asyncio
async def test_allow_readonly_no_suspend():
    d = await check_permission(
        tool_name="read_file", tool_args={"path": "x"},
        session_ruleset=Ruleset([]), enabled=True, interactive=True,
    )
    assert d == "allow"

@pytest.mark.asyncio
async def test_disabled_downgrades_to_allow():
    d = await check_permission(
        tool_name="run_shell", tool_args={"command": "rm -rf /"},
        session_ruleset=Ruleset([]), enabled=False, interactive=True,
    )
    assert d == "allow"  # 开关关 → 降级，即使 safety 命中

@pytest.mark.asyncio
async def test_oneshot_noninteractive_downgrades():
    d = await check_permission(
        tool_name="run_shell", tool_args={"command": "ls"},
        session_ruleset=Ruleset([]), enabled=True, interactive=False,
    )
    assert d == "allow"

@pytest.mark.asyncio
async def test_ask_suspends_then_resolves_allow():
    # 后台任务模拟壳层应答
    rs = Ruleset([])
    async def responder():
        await asyncio.sleep(0.05)
        pend = get_pending()
        # 取当前唯一 pending id
        rid = next(iter(pend._pending))
        pend.resolve(rid, ApprovalReply(decision="allow", scope="session"))
    task = asyncio.create_task(responder())
    d = await check_permission(
        tool_name="run_shell", tool_args={"command": "ls"},
        session_ruleset=rs, enabled=True, interactive=True,
    )
    await task
    assert d == "allow"
    # session scope → ruleset 已加 allow 规则，下次同工具直接放行
    assert rs.by_tool("run_shell", "allow")

@pytest.mark.asyncio
async def test_ask_resolves_deny():
    async def responder():
        await asyncio.sleep(0.05)
        pend = get_pending()
        rid = next(iter(pend._pending))
        pend.resolve(rid, ApprovalReply(decision="deny"))
    task = asyncio.create_task(responder())
    d = await check_permission(
        tool_name="write_file", tool_args={"path": "x", "content": "y"},
        session_ruleset=Ruleset([]), enabled=True, interactive=True,
    )
    await task
    assert d == "deny"
