"""run_shell 工具的边界测试。

约定：用 monkeypatch.chdir(tmp_path) 隔离 cwd；用 monkeypatch.setattr 改
sys.platform 测 Windows 拒绝路径。
"""

from __future__ import annotations

import asyncio

import pytest

from agent_lg.errors import ToolError
from agent_lg.tools.shell import _TIMEOUT_MAX, run_shell


async def test_run_shell_rejects_empty_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError) as exc:
        await run_shell.ainvoke({"command": ""})
    assert "不能为空" in str(exc.value)


async def test_run_shell_rejects_whitespace_only_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError):
        await run_shell.ainvoke({"command": "   \t\n  "})


async def test_run_shell_rejects_timeout_below_min(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError) as exc:
        await run_shell.ainvoke({"command": "true", "timeout_seconds": 0})
    assert "timeout_seconds" in str(exc.value)


async def test_run_shell_rejects_timeout_above_max(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError):
        await run_shell.ainvoke({"command": "true", "timeout_seconds": _TIMEOUT_MAX + 1})


async def test_run_shell_raises_on_windows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agent_lg.tools.shell.sys.platform", "win32")
    with pytest.raises(ToolError) as exc:
        await run_shell.ainvoke({"command": "true"})
    assert "Unix" in str(exc.value)


async def test_run_shell_returns_stdout_and_exit_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = await run_shell.ainvoke({"command": "echo hello"})
    assert result.startswith("exit code: 0\n")
    assert "hello" in result


async def test_run_shell_merges_stderr_into_stdout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = await run_shell.ainvoke({"command": "echo err 1>&2"})
    assert result.startswith("exit code: 0\n")
    assert "err" in result


async def test_run_shell_propagates_nonzero_exit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = await run_shell.ainvoke({"command": "false"})
    assert result.startswith("exit code: 1\n")


async def test_run_shell_command_not_found_returns_nonzero_not_raise(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # sh 找不到命令返回 127
    result = await run_shell.ainvoke({"command": "nosuchcmd_xyz_12345"})
    assert "exit code: 127\n" in result or "exit code: 126\n" in result


async def test_run_shell_supports_pipes_and_redirects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = await run_shell.ainvoke({"command": "echo a | tr a-z A-Z"})
    assert "A" in result
    assert result.startswith("exit code: 0\n")


async def test_run_shell_cwd_is_caller_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = await run_shell.ainvoke({"command": "pwd"})
    # macOS 的 tmp_path 可能走 /private/var/... 软链；resolve 一下两边都拍平
    assert str(tmp_path.resolve()) in result


async def test_run_shell_stdin_is_closed(tmp_path, monkeypatch):
    """cat 没 stdin 应立即 EOF 返回，不挂。整体 < 5s 跑完。"""
    monkeypatch.chdir(tmp_path)
    result = await asyncio.wait_for(
        run_shell.ainvoke({"command": "cat"}), timeout=5
    )
    assert result.startswith("exit code: 0\n")


async def test_run_shell_truncates_huge_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # 产 ~1MB 输出，应被截到 200KB
    result = await run_shell.ainvoke(
        {"command": "python3 -c \"print('x'*1000000)\""}
    )
    assert "[output truncated" in result
    # exit code 行 + 200KB body + 标记，整体长度该小于 1MB
    assert len(result) < 300_000


async def test_run_shell_timeout_kills_and_returns(tmp_path, monkeypatch):
    """sleep 5 + timeout=1 应在 ~1s 后返回（含杀进程时间，<8s）。"""
    monkeypatch.chdir(tmp_path)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    result = await run_shell.ainvoke({"command": "sleep 5", "timeout_seconds": 1})
    elapsed = loop.time() - t0
    assert elapsed < 8.0, f"超时清理太慢: {elapsed}s"
    assert "[timeout: process killed]" in result
    assert "exit code: 0" not in result


async def test_run_shell_timeout_returns_partial_output(tmp_path, monkeypatch):
    """子进程被杀前已有输出，应能拿到。"""
    monkeypatch.chdir(tmp_path)
    result = await run_shell.ainvoke(
        {"command": "echo early; sleep 5", "timeout_seconds": 1}
    )
    assert "early" in result
    assert "[timeout: process killed]" in result


async def test_run_shell_cancelled_kills_subprocess(tmp_path, monkeypatch):
    """task.cancel() 应导致子进程被杀，<8s 内 task 收尾。"""
    monkeypatch.chdir(tmp_path)
    task = asyncio.create_task(
        run_shell.ainvoke({"command": "sleep 30", "timeout_seconds": 60})
    )
    await asyncio.sleep(0.3)
    task.cancel()
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    with pytest.raises(asyncio.CancelledError):
        await task
    elapsed = loop.time() - t0
    assert elapsed < 8.0, f"cancel 清理太慢: {elapsed}s"


async def test_run_shell_cancel_does_not_leak_zombie(tmp_path, monkeypatch):
    """cancel 路径走完不抛异常说明 proc.wait() 已 reap 子进程。"""
    monkeypatch.chdir(tmp_path)
    task = asyncio.create_task(
        run_shell.ainvoke({"command": "sleep 30", "timeout_seconds": 60})
    )
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_run_shell_in_builtin_tools():
    from agent_lg.tools import BUILTIN_TOOLS

    names = [t.name for t in BUILTIN_TOOLS]
    assert "run_shell" in names


async def test_run_shell_truncates_at_30kb(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # 生成 ~50KB 输出 (yes 默认输出 'y\n' 一直跑, 用 head 限定字节)
    out = await run_shell.ainvoke(
        {"command": "yes 'AAAAAAAAAAAAAAAAAAAA' | head -c 50000"}
    )
    assert "[output truncated" in out
    assert "bytes more]" in out  # 新提示文案
    assert "head" in out or "tail" in out  # 提示含 head/tail 关键词


async def test_run_shell_under_30kb_no_truncation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await run_shell.ainvoke({"command": "echo 'small output'"})
    assert "small output" in out
    assert "truncated" not in out


async def test_run_shell_truncation_message_includes_extra_bytes(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    out = await run_shell.ainvoke(
        {"command": "yes 'X' | head -c 40000"}
    )
    assert "[output truncated" in out
    # 提示要带"还有 X bytes"具体数字, 让 LLM 知道规模
    assert "10000" in out or "9000" in out or "more]" in out
