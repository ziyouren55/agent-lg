"""真 SIGINT 子进程回归测试。

之前所有 Ctrl+C 测试都是单测里 monkeypatch raise KeyboardInterrupt，
但这 *不等于* 真按 Ctrl+C：真信号走 signal handler → loop.call_soon_threadsafe
→ task.cancel → CancelledError，与直接 raise KI 是不同路径。

这里起一个最小 driver 子进程（无 langgraph 依赖），用 os.kill 发真 SIGINT，
断言：
1. 进程能干净退出（returncode 是 0 或 -SIGINT）
2. stderr 不含 "Exception ignored in <module 'threading'>"
   —— 这就是旧版 input + asyncio.to_thread 路径在第 2 次 Ctrl+C 时的特征 traceback

默认跳过（subprocess + 信号慢）；本地 / CI 跑用 `pytest --run-e2e`。
"""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

DRIVER = Path(__file__).parent / "_repl_driver.py"
BANNER_TEXT = "agent-lg REPL"
BANNER_TIMEOUT_SEC = 15.0  # 子进程冷启动 + langchain 等链式 import 可能慢


def _start_driver(slow: bool = False) -> subprocess.Popen:
    """起 driver 子进程，自己一个 process group。

    start_new_session=True 让子进程独立成新 session（也就是新 pgid），
    我们用 os.kill(pid, SIGINT) 精准发给 driver，不会误打到 pytest 自己。

    slow=True 通过 AGENT_LG_DRIVER_SLOW=1 env var 让 driver 用 _FakeSlowApp，
    任务执行期 sleep 2s，给我们窗口期发任务期 SIGINT。
    """
    env = os.environ.copy()
    if slow:
        env["AGENT_LG_DRIVER_SLOW"] = "1"
    return subprocess.Popen(
        [sys.executable, str(DRIVER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        env=env,
    )


def _wait_for_banner(proc: subprocess.Popen, timeout: float = BANNER_TIMEOUT_SEC) -> bytes:
    """轮询读 stdout 直到看到 banner，避免在 driver 还在 import 时发信号。

    返回已读到的 stdout 缓冲，方便最终断言时拼回来。
    """
    deadline = time.monotonic() + timeout
    buf = b""
    fd = proc.stdout.fileno()  # type: ignore[union-attr]
    os.set_blocking(fd, False)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"driver 在出 banner 前就退了，returncode={proc.returncode}, "
                f"stdout 已读: {buf!r}"
            )
        ready, _, _ = select.select([fd], [], [], 0.2)
        if ready:
            chunk = os.read(fd, 4096)
            if chunk:
                buf += chunk
                if BANNER_TEXT.encode() in buf:
                    os.set_blocking(fd, True)
                    return buf
    os.set_blocking(fd, True)
    raise RuntimeError(f"等 banner 超时（{timeout}s），已读: {buf!r}")


@pytest.mark.e2e
def test_double_sigint_exits_cleanly_without_threading_traceback() -> None:
    """连发两次 SIGINT，进程应干净退出，stderr 不含 threading traceback。"""
    proc = _start_driver()
    pre_stdout = b""
    try:
        pre_stdout = _wait_for_banner(proc)
        # banner 已出，prompt_toolkit 此时已接管 stdin
        os.kill(proc.pid, signal.SIGINT)
        time.sleep(0.3)
        if proc.poll() is None:
            # 进程还活着（race）：补一刀确认双击路径不留 traceback
            os.kill(proc.pid, signal.SIGINT)
        rest_stdout, stderr_b = proc.communicate(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=2)

    stdout = (pre_stdout + rest_stdout).decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")

    # 关键断言：旧版 input + asyncio.to_thread 路径下第 2 次 Ctrl+C 命中
    # threading._shutdown 时的特征 traceback
    assert "Exception ignored in <module 'threading'>" not in stderr, (
        f"出现 threading traceback，说明输入线程在 SIGINT 后没干净退。\n"
        f"stderr:\n{stderr}\n"
        f"stdout:\n{stdout}"
    )
    # 应该看到 "bye"（run() 接住 KI 后 console.print 的）
    assert "bye" in stdout, (
        f"预期看到 'bye' 输出。\nstdout:\n{stdout}\nstderr:\n{stderr}"
    )


@pytest.mark.e2e
def test_sigint_during_idle_prompt_does_not_exit_on_single_press() -> None:
    """空闲提示符按一次 Ctrl+C：**不退出**，只提示"再按一次"。

    防误触语义：单次手抖 Ctrl+C 不应让用户丢掉 REPL 会话与跨轮记忆。
    """
    proc = _start_driver()
    pre_stdout = b""
    try:
        pre_stdout = _wait_for_banner(proc)
        os.kill(proc.pid, signal.SIGINT)
        # 给 REPL 一点时间打印提示
        time.sleep(0.5)
        # 关键断言：进程必须还活着（poll() 返回 None）
        assert proc.poll() is None, (
            f"单次 Ctrl+C 不应退出 REPL，但进程已退 (rc={proc.returncode})"
        )
        # 再读一波 stdout 看提示
        fd = proc.stdout.fileno()  # type: ignore[union-attr]
        os.set_blocking(fd, False)
        try:
            extra = os.read(fd, 4096) or b""
        except BlockingIOError:
            extra = b""
        os.set_blocking(fd, True)
        text = (pre_stdout + extra).decode("utf-8", errors="replace")
        assert "再按一次" in text, (
            f"应看到'再按一次'提示。\nstdout:\n{text}"
        )
    finally:
        # 收尾：关 stdin 让 prompt_async 拿到 EOF 走干净退出。
        # 此时不能再用 communicate（它会 flush 已关 stdin → ValueError），
        # 直接 wait 收死。
        try:
            proc.stdin.close()  # type: ignore[union-attr]
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)


@pytest.mark.e2e
def test_three_sigints_during_tasks_no_traceback() -> None:
    """3 次任务期 Ctrl+C 不出 runners.py:157 traceback。

    回归网：旧版 asyncio.run 路径下，第 3 次必崩。新路径下应每次都干净取消。
    """
    proc = _start_driver(slow=True)
    pre_stdout = b""
    try:
        pre_stdout = _wait_for_banner(proc)

        for i in range(3):
            # 起一个慢任务
            assert proc.stdin is not None
            proc.stdin.write(f"task-{i}\n".encode())
            proc.stdin.flush()
            # 等 task 真起来（renderer 可能没输出，靠固定 sleep 等到 sleep(2) 在跑）
            time.sleep(0.5)
            # 任务期发 SIGINT
            os.kill(proc.pid, signal.SIGINT)
            # 等 cancel 路径走完回到提示符
            time.sleep(0.6)

        # 第 4 次发 EOF 让 REPL 退
        proc.stdin.close()
        proc.stdin = None  # 让 communicate 跳过 flush（stdin 已关）
        try:
            rest_stdout_b, stderr_b = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            rest_stdout_b, stderr_b = proc.communicate()
            raise AssertionError(
                f"REPL did not exit within 5s after EOF; "
                f"stdout={(pre_stdout + rest_stdout_b)!r}; stderr={stderr_b!r}"
            )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    stdout = (pre_stdout + rest_stdout_b).decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")

    assert "Traceback" not in stdout, (
        f"unexpected Traceback in stdout:\n{stdout}"
    )
    assert "Traceback" not in stderr, (
        f"unexpected Traceback in stderr:\n{stderr}"
    )
    assert "runners.py" not in stderr, (
        f"asyncio runners.py leak in stderr:\n{stderr}"
    )
    assert proc.returncode in (0, -signal.SIGINT), (
        f"unexpected returncode: {proc.returncode}"
    )


@pytest.mark.e2e
def test_double_sigint_shutdown_no_anyio_scope_error() -> None:
    """双击 SIGINT 退出 REPL,stderr 无 anyio 'different task cancel scope' warning。

    方案三(2026-07-07)后 shield 补丁拆除,SIGINT 不再让 asyncio 底层
    cancel main task,anyio scope 契约在 shutdown 阶段干净。

    - 本测不启 MCP(driver 用 _NoOpApp,不牵入 MCP 依赖) —— 只压 REPL
      本体的 SIGINT + 退出路径;anyio scope 问题源在 asyncio task 亲和,
      与 MCP 与否无关(MCP 只是最先暴露它的调用点)。
    - 关键断言:stderr 无 "different task cancel scope"、"Attempted to
      exit cancel scope"、"Traceback"。
    """
    proc = _start_driver()
    pre_stdout = b""
    try:
        pre_stdout = _wait_for_banner(proc)
        os.kill(proc.pid, signal.SIGINT)
        time.sleep(0.3)
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGINT)
        rest_stdout, stderr_b = proc.communicate(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=2)

    stdout = (pre_stdout + rest_stdout).decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")

    # 方案三验收核心:anyio scope 不该在 shutdown 阶段抱怨
    assert "different task cancel scope" not in stderr, (
        f"anyio scope 契约在 shutdown 阶段被打破。\nstderr:\n{stderr}\n"
        f"stdout:\n{stdout}"
    )
    assert "Attempted to exit cancel scope" not in stderr, (
        f"anyio scope task 亲和性被打破。\nstderr:\n{stderr}"
    )
    assert "Traceback" not in stderr, (
        f"stderr 应干净无 traceback。\nstderr:\n{stderr}"
    )
    # 退出干净(0 或 -SIGINT 都可接受)
    assert proc.returncode in (0, -signal.SIGINT), (
        f"unexpected returncode: {proc.returncode}"
    )
