"""真终端 Ctrl+C 子进程回归测试。

之前所有 Ctrl+C 测试都是单测里 monkeypatch raise KeyboardInterrupt，
但这 *不等于* 真按 Ctrl+C。更进一步:早期 e2e 版本全部用 `os.kill(pid, SIGINT)`
直发信号,**绕过了真实用户空闲期走的通路**——空闲期 prompt_toolkit 处于 raw
mode,内核不把 Ctrl+C 转成 SIGINT,而是把字节 `\x03` 交给 pt 的 key binding
(`stdin_source.py` 的 @kb.add("c-c"))。`os.kill(SIGINT)` 打的是任务期
signal handler 兜底路径,永远测不到空闲期 binding 层。

本次(2026-07-15,修 mydocs/problems/2026-07-14-fake-test-audit.md 🔴 #1)按
"通路匹配真实用户行为"重写:
- **空闲期** Ctrl+C:给子进程 stdin 接一个真 pty,等 pt 进 raw mode(ISIG 关)
  后向 pty master 写真 `\x03` 字节 —— 走 pt 的 c-c binding,与真实用户一致。
- **任务期** Ctrl+C:pt 已退出、raw mode 关闭,此时真实用户的 Ctrl+C 就是走
  SIGINT signal。这一路保留 `os.kill(pid, SIGINT)` —— 它*就是*任务期真实通路。

stdout/stderr 仍走 pipe(不接 pty),让 Rich Console 保持非 terminal 模式,
输出是干净纯文本,断言不被 ANSI 转义序列干扰。

默认跳过（subprocess + 信号 + pty 慢）；本地 / CI 跑用 `pytest --run-e2e`。
"""

from __future__ import annotations

import os
import pty
import select
import signal
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

DRIVER = Path(__file__).parent / "_repl_driver.py"
BANNER_TEXT = "agent-lg REPL"
BANNER_TIMEOUT_SEC = 15.0  # 子进程冷启动 + langchain 等链式 import 可能慢
RAW_MODE_TIMEOUT_SEC = 5.0  # 等 pt 进 raw mode(ISIG 关)


def _start_driver_pty(slow: bool = False) -> tuple[subprocess.Popen, int]:
    """起 driver 子进程,stdin 接真 pty,stdout/stderr 接 pipe。

    返回 (proc, master_fd)。调用方向 master_fd 写字节即模拟真实终端输入
    (含 raw mode 下的 `\\x03`);读 proc.stdout 拿干净纯文本输出。

    start_new_session=True 让子进程独立成新 session(新 pgid),
    os.kill(pid, SIGINT) 精准发给 driver 不误伤 pytest。

    slow=True 通过 AGENT_LG_DRIVER_SLOW=1 让 driver 用 _FakeSlowApp,
    任务执行期 sleep 2s,给窗口期发任务期 SIGINT。
    """
    env = os.environ.copy()
    if slow:
        env["AGENT_LG_DRIVER_SLOW"] = "1"
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, str(DRIVER)],
        stdin=slave_fd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        env=env,
    )
    os.close(slave_fd)  # 父进程不需要 slave 端,子进程已持有
    return proc, master_fd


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


def _wait_for_raw_mode(master_fd: int, timeout: float = RAW_MODE_TIMEOUT_SEC) -> None:
    """轮询等 prompt_toolkit 把 pty 切进 raw mode(即 ISIG 关闭)。

    只有 ISIG 关掉后,写进 pty 的 `\\x03` 才不会被内核转成 SIGINT,而是作为
    普通字节送到 pt 的 key binding 层 —— 这正是真实用户空闲期 Ctrl+C 的通路。
    banner 已出不代表 raw mode 一定生效(prompt_async 进 raw mode 有几个 tick 延迟),
    所以这里显式等 ISIG bit 清零,避免竞态。
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            attrs = termios.tcgetattr(master_fd)
        except OSError:
            time.sleep(0.05)
            continue
        # attrs[3] 是 lflag;ISIG 位清零表示已进 raw/cbreak mode
        if not (attrs[3] & termios.ISIG):
            return
        time.sleep(0.05)
    raise RuntimeError(f"等 raw mode(ISIG 关)超时（{timeout}s）")


def _drain_stdout(proc: subprocess.Popen, extra_wait: float = 0.0) -> bytes:
    """非阻塞读干净 proc.stdout 剩余内容。"""
    if extra_wait:
        time.sleep(extra_wait)
    fd = proc.stdout.fileno()  # type: ignore[union-attr]
    os.set_blocking(fd, False)
    buf = b""
    while True:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if not ready:
            break
        try:
            chunk = os.read(fd, 4096)
        except (BlockingIOError, OSError):
            break
        if not chunk:
            break
        buf += chunk
    os.set_blocking(fd, True)
    return buf


@pytest.mark.e2e
def test_double_ctrl_c_idle_exits_cleanly_without_threading_traceback() -> None:
    """空闲期连按两次 Ctrl+C(真 pty `\\x03`),进程干净退出,stderr 无 threading traceback。

    双击退出走的是真实用户空闲期通路:pt raw mode 下 `\\x03` → c-c binding →
    第一次进"再按一次"窗口,第二次触发退出。
    """
    proc, master_fd = _start_driver_pty()
    pre_stdout = b""
    try:
        pre_stdout = _wait_for_banner(proc)
        _wait_for_raw_mode(master_fd)
        # 第一次 \x03:进入双击窗口(不退)
        os.write(master_fd, b"\x03")
        time.sleep(0.4)
        # 第二次 \x03:触发退出
        if proc.poll() is None:
            os.write(master_fd, b"\x03")
        rest_stdout = _drain_stdout(proc, extra_wait=0.3)
        try:
            _, stderr_b = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr_b = proc.communicate()
    finally:
        os.close(master_fd)
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=2)

    stdout = (pre_stdout + rest_stdout).decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")

    # 关键断言:旧版 input + asyncio.to_thread 路径下第 2 次 Ctrl+C 命中
    # threading._shutdown 时的特征 traceback
    assert "Exception ignored in <module 'threading'>" not in stderr, (
        f"出现 threading traceback，说明输入线程在 Ctrl+C 后没干净退。\n"
        f"stderr:\n{stderr}\n"
        f"stdout:\n{stdout}"
    )
    # 应该看到 "bye"（run() 接住 KI 后 console.print 的）
    assert "bye" in stdout, (
        f"预期看到 'bye' 输出。\nstdout:\n{stdout}\nstderr:\n{stderr}"
    )


@pytest.mark.e2e
def test_ctrl_c_during_idle_prompt_does_not_exit_on_single_press() -> None:
    """空闲提示符按一次 Ctrl+C(真 pty `\\x03`):**不退出**,只提示"再按一次"。

    防误触语义:单次手抖 Ctrl+C 不应让用户丢掉 REPL 会话与跨轮记忆。
    这条走真实用户空闲期通路(pt c-c binding),不是 signal handler 兜底。
    """
    proc, master_fd = _start_driver_pty()
    pre_stdout = b""
    try:
        pre_stdout = _wait_for_banner(proc)
        _wait_for_raw_mode(master_fd)
        os.write(master_fd, b"\x03")
        # 给 REPL 一点时间打印提示
        time.sleep(0.5)
        # 关键断言:进程必须还活着（poll() 返回 None）
        assert proc.poll() is None, (
            f"单次 Ctrl+C 不应退出 REPL，但进程已退 (rc={proc.returncode})"
        )
        extra = _drain_stdout(proc)
        text = (pre_stdout + extra).decode("utf-8", errors="replace")
        assert "再按一次" in text, (
            f"应看到'再按一次'提示。\nstdout:\n{text}"
        )
    finally:
        # 收尾:向 pty 写 Ctrl+D(EOT, \x04)让 prompt_async 拿到 EOF 走干净退出。
        try:
            os.write(master_fd, b"\x04")
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
        os.close(master_fd)


@pytest.mark.e2e
def test_three_sigints_during_tasks_no_traceback() -> None:
    """3 次任务期 Ctrl+C 不出 runners.py:157 traceback。

    任务期(pt 已退出、raw mode 关)真实用户的 Ctrl+C *就是*走 SIGINT signal,
    所以这条保留 os.kill(SIGINT) —— 它是任务期的真实通路,不是抄近路。
    回归网:旧版 asyncio.run 路径下第 3 次必崩,新路径下应每次都干净取消。
    """
    proc, master_fd = _start_driver_pty(slow=True)
    pre_stdout = b""
    try:
        pre_stdout = _wait_for_banner(proc)

        for i in range(3):
            # 起一个慢任务:向 pty 写命令 + 回车
            os.write(master_fd, f"task-{i}\n".encode())
            # 等 task 真起来(靠固定 sleep 等到 sleep(2) 在跑)
            time.sleep(0.5)
            # 任务期发 SIGINT(pt 已退出,这是任务期真实通路)
            os.kill(proc.pid, signal.SIGINT)
            # 等 cancel 路径走完回到提示符
            time.sleep(0.6)

        # 第 4 次发 EOF(Ctrl+D)让 REPL 退
        os.write(master_fd, b"\x04")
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
        os.close(master_fd)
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
def test_double_ctrl_c_shutdown_no_anyio_scope_error() -> None:
    """空闲期双击 Ctrl+C(真 pty `\\x03`)退出 REPL,stderr 无 anyio scope warning。

    方案三(2026-07-07)后 shield 补丁拆除,空闲期 Ctrl+C 不再让 asyncio 底层
    cancel main task,anyio scope 契约在 shutdown 阶段干净。

    - 本测不启 MCP(driver 用 _NoOpApp) —— 只压 REPL 本体的 Ctrl+C + 退出路径;
      anyio scope 问题源在 asyncio task 亲和,与 MCP 与否无关。
    - 关键断言:stderr 无 "different task cancel scope"、"Attempted to
      exit cancel scope"、"Traceback"。
    """
    proc, master_fd = _start_driver_pty()
    pre_stdout = b""
    try:
        pre_stdout = _wait_for_banner(proc)
        _wait_for_raw_mode(master_fd)
        os.write(master_fd, b"\x03")
        time.sleep(0.4)
        if proc.poll() is None:
            os.write(master_fd, b"\x03")
        rest_stdout = _drain_stdout(proc, extra_wait=0.3)
        try:
            _, stderr_b = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr_b = proc.communicate()
    finally:
        os.close(master_fd)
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
