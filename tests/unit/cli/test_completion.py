"""Tests for CLI completion: / commands and @ file paths."""
from pathlib import Path
from agent_lg.cli.completion import iter_attachment_files


def test_iter_only_image_pdf(tmp_path: Path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "b.pdf").write_bytes(b"x")
    (tmp_path / "c.py").write_text("x")       # 非图/PDF → 不列
    (tmp_path / "d.txt").write_text("x")      # 非图/PDF → 不列
    got = set(iter_attachment_files(tmp_path))
    assert got == {"a.png", "b.pdf"}


def test_iter_skips_noise_and_dot_dirs(tmp_path: Path):
    (tmp_path / "keep.png").write_bytes(b"x")
    noise = tmp_path / "node_modules"
    noise.mkdir()
    (noise / "x.png").write_bytes(b"x")       # 噪声目录 → 跳
    dot = tmp_path / ".hidden"
    dot.mkdir()
    (dot / "y.png").write_bytes(b"x")         # dot 目录 → 跳
    got = set(iter_attachment_files(tmp_path))
    assert got == {"keep.png"}


def test_iter_nested_relative_posix(tmp_path: Path):
    sub = tmp_path / "sub" / "deep"
    sub.mkdir(parents=True)
    (sub / "z.jpg").write_bytes(b"x")
    got = iter_attachment_files(tmp_path)
    assert "sub/deep/z.jpg" in got


def test_iter_limit(tmp_path: Path):
    for i in range(10):
        (tmp_path / f"f{i}.png").write_bytes(b"x")
    assert len(iter_attachment_files(tmp_path, limit=3)) == 3


# ---------------------------------------------------------------------------
# Task 8: ReplCompleter
# ---------------------------------------------------------------------------
from prompt_toolkit.document import Document
from agent_lg.cli.completion import ReplCompleter


def _complete(comp, text):
    doc = Document(text, cursor_position=len(text))
    return list(comp.get_completions(doc, None))


def test_slash_completion(tmp_path):
    comp = ReplCompleter(tmp_path)
    cs = _complete(comp, "/co")
    texts = {c.text for c in cs}
    assert "context" in texts and "compact" in texts
    # 带说明
    ctx = next(c for c in cs if c.text == "context")
    assert ctx.display_meta_text  # 非空


def test_slash_only_at_line_head(tmp_path):
    comp = ReplCompleter(tmp_path)
    # 句中的 / (如路径) 不触发命令补全
    assert _complete(comp, "看 a/b") == []


def test_at_file_completion(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "shot.png").write_bytes(b"x")
    comp = ReplCompleter(tmp_path)
    cs = _complete(comp, "看看 @sub/sh")
    assert any("sub/shot.png" in c.text for c in cs)


def test_plain_text_no_completion(tmp_path):
    comp = ReplCompleter(tmp_path)
    assert _complete(comp, "普通一句话") == []


def test_at_space_breaks_token(tmp_path):
    """@ 后有空格则 token 中断，不产出候选。"""
    (tmp_path / "test.png").write_bytes(b"x")
    comp = ReplCompleter(tmp_path)
    # @foo 后有空格，token 中断，不应补全
    cs = _complete(comp, "@foo bar")
    assert cs == []


def test_slash_only_lists_all_commands(tmp_path):
    """仅输入 / 时，空 prefix 列出全部命令候选。"""
    comp = ReplCompleter(tmp_path)
    cs = _complete(comp, "/")
    texts = {c.text for c in cs}
    # 应列出已知命令，如 help、context 等
    assert "help" in texts
    assert "context" in texts
    assert len(texts) > 1  # 不只一个命令


# ---------------------------------------------------------------------------
# Task 9: StdinInputSource 接 completer
# ---------------------------------------------------------------------------
import asyncio
from prompt_toolkit.completion import ThreadedCompleter
from agent_lg.cli.stdin_source import StdinInputSource


def test_stdin_source_wires_completer(tmp_path):
    loop = asyncio.new_event_loop()
    try:
        src = StdinInputSource(loop, completer=ReplCompleter(tmp_path))
        # PromptSession 拿到 completer,且被 ThreadedCompleter 包裹(不阻塞输入)
        assert isinstance(src._session.completer, ThreadedCompleter)
    finally:
        loop.close()


def test_stdin_source_no_completer_default(tmp_path):
    loop = asyncio.new_event_loop()
    try:
        src = StdinInputSource(loop)
        assert src._session.completer is None
    finally:
        loop.close()
