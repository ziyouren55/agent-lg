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
