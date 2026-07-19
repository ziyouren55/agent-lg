"""记忆库磁盘 I/O 层。

MemoryStore 封装对 memory_dir 的全部读写操作，供 remember 工具（B5）和
write 图节点（B2）共同使用。不含缓存、watch 或 delete 逻辑。
"""
from __future__ import annotations

import fcntl
import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from agent_lg.memory.models import Memory, MemoryIndexEntry
from agent_lg.memory.paths import index_file, topic_file

logger = logging.getLogger(__name__)

# 索引行格式: - [Title](file.md) — one-line hook
_INDEX_LINE_RE = re.compile(
    r"^\s*-\s+\[(?P<title>[^\]]+)\]\((?P<file>[^)]+)\)\s+—\s+(?P<hook>.+)$"
)

# frontmatter 字段顺序（序列化时保持一致）
_FM_FIELDS = ("name", "description", "type", "origin_session_id", "created_at")


class MemoryStore:
    """对 memory_dir 的全部磁盘读写操作。"""

    def __init__(self, memory_dir: Path) -> None:
        self._dir = memory_dir

    # ------------------------------------------------------------------
    # 索引
    # ------------------------------------------------------------------

    def read_index(self) -> list[MemoryIndexEntry]:
        """读取 MEMORY.md 并解析为 MemoryIndexEntry 列表；文件缺失返回 []。"""
        text = self.read_index_text()
        if not text:
            return []
        entries: list[MemoryIndexEntry] = []
        for line in text.splitlines():
            m = _INDEX_LINE_RE.match(line)
            if m:
                entries.append(
                    MemoryIndexEntry(
                        title=m.group("title").strip(),
                        file=m.group("file").strip(),
                        hook=m.group("hook").strip(),
                    )
                )
        return entries

    def read_index_text(self) -> str:
        """读取 MEMORY.md 原文；文件缺失返回 ""。"""
        path = index_file(self._dir)
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            logger.warning("read_index_text: failed to read %s", path, exc_info=True)
            return ""

    # ------------------------------------------------------------------
    # Topic 文件
    # ------------------------------------------------------------------

    def list_memories(self) -> list[Memory]:
        """读取所有 topic .md（排除 MEMORY.md 和 .cursor.json）；解析失败单条 warn 跳过。"""
        if not self._dir.exists():
            return []
        memories: list[Memory] = []
        for path in sorted(self._dir.glob("*.md")):
            if path.name == "MEMORY.md":
                continue
            try:
                text = path.read_text(encoding="utf-8")
                memories.append(self._parse_frontmatter(text))
            except Exception:
                logger.warning("list_memories: failed to parse %s", path, exc_info=True)
        return memories

    def read_memory(self, file_name: str) -> Memory | None:
        """读取单个 topic 文件；缺失或解析失败返回 None。"""
        path = self._dir / file_name
        if not path.exists():
            return None
        try:
            text = path.read_text(encoding="utf-8")
            return self._parse_frontmatter(text)
        except Exception:
            logger.warning("read_memory: failed to parse %s", path, exc_info=True)
            return None

    def write(self, mem: Memory) -> None:
        """写 topic 文件并更新 MEMORY.md 索引一行；用阻塞 flock 防并发损坏。"""
        self._dir.mkdir(parents=True, exist_ok=True)
        index_path = index_file(self._dir)

        with self._lock(index_path):
            # 1. 写 topic 文件
            dest = topic_file(self._dir, mem.name)
            dest.write_text(self._dump_frontmatter(mem), encoding="utf-8")

            # 2. 更新 MEMORY.md 索引
            new_line = f"- [{mem.name}]({mem.name}.md) — {mem.description}"
            if index_path.exists():
                lines = index_path.read_text(encoding="utf-8").splitlines(keepends=True)
                # 替换已存在的同 file 行
                replaced = False
                new_lines: list[str] = []
                for line in lines:
                    m = _INDEX_LINE_RE.match(line.rstrip("\n"))
                    if m and m.group("file").strip() == f"{mem.name}.md":
                        new_lines.append(new_line + "\n")
                        replaced = True
                    else:
                        new_lines.append(line)
                if not replaced:
                    # 确保以换行结尾后追加
                    if new_lines and not new_lines[-1].endswith("\n"):
                        new_lines[-1] += "\n"
                    new_lines.append(new_line + "\n")
                index_path.write_text("".join(new_lines), encoding="utf-8")
            else:
                index_path.write_text(new_line + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # frontmatter 序列化 / 解析
    # ------------------------------------------------------------------

    def _dump_frontmatter(self, mem: Memory) -> str:
        """将 Memory 序列化为 frontmatter + body 的 Markdown 文本。"""
        data = mem.model_dump()
        lines = ["---\n"]
        for field in _FM_FIELDS:
            value = data.get(field, "")
            lines.append(f"{field}: {value}\n")
        lines.append("---\n")
        lines.append(data.get("body", ""))
        return "".join(lines)

    def _parse_frontmatter(self, text: str) -> Memory:
        """将 frontmatter + body 的 Markdown 文本解析为 Memory。

        格式：---\\n<key: value 行>\\n---\\n<body>。
        仅按前两个 '---' fence 分割（find 取第一个 \\n---）；body 中含 '---' 行会截断解析（MVP 范围外，不支持）。
        """
        if not text.startswith("---"):
            raise ValueError("missing frontmatter opening fence")

        # 找第一个 --- 后的内容
        after_first = text[3:]  # 跳过开头 "---"
        # 剥掉紧随的换行
        if after_first.startswith("\n"):
            after_first = after_first[1:]

        # 找第二个 ---
        close_idx = after_first.find("\n---")
        if close_idx == -1:
            raise ValueError("missing frontmatter closing fence")

        fm_text = after_first[:close_idx]
        body = after_first[close_idx + 4:]  # skip "\n---"
        # body 以 "\n" 开头则去掉一个
        if body.startswith("\n"):
            body = body[1:]

        fields: dict[str, str] = {}
        for line in fm_text.splitlines():
            if ":" in line:
                key, _, val = line.partition(":")
                fields[key.strip()] = val.strip()

        return Memory(
            name=fields.get("name", ""),
            description=fields.get("description", ""),
            type=fields.get("type", "user"),  # type: ignore[arg-type]
            origin_session_id=fields.get("origin_session_id", ""),
            created_at=fields.get("created_at", ""),
            body=body,
        )

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    @contextmanager
    def _lock(self, index_path: Path) -> Iterator[None]:
        """阻塞独占 flock，序列化对 memory_dir 的并发写入。"""
        # 锁文件与索引同目录，不依赖索引本身存在
        lock_path = self._dir / ".memory.lock"
        fh = lock_path.open("a")
        try:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)  # blocking
            except OSError:
                logger.warning("_lock: failed to acquire flock %s", lock_path, exc_info=True)
                fh.close()
                raise
            logger.debug("acquired memory lock: %s", lock_path)
            try:
                yield
            finally:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    logger.warning("_lock: failed to release flock %s", lock_path, exc_info=True)
        finally:
            fh.close()
