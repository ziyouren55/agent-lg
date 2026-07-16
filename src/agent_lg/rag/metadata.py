"""检索元数据的前缀派生。

层级路径拆成 tag 列表：把「前缀查询」转成「list 包含某 tag」的等值匹配，
使两后端（Chroma/Qdrant）都能原生下推过滤（见 store.py 的下推翻译）。
纯函数，无外部依赖。
"""
from __future__ import annotations


def path_prefixes(source: str) -> list[str]:
    """source 的逐级目录累积前缀 + 完整路径本身。

    "a/b/c.md" -> ["a", "a/b", "a/b/c.md"]；"" -> []。
    """
    if not source:
        return []
    parts = source.split("/")
    out: list[str] = []
    acc = ""
    for p in parts:
        acc = f"{acc}/{p}" if acc else p
        out.append(acc)
    return out


def section_prefixes(section: str) -> list[str]:
    """section 的逐级标题累积前缀（按 " > " 分隔）。

    "X > Y > Z" -> ["X", "X > Y", "X > Y > Z"]；"" -> []。
    """
    if not section:
        return []
    parts = section.split(" > ")
    out: list[str] = []
    acc = ""
    for p in parts:
        acc = f"{acc} > {p}" if acc else p
        out.append(acc)
    return out
