"""sparse 检索的分词抽象。两后端(Chroma rank_bm25 / Qdrant 原生 sparse)共用同一
套词法口径 —— 评测 baseline 可比,且「一个抽象管词提取」。

命名注意:rag/tokenizer.py 已被 tiktoken 计量占用,故这里叫 Analyzer(搜索引擎领域
术语,不撞名)。同步接口,对齐 rag 检索链其余协议。
"""
from __future__ import annotations

import logging
import re
from typing import Protocol, runtime_checkable

_logger = logging.getLogger(__name__)

# 英文/代码标识符切分:按非字母数字边界切(下划线保留,便于 CancelToken 类标识符)。
_ASCII_TOKEN = re.compile(r"[a-zA-Z0-9_]+")
# 判断一个字符是否 ASCII 字母数字(决定 jieba 词是否走英文归一)。
_HAS_ASCII_ALNUM = re.compile(r"[a-zA-Z0-9]")


@runtime_checkable
class Analyzer(Protocol):
    """文本 → token 列表。异常时由调用方兜底(纯函数,不主动吞异常)。"""

    def analyze(self, text: str) -> list[str]: ...


class WhitespaceAnalyzer:
    """按非字母数字边界切 + 小写归一。零依赖,jieba 缺失/单测注入用。

    对中文:中文字符不含 ASCII 字母数字,会被 _ASCII_TOKEN 整体跳过 → 中文召回弱。
    仅作兜底(不静默 skip),真实中文语料应走 JiebaAnalyzer。
    """

    def analyze(self, text: str) -> list[str]:
        return [t.lower() for t in _ASCII_TOKEN.findall(text)]


class JiebaAnalyzer:
    """中文 jieba 分词 + 英文/代码标识符归一。默认实现。

    流程:jieba.lcut 切全文 → 逐 token:含 ASCII 字母数字的走英文归一(小写、
    按 _ASCII_TOKEN 二次切,处理 jieba 不切的 "CancelToken"),纯中文 token 原样保留,
    纯空白/标点丢弃。jieba 词典模块级单例(首次 import 有 IO)。
    """

    def __init__(self) -> None:
        import jieba  # 模块级单例由 jieba 内部管理;此处 import 触发词典加载

        self._cut = jieba.lcut

    def analyze(self, text: str) -> list[str]:
        out: list[str] = []
        for seg in self._cut(text):
            seg = seg.strip()
            if not seg:
                continue
            if _HAS_ASCII_ALNUM.search(seg):
                # 英文/代码:小写 + 按非字母数字边界二次切(CancelToken → canceltoken)
                out.extend(t.lower() for t in _ASCII_TOKEN.findall(seg))
            elif re.search(r"\w", seg):
                # 纯中文词(含至少一个 word 字符,过滤纯 ASCII 标点如 ',' '.')
                out.append(seg)
        return out
