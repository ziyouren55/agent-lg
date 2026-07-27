"""Analyzer 分词测试：喂真实中英混排字符串,不 mock jieba。"""

from agent_lg.rag.sparse.analyzer import JiebaAnalyzer, WhitespaceAnalyzer


def test_whitespace_analyzer_splits_and_lowercases():
    a = WhitespaceAnalyzer()
    assert a.analyze("Hello, World  foo") == ["hello", "world", "foo"]


def test_whitespace_analyzer_empty():
    assert WhitespaceAnalyzer().analyze("   ") == []


def test_jieba_analyzer_mixed_zh_en():
    a = JiebaAnalyzer()
    tokens = a.analyze("取消信号 cancel token CancelToken")
    # 中文被 jieba 切出词,英文小写归一,代码标识符保留
    assert "取消" in tokens
    assert "信号" in tokens
    assert "cancel" in tokens
    assert "token" in tokens
    assert "canceltoken" in tokens
    # 无空白/纯标点 token
    assert "" not in tokens
    assert " " not in tokens


def test_jieba_analyzer_drops_punct_and_whitespace():
    a = JiebaAnalyzer()
    tokens = a.analyze("foo, bar.  baz")
    assert tokens == ["foo", "bar", "baz"]
