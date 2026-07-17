"""验证 agent_lg.evals 包公开 API 完整可导入。

每次修改 __all__ 后此测试会自动捕获遗漏或悬空导出。
不依赖 ragas——包顶层不导 ragas 相关名字,此测试也无需触发 ragas import。
"""

from __future__ import annotations


def test_public_api_importable() -> None:
    import agent_lg.evals as e

    for name in e.__all__:
        assert hasattr(e, name), f"缺导出: {name}"
