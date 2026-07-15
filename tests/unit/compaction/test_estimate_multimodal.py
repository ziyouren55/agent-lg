from agent_lg.compaction.estimate import (
    _serialize_for_tokenize,
    estimate_chars,
    estimate_tokens,
)
from agent_lg.transcript import FilePart, UserText


def test_estimate_chars_counts_filepart_as_zero():
    parts = [UserText(content="hi"), FilePart(mime="image/png", ref="blob:a")]
    assert estimate_chars(parts) == len("hi")


def test_serialize_skips_filepart_never_feeds_base64():
    parts = [UserText(content="hi"), FilePart(mime="image/png", ref="blob:a")]
    text = _serialize_for_tokenize(parts)
    assert "blob:" not in text
    assert text == "hi"


def test_estimate_tokens_adds_visual_budget_for_image():
    text_only = estimate_tokens([UserText(content="hi")]).tokens
    with_image = estimate_tokens(
        [UserText(content="hi"), FilePart(mime="image/png", ref="blob:a")]
    ).tokens
    assert with_image - text_only >= 1000


def test_estimate_tokens_adds_larger_budget_for_pdf():
    with_pdf = estimate_tokens([FilePart(mime="application/pdf", ref="blob:p")]).tokens
    with_image = estimate_tokens([FilePart(mime="image/png", ref="blob:a")]).tokens
    assert with_pdf > with_image  # PDF 预算严格大于图片(2000 > 1600)
