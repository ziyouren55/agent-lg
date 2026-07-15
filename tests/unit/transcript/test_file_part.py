import pydantic
import pytest

from agent_lg.transcript import FilePart, Part


def test_file_part_defaults_and_fields():
    p = FilePart(mime="image/png", ref="blob:abc")
    assert p.type == "file"
    assert p.mime == "image/png"
    assert p.ref == "blob:abc"
    assert p.filename is None


def test_file_part_is_frozen():
    p = FilePart(mime="image/png", ref="blob:abc")
    with pytest.raises(pydantic.ValidationError):
        p.mime = "image/jpeg"


def test_file_part_json_round_trip():
    p = FilePart(mime="application/pdf", ref="blob:xyz", filename="doc.pdf")
    dumped = p.model_dump_json()
    loaded = FilePart.model_validate_json(dumped)
    assert loaded == p


def test_file_part_deserializes_through_part_union():
    from pydantic import TypeAdapter
    adapter = TypeAdapter(Part)
    obj = adapter.validate_python(
        {"type": "file", "mime": "image/png", "ref": "blob:abc",
         "id": "x", "timestamp": "2026-07-15T00:00:00Z"}
    )
    assert isinstance(obj, FilePart)
