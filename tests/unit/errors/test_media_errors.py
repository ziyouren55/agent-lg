from agent_lg.errors import AgentError, MediaError, MediaUnsupportedError


def test_media_error_is_agent_error():
    assert issubclass(MediaError, AgentError)
    err = MediaError("blob gone")
    assert isinstance(err, AgentError)
    assert str(err) == "blob gone"


def test_media_unsupported_is_media_error():
    assert issubclass(MediaUnsupportedError, MediaError)
    assert issubclass(MediaUnsupportedError, AgentError)
    err = MediaUnsupportedError("PDF on openai unsupported")
    assert isinstance(err, MediaError)
