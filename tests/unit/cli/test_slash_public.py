from agent_lg.cli import slash


def test_command_names_sorted_and_nonempty():
    names = slash.command_names()
    assert isinstance(names, list)
    assert "help" in names and "context" in names
    assert names == sorted(names)


def test_help_for_known_and_unknown():
    assert slash.help_for("help")  # 非空
    assert slash.help_for("no-such-cmd") == ""
