from agent_lg.permissions.matchers import glob_to_regex, match


def test_glob_star():
    assert glob_to_regex("git *").match("git push")
    assert not glob_to_regex("git *").match("npm install")


def test_glob_literal_star_escaped():
    # \* 应匹配字面量星号，不当通配
    assert glob_to_regex(r"echo \*").match("echo *")
    assert not glob_to_regex(r"echo \*").match("echo anything")


def test_match_returns_none_for_unmatched_tool():
    assert match("read_file", {"path": "x"}) is None


def test_match_none_when_no_rule_hits():
    # MVP 无内置 matcher 规则命中时返 None（交给默认档）
    assert match("run_shell", {"command": "ls"}) is None
