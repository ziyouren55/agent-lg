from agent_lg.permissions.defaults import is_sensitive


def test_rm_rf_sensitive():
    assert is_sensitive("run_shell", {"command": "rm -rf /tmp/x"}) is not None


def test_sudo_sensitive():
    assert is_sensitive("run_shell", {"command": "sudo apt install"}) is not None


def test_write_git_sensitive():
    assert is_sensitive("write_file", {"path": ".git/config"}) is not None


def test_write_claude_sensitive():
    assert is_sensitive("write_file", {"path": ".claude/settings.json"}) is not None


def test_normal_command_not_sensitive():
    assert is_sensitive("run_shell", {"command": "ls -la"}) is None


def test_normal_write_not_sensitive():
    assert is_sensitive("write_file", {"path": "src/foo.py"}) is None


def test_readonly_tool_never_sensitive():
    # is_sensitive 只对 run_shell 看 command、对 write_file 看 path；
    # 其他工具即使参数含敏感字样也不应命中。
    assert is_sensitive("read_file", {"path": ".git/config"}) is None


def test_relative_ssh_path_sensitive():
    # 回归防护：相对路径 .ssh/config 必须命中（修复 /.ssh/ 漏检后生效）。
    assert is_sensitive("write_file", {"path": ".ssh/config"}) is not None


def test_is_sensitive_covers_edit_tools():
    from agent_lg.permissions.defaults import is_sensitive

    assert is_sensitive("edit_file", {"path": ".git/config"}) is not None
    assert is_sensitive("multi_edit", {"path": "src/.ssh/key"}) is not None
    assert is_sensitive("edit_file", {"path": "normal.py"}) is None
