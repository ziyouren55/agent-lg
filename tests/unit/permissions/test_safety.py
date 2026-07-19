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
