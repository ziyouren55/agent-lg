from agent_lg.permissions.models import Decision
from agent_lg.permissions.rules import Rule, Ruleset, evaluate

def _no_safety(tool_name, args): return None
def _no_matcher(tool_name, args): return None

def test_default_readonly_allow():
    d, reason = evaluate("read_file", {"path": "x"}, Ruleset([]),
                         safety_fn=_no_safety, matcher_fn=_no_matcher)
    assert d == "allow"
    assert reason == "default"

def test_default_write_ask():
    d, reason = evaluate("write_file", {"path": "x"}, Ruleset([]),
                         safety_fn=_no_safety, matcher_fn=_no_matcher)
    assert d == "ask"

def test_safety_beats_allow():
    # 即使有工具名 allow 规则，safety 命中仍 ask
    rs = Ruleset([Rule(tool_name="run_shell", content=None, behavior="allow")])
    def hit(tool_name, args): return "rm -rf 命中"
    d, reason = evaluate("run_shell", {"command": "rm -rf /"}, rs,
                         safety_fn=hit, matcher_fn=_no_matcher)
    assert d == "ask"
    assert reason == "safety: rm -rf 命中"

def test_deny_beats_allow():
    rs = Ruleset([
        Rule(tool_name="run_shell", content=None, behavior="allow"),
        Rule(tool_name="run_shell", content=None, behavior="deny"),
    ])
    d, _ = evaluate("run_shell", {"command": "ls"}, rs,
                    safety_fn=_no_safety, matcher_fn=_no_matcher)
    assert d == "deny"

def test_session_always_allow_overrides_default():
    rs = Ruleset([Rule(tool_name="run_shell", content=None, behavior="allow")])
    d, reason = evaluate("run_shell", {"command": "ls"}, rs,
                         safety_fn=_no_safety, matcher_fn=_no_matcher)
    assert d == "allow"

def test_matcher_ask():
    def matcher(tool_name, args):
        return ("ask", "git push 需确认")
    d, reason = evaluate("run_shell", {"command": "git push"}, Ruleset([]),
                         safety_fn=_no_safety, matcher_fn=matcher)
    assert d == "ask"
    assert "git push" in reason
