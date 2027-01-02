import argparse

import llm_repl

INI = """
[server]
url = http://ini/v1
[model]
model = ini-model
[authentication]
api_key = ini-key
[defaults]
system = Be nice.
context = 7
stream = true
tools = yes
think = low
timeout = 60
"""


def parse(*argv):
    return llm_repl.build_arg_parser().parse_args(list(argv))


def test_read_config(tmp_path):
    path = tmp_path / "c.ini"
    path.write_text(INI)
    cfg = llm_repl.read_config_file(str(path))
    assert cfg == {"url": "http://ini/v1", "model": "ini-model", "key": "ini-key", "system": "Be nice.",
                   "context": 7, "stream": True, "tools": True, "think": "low", "timeout": 60.0}


def test_bad_values_are_skipped(tmp_path, capsys):
    path = tmp_path / "c.ini"
    path.write_text("[defaults]\ncontext = many\nstream = sure\n[authentication]\napi_key =\n")
    assert llm_repl.read_config_file(str(path)) == {}
    assert "context" in capsys.readouterr().err


def test_missing_file():
    assert llm_repl.read_config_file("/nonexistent/x.ini") == {}


def test_config_used_when_no_cli(tmp_path):
    path = tmp_path / "c.ini"
    path.write_text(INI)
    s = llm_repl.resolve_settings(parse(), llm_repl.read_config_file(str(path)), {})
    assert (s.url, s.model, s.key, s.context, s.stream, s.tools, s.think, s.timeout) == (
        "http://ini/v1", "ini-model", "ini-key", 7, True, True, "low", 60.0)


def test_cli_overrides_config(tmp_path):
    path = tmp_path / "c.ini"
    path.write_text(INI)
    args = parse("--url", "http://cli/v1", "--no-stream", "--no-tools", "--context", "5", "--think", "HIGH")
    s = llm_repl.resolve_settings(args, llm_repl.read_config_file(str(path)), {})
    assert s.url == "http://cli/v1" and not s.stream and not s.tools and s.context == 5 and s.think == "high"


def test_api_key_precedence():
    cfg = {"key": "from-config"}
    env = {llm_repl.API_KEY_ENV: "from-env", "OPENAI_API_KEY": "never"}
    assert llm_repl.resolve_settings(parse("--key", "cli"), cfg, env).key == "cli"
    assert llm_repl.resolve_settings(parse(), cfg, env).key == "from-env"
    assert llm_repl.resolve_settings(parse(), cfg, {"OPENAI_API_KEY": "never"}).key == "from-config"


def test_defaults_and_invalid_think(capsys):
    s = llm_repl.resolve_settings(parse(), {"think": "ultra"}, {})
    assert isinstance(s, argparse.Namespace)
    assert (s.stream, s.tools, s.context, s.think, s.timeout) == (False, False, 5, "default", 300.0)
    assert "ultra" in capsys.readouterr().err
