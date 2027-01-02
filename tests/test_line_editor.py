import curses

from llm_repl import LineEditor, load_history, save_history


def typed(editor, text):
    for ch in text:
        editor.handle_key(ch)


def test_insert_and_cursor_keys():
    e = LineEditor()
    typed(e, "helo")
    e.handle_key(curses.KEY_LEFT)
    typed(e, "l")
    assert e.text == "hello" and e.pos == 4
    e.handle_key(curses.KEY_HOME)
    typed(e, ">")
    e.handle_key(curses.KEY_END)
    typed(e, "!")
    assert e.text == ">hello!"


def test_unicode_input():
    e = LineEditor()
    typed(e, "ăîșț 日本")
    assert e.text == "ăîșț 日本"


def test_deletions():
    e = LineEditor()
    typed(e, "one two three")
    e.handle_key("\x17")
    assert e.text == "one two "
    e.handle_key("\x7f")
    e.handle_key(curses.KEY_BACKSPACE)
    assert e.text == "one tw"
    e.handle_key("\x01")
    e.handle_key(curses.KEY_DC)
    assert e.text == "ne tw"
    e.handle_key(curses.KEY_RIGHT)
    e.handle_key("\x0b")
    assert e.text == "n"
    e.handle_key("\x05")
    e.handle_key("\x15")
    assert e.text == "" and e.pos == 0


def test_actions():
    e = LineEditor()
    assert e.handle_key("\x04") == "eof"
    assert e.handle_key("\x03") == "interrupt"
    typed(e, "x")
    assert e.handle_key("\x04") is None
    assert e.handle_key("\r") == "submit"
    assert e.handle_key(curses.KEY_ENTER) == "submit"
    assert e.handle_key(curses.KEY_PPAGE) == "unhandled"


def test_ctrl_j_inserts_newline():
    e = LineEditor()
    typed(e, "a\nb")
    assert e.text == "a\nb"
    assert e.view(10) == ("a\u21b5b", 3)


def test_history_navigation_keeps_draft():
    e = LineEditor(["first", "second"])
    typed(e, "draft")
    e.handle_key(curses.KEY_UP)
    assert e.text == "second"
    e.handle_key(curses.KEY_UP)
    e.handle_key(curses.KEY_UP)
    assert e.text == "first"
    e.handle_key(curses.KEY_DOWN)
    e.handle_key(curses.KEY_DOWN)
    assert e.text == "draft"


def test_submit_records_history_without_duplicates():
    e = LineEditor()
    for _ in range(2):
        typed(e, "same")
        assert e.submit() == "same"
    typed(e, "   ")
    e.submit()
    assert e.history == ["same"] and e.text == ""


def test_completion():
    e = LineEditor(completions=["/model", "/models", "/help"])
    typed(e, "/h")
    assert e.handle_key("\t") == "complete"
    assert e.text == "/help "
    e.clear()
    typed(e, "/mo")
    e.handle_key("\t")
    assert e.text == "/model" and e.matches == ["/model", "/models"]
    e.clear()
    typed(e, "hello")
    e.handle_key("\t")
    assert e.text == "hello"


def test_view_scrolls_horizontally():
    e = LineEditor()
    typed(e, "abcdefghij")
    text, cursor = e.view(5)
    assert text == "ghij" and cursor == 4
    e.handle_key(curses.KEY_HOME)
    assert e.view(5) == ("abcde", 0)
    assert e.view(0) == ("", 0)


def test_view_with_wide_characters():
    e = LineEditor()
    typed(e, "日本語日本語")
    text, cursor = e.view(6)
    assert cursor <= 5


def test_history_file_round_trip(tmp_path):
    path = tmp_path / "hist"
    save_history(str(path), ["one", "multi\nline", "ăș"])
    assert load_history(str(path)) == ["one", "multi\nline", "ăș"]
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert load_history(str(tmp_path / "missing")) == []


def _reader(chars):
    it = iter(chars)

    def read():
        try:
            return next(it)
        except StopIteration:
            raise curses.error("no input")
    return read


def test_escape_sequence_stops_at_final_byte():
    from llm_repl import ESCAPE_KEYS, _read_escape_sequence
    assert _read_escape_sequence(_reader("[Cz")) == "[C"
    assert _read_escape_sequence(_reader("[200~hello")) == "[200~"
    assert _read_escape_sequence(_reader("OAx")) == "OA"
    assert _read_escape_sequence(_reader("")) == ""
    assert _read_escape_sequence(_reader("x[")) == "x"
    assert ESCAPE_KEYS["[5~"] == curses.KEY_PPAGE
