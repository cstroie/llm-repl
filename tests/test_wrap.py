from llm_repl import Message, text_width, wrap_text


def test_short_text_is_one_line():
    assert wrap_text("hello", 10) == ["hello"]


def test_empty_text_gives_one_empty_line():
    assert wrap_text("", 10) == [""]


def test_wraps_at_word_boundary():
    assert wrap_text("the quick brown fox", 10) == ["the quick", "brown fox"]


def test_space_exactly_at_width():
    assert wrap_text("abcde fghij", 5) == ["abcde", "fghij"]


def test_long_word_is_split():
    assert wrap_text("abcdefghij", 4) == ["abcd", "efgh", "ij"]


def test_keeps_newlines_and_blank_lines():
    assert wrap_text("a\n\nb", 10) == ["a", "", "b"]


def test_zero_or_negative_width_does_not_loop():
    assert wrap_text("abc", 0) == ["a", "b", "c"]
    assert wrap_text("abc", -5) == ["a", "b", "c"]


def test_carriage_returns_and_tabs():
    assert wrap_text("a\r\nb\tc", 20) == ["a", "b   c"]


def test_wide_characters_use_two_cells():
    lines = wrap_text("日本語のテキスト", 6)
    assert all(text_width(line) <= 6 for line in lines)
    assert "".join(lines) == "日本語のテキスト"


def test_message_wrap_cache_follows_text():
    msg = Message("assistant", "gemma", "one two")
    assert msg.wrapped(20) == [("gemma: ", "one two")]
    msg.text += " three four five"
    rows = msg.wrapped(20)
    assert rows[0][0] == "gemma: " and rows[1][0] == " " * 7
    assert " ".join(b for _, b in rows) == "one two three four five"
