"""The lines of a cursor file, by clgcur's rules."""

import pytest

from harwood.core import cursorfile


@pytest.mark.parametrize("line, words", [
    ("12.5 3 1 m", ["12.5", "3", "1", "m"]),
    ("12.5 3 1 :order 5", ["12.5", "3", "1", ":order 5"]),
    (":order 5", ["0", "0", "1", ":order 5"]),
    ("  q", ["0", "0", "1", "q"]),
    ("\\040", ["0", "0", "1", "\\040"]),
    ("-1 +2 1 f", ["-1", "+2", "1", "f"]),
    ("# a comment of four words", []),
    ("", [])])
def test_the_position_may_be_left_out(line, words):
    assert cursorfile.words(line, 3) == words


def test_a_heading_is_not_a_key():
    assert cursorfile.words("id x 1 m", 3) == ["id", "x", "1", "m"]
    assert cursorfile.words("q", 3) == ["0", "0", "1", "q"]
    assert cursorfile.words(":order 5", 3) == ["0", "0", "1", ":order 5"]
