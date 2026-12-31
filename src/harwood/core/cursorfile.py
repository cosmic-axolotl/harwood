"""A line of a cursor file, as IRAF's clgcur takes it (etc/clgcur.x)."""

from __future__ import annotations


def words(line: str, most: int) -> list[str]:
    """`x y wcs key ...` cut in words, the last one whole after `most` cuts. The position may
    be left out, `:order 5` or `q` alone: it is 0 0 1 then. Nothing for a comment."""
    text = line.strip()
    if not text or text.startswith("#"):
        return []
    first = text.split(None, 1)[0]
    # a key is one character, or its octal; anything longer is a table's heading, say
    if text[0] not in "+-.0123456789" and (len(first) == 1 or first[0] in ":\\"):
        text = f"0 0 1 {text}"
    return text.split(None, most)
