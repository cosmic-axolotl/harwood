"""Text with numbers, compared as each platform allows.

On Linux, where IRAF 2.18 made the references, ours must be IRAF's to the last
character. Windows has another math library, which moves the last bits of a
fit; there the words must be the same, whole numbers must be equal, and any
other number may differ by one unit in its last printed place, by a part in a
million, or by 1E-9 (the rms of a fit that is exact is only rounding).
"""

import re
import sys

NUMBER = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[EeDd][-+]?\d+)?")


def _near(a, b):
    if not re.search(r"[.EeDd]", a + b):
        return int(a) == int(b)
    x, y = (float(re.sub("[Dd]", "E", s)) for s in (a, b))
    last = 0.0
    if not re.search(r"[EeDd]", a + b):
        last = 1.001 * 10.0 ** -min(len(s.partition(".")[2]) for s in (a, b))
    return abs(x - y) <= max(last, 1e-6 * max(abs(x), abs(y)), 1e-9)


def differences(ours, theirs):
    """The pairs of lines that are not the same within the tolerance."""
    if len(ours) != len(theirs):
        return [(f"{len(ours)} lines", f"{len(theirs)} lines")]
    bad = []
    for a, b in zip(ours, theirs, strict=True):
        words = [" ".join(NUMBER.sub(" # ", s).split()) for s in (a, b)]
        if words[0] != words[1] or not all(
                map(_near, NUMBER.findall(a), NUMBER.findall(b))):
            bad.append((a, b))
    return bad


def _whole(lines):
    """Header cards with the WATn_nnn pieces joined: a number may be cut by one."""
    out, wat = [], {}
    for s in lines:
        m = re.match(r"(WAT\d)_\d{3}= '(.*)'", s)
        if m:
            wat[m[1]] = wat.get(m[1], "") + m[2]
        else:
            out.append(s)
    return out + [f"{k} {v}" for k, v in sorted(wat.items())]


def same(ours, theirs, note="", exact=None):
    """Assert that two texts, or two lists of lines, are the same."""
    if exact is None:
        exact = sys.platform != "win32"
    if exact or ours is None or theirs is None:
        assert ours == theirs, note
        return
    a, b = (_whole(t.splitlines() if isinstance(t, str) else t) for t in (ours, theirs))
    assert not differences(a, b), note
