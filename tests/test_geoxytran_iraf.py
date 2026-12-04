"""geoxytran against IRAF's own output.

tests/data/iraf_geoxytran holds two coordinate files -- one with comments, blank
lines, tabs, extra columns, a bad value, a short line, sexagesimal and exponent
notation -- four of the geomap databases of tests/data/iraf_geomap, and what
IRAF 2.18's geoxytran wrote for each case of cases.py (forward and backward, real
and double, linear and geometric, the parameters that override the record,
columns, formats, min_sigdigits, and no database at all), with the warnings it
printed (.err). runiraf.py is the PyRAF script.

One exception, x_magd: with a legendre or chebyshev record and xmag, ymag,
xrotation or yrotation given, IRAF's geo_rotmag multiplies the y term of the x
surface by a y range it has not set -- a static that starts at zero -- and so
drops it. harwood keeps the term; that case's x column is left out.
"""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_geoxytran"
_spec = importlib.util.spec_from_file_location("geoxytran_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
CASES = _cases.CASES


def _drop_x(lines):
    out = []
    for line in lines:
        words = line.split()
        out.append(" ".join(words[1:]) if words and not line.lstrip().startswith("#")
                   else line)
    return out


@pytest.mark.parametrize("tag", list(CASES))
def test_geoxytran_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("list.txt", "cols.txt", "g_def.db", "d_leg.db", "d_dbl.db", "g_rot.db"):
        shutil.copy(REF / name, name)
    source, db, record, kw = CASES[tag]
    r = get_task("geoxytran").run(dict(input=[source], output=["out.txt"], database=db,
                                       transforms=[record] if record else [], **kw))
    ours = Path("out.txt").read_text().splitlines()
    iraf = (REF / f"{tag}.out").read_text().splitlines()
    if tag == "x_magd":
        ours, iraf = _drop_x(ours), _drop_x(iraf)
    assert ours == iraf
    assert [w.message for w in r.warnings] == (REF / f"{tag}.err").read_text().splitlines()


def test_no_output_prints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(REF / "list.txt", "list.txt")
    r = get_task("geoxytran").run(dict(input=["list.txt"], xshift=1.0))
    assert r.stdout and r.stdout[0].splitlines()[0] == "# a list of positions"
