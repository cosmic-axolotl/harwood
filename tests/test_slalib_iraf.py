"""core.slalib against SLALIB as IRAF 2.18 compiles it (f2c, libf2c's d_mod,
slEVP's single precision), bit for bit: tests/data/iraf_slalib/gabarito.json was
written by gen.py calling IRAF's libslalib.a through ctypes."""

import json
from pathlib import Path

import pytest

from harwood.core import slalib as S

ROWS = json.loads((Path(__file__).parent / "data" / "iraf_slalib" / "gabarito.json").read_text())


def _f(x):
    if isinstance(x, list):
        return [_f(v) for v in x]
    return float.fromhex(x)


CALLS = {
    "prcs1": lambda r, d, ep, ep2, mjd, eq: S.prcs(1, ep, ep2, r, d),
    "prcs2": lambda r, d, ep, ep2, mjd, eq: S.prcs(2, ep, ep2, r, d),
    "addet": lambda r, d, ep, ep2, mjd, eq: S.addet(r, d, ep),
    "subet": lambda r, d, ep, ep2, mjd, eq: S.subet(r, d, ep),
    "fk45z": lambda r, d, ep, ep2, mjd, eq: S.fk45z(r, d, ep),
    "fk54z": lambda r, d, ep, ep2, mjd, eq: S.fk54z(r, d, ep),
    "fk5hz": lambda r, d, ep, ep2, mjd, eq: S.fk5hz(r, d, ep),
    "hfk5z": lambda r, d, ep, ep2, mjd, eq: S.hfk5z(r, d, ep),
    "eqgal": lambda r, d, ep, ep2, mjd, eq: S.eqgal(r, d),
    "galeq": lambda r, d, ep, ep2, mjd, eq: S.galeq(r, d),
    "galsup": lambda r, d, ep, ep2, mjd, eq: S.galsup(r, d),
    "supgal": lambda r, d, ep, ep2, mjd, eq: S.supgal(r, d),
    "eqecl": lambda r, d, ep, ep2, mjd, eq: S.eqecl(r, d, mjd),
    "ecleq": lambda r, d, ep, ep2, mjd, eq: S.ecleq(r, d, mjd),
    "pm": lambda r, d, ep, ep2, mjd, eq: S.pm(r, d, 1e-7, -2e-7, 0.1, 20.0, ep, ep2),
    "nutc": lambda r, d, ep, ep2, mjd, eq: S.nutc(mjd),
    "evp": lambda r, d, ep, ep2, mjd, eq: S.evp(mjd, eq),
    "map": lambda r, d, ep, ep2, mjd, eq: S.map_(r, d, 0.0, 0.0, 0.0, 0.0, eq or 2000.0, mjd),
    "amp": lambda r, d, ep, ep2, mjd, eq: S.amp(r, d, mjd, eq or 2000.0),
}


def _lists(x):
    return [_lists(v) for v in x] if isinstance(x, (list, tuple)) else x


@pytest.mark.parametrize("name", list(CALLS))
def test_slalib_is_iraf_s(name):
    for row in ROWS:
        args = _f(row["in"])
        assert _lists(CALLS[name](*args)) == _f(row[name]), (name, row["in"])


def test_caldj():
    assert S.caldj(1992, 3, 14) == (48695.0, 0)
    assert S.caldj(49, 3, 1)[0] == S.cldj(2049, 3, 1)[0]
    assert S.caldj(1900, 2, 29)[1] == 3
    assert S.caldj(1992, 13, 1)[1] == 2
