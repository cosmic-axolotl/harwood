"""hpctran against IRAF 2.18 through PyRAF: tests/data/iraf_hpctran, ~400
conversions -- positions to rows and rows to positions, nested and ring, at
nside 1 to 8192, at the poles, the 0 / 360 seam and the polar caps' edge, in
degrees, hours and radians. iraf.out holds what IRAF printed for each; for
ang2row its echo of lng and lat is the CL's reading of them, so only the row
is compared there."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_hpctran"
_spec = importlib.util.spec_from_file_location("hpctran_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


def test_hpctran_is_iraf_s():
    said = (REF / "iraf.out").read_text().splitlines()
    wrong = []
    for (d, nside, mt, cu, v), iraf in zip(_cases.CASES, said, strict=True):
        if d == "ang2row":
            r = get_task("hpctran").run(dict(lng=v[0], lat=v[1], nside=nside, maptype=mt,
                                             cunits=cu, direction=d))
            ok = r.stdout[0].split()[0] == iraf.split()[0]
        else:
            r = get_task("hpctran").run(dict(row=v, nside=nside, maptype=mt, cunits=cu,
                                             direction=d))
            ok = r.stdout[0] == iraf
            if sys.platform == "win32" and not ok:      # its sines end in another bit
                ok = np.allclose(np.array(r.stdout[0].split(), float),
                                 np.array(iraf.split(), float), rtol=1e-12, atol=0)
        if not ok:
            wrong.append((d, nside, mt, cu, v, r.stdout[0], iraf))
    assert not wrong, wrong[:5]
