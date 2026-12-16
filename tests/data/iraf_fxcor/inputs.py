"""fxcor's gabarito inputs: python inputs.py <folder> (harwood's venv).

rvidlines' G star (../iraf_rvidlines/rvid_inputs.py: Hbeta, Mg b, Fe) as the
template, at rest, with VHELIO 0; the same star as the objects, at +350 km/s,
at -1200 km/s on a finer grid (so fxcor rebins), at +350 km/s on a log-linear
grid (DC-FLAG 1), and as a two-aperture multispec (+350 and +900 km/s); a
second template at +100 km/s (VHELIO 100) and one with no dispersion. tmplx and
objx, objmid, objfar carry EXPTIME, so their HJD and heliocentric velocities are
computed (objx at CTIO, objmid by UTMIDDLE, objfar at z 0.23)."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "iraf_rvidlines"))
import rvid_inputs as R  # noqa: E402

C = R.C


def loglin(where, name, lw0, dlw, data, **cards):
    h = fits.Header()
    h.update({"OBJECT": name, "CRVAL1": lw0, "CRPIX1": 1.0, "CDELT1": dlw, "CD1_1": dlw,
              "CTYPE1": "LINEAR", "WCSDIM": 1, "DC-FLAG": 1,
              "WAT0_001": "system=equispec",
              "WAT1_001": "wtype=linear label=Wavelength units=angstroms",
              "APNUM1": "1 1 100.00 110.00"})
    h.update(cards)
    fits.writeto(where / f"{name}.fits", np.asarray(data, np.float32), h, overwrite=True)


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(21)
    ws = 4800.0 + 0.8 * np.arange(700)
    R.linear(where, "tmpl", 4800.0, 0.8, R.absorb(ws, 0.0, 1.4)
             + rng.normal(0, 1.0, ws.size), VHELIO=0.0, **R.HEAD)
    R.linear(where, "tmpl100", 4800.0, 0.8, R.absorb(ws, 100.0 / C, 1.4)
             + rng.normal(0, 1.0, ws.size), VHELIO=100.0, **R.HEAD)
    R.linear(where, "obj1", 4800.0, 0.8, R.absorb(ws, 350.0 / C, 1.6)
             + rng.normal(0, 4.0, ws.size), **R.HEAD)
    wf = 4790.0 + 0.7 * np.arange(820)
    R.linear(where, "obj2", 4790.0, 0.7, R.absorb(wf, -1200.0 / C, 1.6)
             + rng.normal(0, 4.0, wf.size), **R.HEAD)
    lw = np.log10(4810.0) + 6.5e-5 * np.arange(700)
    loglin(where, "objlog", float(lw[0]), 6.5e-5, R.absorb(10 ** lw, 350.0 / C, 1.6)
           + rng.normal(0, 4.0, lw.size), **R.HEAD)
    timed = {**R.HEAD, "EXPTIME": 1200.0}
    R.linear(where, "tmplx", 4800.0, 0.8, R.absorb(ws, 0.0, 1.4)
             + rng.normal(0, 1.0, ws.size), VHELIO=-12.5, **timed)
    R.linear(where, "objx", 4800.0, 0.8, R.absorb(ws, 350.0 / C, 1.6)
             + rng.normal(0, 4.0, ws.size), **{**timed, "UT": "06:10:00",
                                                "OBSERVAT": "ctio"})
    R.linear(where, "objmid", 4800.0, 0.8, R.absorb(ws, 2500.0 / C, 1.6)
             + rng.normal(0, 4.0, ws.size), **{**timed, "UTMIDDLE": "23:50:00"})
    R.linear(where, "objfar", 4800.0, 0.8, R.absorb(ws, 70000.0 / C, 1.6)
             + rng.normal(0, 3.0, ws.size), **timed)
    fits.writeto(where / "nodisp.fits", R.absorb(ws, 0.0, 1.4).astype(np.float32),
                 fits.Header({"OBJECT": "nodisp"}), overwrite=True)
    two = np.vstack([R.absorb(ws, v / C, 1.6) + rng.normal(0, 4.0, ws.size)
                     for v in (350.0, 900.0)]).astype(np.float32)
    h = fits.Header()
    h.update({"OBJECT": "pair", "WCSDIM": 2, "CTYPE1": "MULTISPE", "CTYPE2": "MULTISPE",
              "CD1_1": 1.0, "CD2_2": 1.0, "LTM1_1": 1.0, "LTM2_2": 1.0,
              "WAT0_001": "system=multispec",
              "WAT1_001": "wtype=multispec label=Wavelength units=angstroms"})
    wat = ('wtype=multispec spec1 = "1 1 0 4800. 0.8 700 0. 10. 20."'
           ' spec2 = "2 2 0 4800. 0.8 700 0. 30. 40."')
    for k in range(0, len(wat), 68):
        h[f"WAT2_{k // 68 + 1:03d}"] = wat[k:k + 68]
    h.update(R.HEAD)
    fits.writeto(where / "pair.fits", two, h, overwrite=True)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
