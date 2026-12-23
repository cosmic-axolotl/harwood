"""Freeze what XStarFinder's window does beyond the first pass -> window.npz: the PSF made
again once the stars are known (XPsf_Extract with Rep set) and the PSF's support
(XImage_Support), run in GDL as build.py does, on field.py's field.

    .venv/bin/python tests/data/gdl_starfinder/build_window.py

The stars known are starfinder1's, frozen in starfinder.npz.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import gdl_runner as gdl  # noqa: E402

AGAIN = ("stars = image_model(x, y, f, 192, 192, psf) & "
         "psf_extract, xs, ys, x2, y2, image, 64, psf_e, psf_fwhm, background, "
         "N_FWHM_BACK = 9, N_FWHM_FIT = 2, INTERP_TYPE = 'I'{upper}, N_FWHM_MATCH = 1, "
         "N_WIDTH = 3, MAG_FAC = 2, AVGTYPE = 2, RAD_NORM = 1.0, STARS = stars, PSF = psf, "
         "X_STARS = x, Y_STARS = y, FLUXES = f")
#: XSTARFINDER brings the PSF to a total of 1, twice, after each step.
SUPPORT = ("m = get_max(psf) & a = circ_mask(psf, m[0], m[1], 12) & "
           "b = image_core(psf, thr, X = m[0], Y = m[1]) & "
           "c = image_core(a, thr, X = m[0], Y = m[1]) & "
           "for rep = 1, 2 do c = c / total(c)")


def main():
    if not gdl.available():
        sys.exit(f"no GDL at {gdl.GDL} or no StarFinder at {gdl.SOURCES}")
    z = np.load(HERE / "starfinder.npz")
    known = {k: z[f"starfinder1.{k}"] for k in "xyf"}
    base = {"image": z["input.image"], "psf": z["input.psf"],
            "background": z["psf_extract2.background"], "xs": z["psf_extract2.in.xs"],
            "ys": z["psf_extract2.in.ys"], "up": z["psf_extract2.in.up"], **known}
    saved = {}
    r = gdl.run(AGAIN.format(upper=", UPPER_LEVEL = up"), base, ["psf_e", "psf_fwhm"])
    saved |= {f"again_sat.{k}": v for k, v in r.items() if k != "_log"}
    # Without a saturation level, from the two stars that are below it
    unsat = z["input.image"][base["ys"], base["xs"]] < base["up"]
    some = {**base, "xs": base["xs"][unsat], "ys": base["ys"][unsat]}
    r = gdl.run(AGAIN.format(upper=""), some, ["psf_e", "psf_fwhm"])
    saved |= {f"again.{k}": v for k, v in r.items() if k != "_log"}
    saved |= {"again.in.xs": some["xs"], "again.in.ys": some["ys"]}
    thr = np.float32(z["input.psf"].max() / 300)
    r = gdl.run(SUPPORT, {"psf": z["input.psf"], "thr": thr}, ["a", "b", "c"])
    saved |= {f"support.{k}": v for k, v in r.items() if k != "_log"} | {"support.in.thr": thr}
    np.savez_compressed(HERE / "window.npz", **saved)
    print({k: np.shape(v) for k, v in saved.items()})


if __name__ == "__main__":
    main()
