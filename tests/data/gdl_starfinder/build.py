"""Freeze StarFinder's answers on the synthetic field (field.py) -> starfinder.npz.

Runs StarFinder 1.8.2b's IDL code in GDL (gdl_runner.py: GDL 1.1.3, the IDL sources from
INAF; neither is in harwood). Each case is the IDL call as XStarFinder makes it with its
default parameters. The npz holds the inputs too, so the tests need neither GDL nor field.py.

    .venv/bin/python tests/data/gdl_starfinder/build.py

StarFinder's own deblending defect (gdl_runner.FIXES["deblend"]) is fixed in the runs that
deblend: harwood does what the code means to do.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import field  # noqa: E402
import gdl_runner as gdl  # noqa: E402

SF_OUT = ["x", "y", "f", "sx", "sy", "sf", "c"]
SF_CALL = ("starfinder, image, psf, BACK_BOX = bb, CUBIC = -0.5, thr, REL_THRESHOLD = 1B, "
           "/PRE_SMOOTH, NOISE_STD = noise, 0.7, CORREL_MAG = 2, INTERP_TYPE = 'I', "
           "MIN_DISTANCE = 1.0, /SILENT{extra}, x, y, f, sx, sy, sf, c")


def cases(d):
    """name -> (script, inputs, outputs, fixes)."""
    img, noise, psf = d["image"], d["noise"], d["psf"]
    out = {}
    out["background"] = (
        "b2 = image_background(image, 33, /CUBIC) & "
        "b3 = estimate_background(image, 24, /SKY_MEDIAN, /CUBIC)",
        {"image": img}, ["b2", "b3"], ())
    for nterms in (3, 6):
        out[f"noise{nterms}"] = (
            "gauss_noise_std, image, PATCH = 3, POINT_FRAC = 1., N_STD = 3, "
            f"HIST_MINSIZE = 5, HIST_MAXSIZE = 5, NTERMS = {nterms}, mode, std, h, v, vm, "
            "hfit, COEFF = coeff",
            {"image": img}, ["mode", "std", "h", "v", "vm", "coeff"], ())
    xs = np.rint(d["x_true"][:4]).astype(np.int32)
    ys = np.rint(d["y_true"][:4]).astype(np.int32)
    for avg in (0, 2):
        out[f"psf_extract{avg}"] = (
            "psf_extract, xs, ys, x2, y2, image, 64, psf_e, psf_fwhm, background, "
            "N_FWHM_BACK = 9, N_FWHM_FIT = 2, INTERP_TYPE = 'I', UPPER_LEVEL = up, "
            f"N_FWHM_MATCH = 1, N_WIDTH = 3, MAG_FAC = 2, AVGTYPE = {avg}, RAD_NORM = 1.0",
            {"image": img, "xs": xs, "ys": ys, "up": np.float32(field.UPPER - 1)},
            ["psf_e", "psf_fwhm"] + (["background"] if avg == 2 else []), ())
    out["halo_smooth"] = (
        "h = halo_smooth(psf, 16, R_WIDTH = 8, A_WIDTH = 22.5 * !pi / 180., R_EXP = 2, "
        "A_EXP = 3)", {"psf": psf}, ["h"], ())
    bb = np.int32(np.round(9 * 3.5))
    common = {"image": img, "psf": psf, "noise": noise, "bb": bb,
              "thr": np.array([3.0], np.float32)}
    out["starfinder1"] = (SF_CALL.format(extra=""), common, SF_OUT, ())
    out["starfinder2"] = (SF_CALL.format(extra=", N_ITER = 2, /DEBLEND, /DEBLOST"),
                          common, SF_OUT, ("deblend",))
    yb, xb = np.nonzero(img >= field.UPPER)
    out["starfinder_bad"] = (SF_CALL.format(extra=", X_BAD = xb, Y_BAD = yb, N_ITER = 2"),
                             {**common, "xb": xb.astype(np.int32), "yb": yb.astype(np.int32)},
                             SF_OUT, ())
    rng = np.random.RandomState(7)
    x1, y1 = d["x_true"][4:80], d["y_true"][4:80]
    ang, org = np.float32(0.03), np.array([2.4, -3.1], np.float32)
    c, s = np.cos(ang), np.sin(ang)
    x2 = (-org[0] + x1 * c + y1 * s + rng.normal(0, 0.03, x1.size)).astype(np.float32)[::-1]
    y2 = (-org[1] - x1 * s + y1 * c + rng.normal(0, 0.03, x1.size)).astype(np.float32)[::-1]
    ref = [0, 11, 33, 50]
    out["lists"] = (
        "compare_lists, x1, y1, x2, y2, a, b, cc, dd, MAX_DISTANCE = 2., SUBSCRIPTS_1 = s1, "
        "SUBSCRIPTS_2 = s2 & match_coord, x1, y1, x2, y2, xr, yr, x2rt, y2rt, origin, angle",
        {"x1": x1, "y1": y1, "x2": np.ascontiguousarray(x2), "y2": np.ascontiguousarray(y2),
         "xr": x1[ref], "yr": y1[ref]}, ["s1", "s2", "x2rt", "y2rt", "origin", "angle"], ())
    bx = np.array([10, 11, 11, 128, 191, 0], np.int32)
    by = np.array([10, 10, 11, 40, 191, 5], np.int32)
    out["replace_pix"] = ("r = replace_pix(image, bx, by)", {"image": img, "bx": bx, "by": by},
                          ["r"], ())
    return out


def main():
    if not gdl.available():
        sys.exit(f"no GDL at {gdl.GDL} or no StarFinder at {gdl.SOURCES}")
    d = field.make()
    saved = {f"input.{k}": v for k, v in d.items() if k != "noise"}
    for name, (script, inputs, outputs, fixes) in cases(d).items():
        t = time.time()
        r = gdl.run(script, inputs, outputs, fixes=fixes)
        for k, v in inputs.items():
            if not k.startswith(("image", "psf", "noise")):
                saved[f"{name}.in.{k}"] = np.asarray(v)
        for k in outputs:
            saved[f"{name}.{k}"] = r[k]
        print(f"{name}: {time.time() - t:.1f} s", flush=True)
    np.savez_compressed(HERE / "starfinder.npz", **saved)


if __name__ == "__main__":
    main()
