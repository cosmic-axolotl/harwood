"""Freeze StarFinder's answers with a PSF that varies over the field -> svpsf.npz: IDL's
SVPSF_EXTRACT and STARFINDER with SV_PAR, run in GDL as build.py does, on svfield.py's field.

    .venv/bin/python tests/data/gdl_starfinder/build_sv.py

The chain is IDL's own: the stack found (sv1), the stars fitted with it (sf_idl, with the
bounds SVPSF_EXTRACT returns; sf_overlap, with ARRAY_PARTITION's /OVERLAP bounds, which
PICK_REGION needs), the stack made again with the stars' neighbours taken out (sv_again, and
sv_from2d from a run with one PSF)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import gdl_runner as gdl  # noqa: E402
import svfield  # noqa: E402

BOUNDS = ["lx", "ux", "ly", "uy"]
UNPACK = " & lx = sv.lx & ux = sv.ux & ly = sv.ly & uy = sv.uy"
PACK = "sv = {lx: lx, ux: ux, ly: ly, uy: uy} & "
SF_OUT = ["x", "y", "f", "sx", "sy", "sf", "c", "stars"]
SF = ("starfinder, image, psf, SV_PAR = sv, BACKGROUND = background, thr, /REL_THRESHOLD, "
      "/PRE_SMOOTH, NOISE_STD = noise, 0.7, CORREL_MAG = 2, INTERP_TYPE = 'I', "
      "MIN_DISTANCE = 1.0, /SILENT{extra}, x, y, f, sx, sy, sf, c, STARS = stars")
SV = ("svpsf_extract, image, background, 1000., 3, 2, 33, stack, sv, NSTAR = 5, "
      "INTERP_TYPE = 'I', /SILENT")
KNOWN = ", X_STARS = x, Y_STARS = y, FLUXES = f, STARS = stars, PSF = psf"


def main():
    if not gdl.available():
        sys.exit(f"no GDL at {gdl.GDL} or no StarFinder at {gdl.SOURCES}")
    d = svfield.make()
    img = d["image"]
    base = {"image": img, "background": np.full(img.shape, svfield.SKY, np.float32)}
    saved = {f"input.{k}": v for k, v in d.items()}

    def case(name, script, inputs, outputs, fixes=()):
        t = time.time()
        r = gdl.run(script, {**base, **inputs}, outputs, fixes=fixes)
        # The image of the stars is large and follows from the list: only its samples kept.
        for k in outputs:
            saved[f"{name}.{k}"] = r[k][::4, ::4] if k == "stars" else r[k]
        print(f"{name}: {time.time() - t:.1f} s", {k: np.shape(r[k]) for k in outputs},
              flush=True)
        return r

    one = case("sv1", SV + ", SEARCHBOX = 9, SMOOTHBOX = 1" + UNPACK, {}, ["stack", *BOUNDS])
    case("sv_options", SV + ", SATUR_LEV = 15000., NORMRAD = 2, NOISE_LEVEL = 25., "
         "CCTHRESHOLD = 1e-4, SMOOTHBOX = 1" + UNPACK, {}, ["stack", *BOUNDS])
    # The defaults: the median of 3 x 3 pixels first, whose equal neighbours hide most peaks
    # (ALL_MAX wants the maximum strictly above them): one region only, or IDL stops.
    case("sv_defaults", SV.replace("3, 2, 33", "1, 1, 33") + UNPACK, {}, ["stack", *BOUNDS])
    fit = {"psf": one["stack"], "noise": svfield.noise_map(img),
           "thr": np.array([5.0, 5.0], np.float32), **{k: one[k] for k in BOUNDS}}
    case("sf_idl", PACK + SF.format(extra=""), fit, SF_OUT)
    over = {**fit, "ux": np.array([66, 132, 200], np.int32),
            "uy": np.array([85, 171], np.int32)}
    r = case("sf_overlap", PACK + SF.format(extra=""), over, SF_OUT)
    case("sf_deblend", PACK + SF.format(extra=", N_ITER = 2, /DEBLEND, /DEBLOST"), over,
         SF_OUT, fixes=("deblend",))
    known = {k: r[k] for k in ("x", "y", "f", "stars")}
    case("sv_again", PACK.replace("sv =", "sv0 =") + SV + KNOWN + ", SV_PAR = sv0" + UNPACK,
         {**known, "psf": one["stack"], **{k: over[k] for k in BOUNDS}}, ["stack"])
    flat = SF.replace("SV_PAR = sv, ", "").format(extra="")
    psf = one["stack"][1]
    r = case("sf_2d", flat, {**fit, "psf": psf}, SF_OUT)
    case("sv_from2d", SV + KNOWN, {**{k: r[k] for k in known}, "psf": psf}, ["stack"])
    np.savez_compressed(HERE / "svpsf.npz", **saved)


if __name__ == "__main__":
    main()
