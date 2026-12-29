"""What the echelle reductions' gold holds, in harwood's parameters."""

import json
from pathlib import Path

LINES = json.loads((Path(__file__).resolve().parent / "lines.json").read_text(
    encoding="utf-8"))

SLIT = dict(objects="obj1,obj2", apref="obj1", arcs="arc1,arc2", readnoise="rdnoise",
            gain="gain", norders=3, width=5.0)
FOE = dict(objects="fobj1,fobj2", apref="flat", flat="flat", arcs="farc1,farc2",
           readnoise="rdnoise", gain="gain", norders=4, width=4.0, arcaps="2x2")
FLUX = dict(standards="std", fluxcal=True, extcor=True, star_name="hz14",
            caldir="onedstds$spechayescal/", bandwidth=3.0, bandsep=3.0)

DOECSLIT = {
    "plain": SLIT,
    "flux": SLIT | FLUX,
    "sky": SLIT | dict(background="median", clean=True, resize=True, datamax=5000.0),
    "scat": SLIT | FLUX | dict(background="scattered", linearize=False, s_order=2),
    "log": SLIT | dict(trace=False, log=True, flux=False, i_xorder=2, i_yorder=2,
                       refit=False, weights="variance", select="nearest"),
    "pixels": SLIT | dict(dispcor=False, background="fit", b_order=2),
}
DOFOE = {
    "plain": FOE,
    "unfitted": FOE | dict(fitflat=False, clean=True, weights="variance"),
    "alone": SLIT | dict(arcaps="", select="nearest"),          # one fibre, no flat
    # the limits low on the profiles leave no pixel between the fibres
    "scat": FOE | dict(background="scattered", f_order=5, linearize=False, ylevel=0.3,
                       buffer=0.0),
    "log": FOE | dict(log=True, i_function="legendre", i_xorder=2, i_yorder=2),
    "pixels": FOE | dict(dispcor=False),
}
#: apscatter: (frame, parameters)
SCATTER = {
    "default": ("obj1", {}),
    "rough": ("obj1", dict(smooth=False, buffer=0.0)),
    "shaped": ("obj2", dict(function1="legendre", order1=4, naverage1=-3, niterate1=2,
                            high_reject1=1.5, grow1=1.0, function2="chebyshev", order2=5,
                            niterate2=2, low_reject2=2.0, high_reject2=2.0, buffer=2.0)),
    "shapes": ("obj2", dict(smooth=False, function1="legendre", order1=4, naverage1=-3,
                            niterate1=2, high_reject1=1.5, grow1=1.0, buffer=2.0)),
    "along": ("obj2", dict(function1="legendre", order1=4, naverage1=-3, function2="chebyshev",
                           order2=5, buffer=2.0)),
    "turned": ("turned", dict(sample1="10:90", order1=2)),
}
#: Parameters of the tasks themselves; the others are in sparams and params.
OWN = {"objects", "apref", "flat", "arcs", "standards", "readnoise", "gain", "datamax",
       "norders", "width", "arcaps", "fitflat", "background", "clean", "dispcor", "extcor",
       "fluxcal", "resize", "trace"}


def kind(case: dict) -> str:
    return "slit" if case["arcs"].startswith("arc") else "foe"


def keys(case: dict) -> tuple[str, str]:
    """ecidentify's cursor and answers: two lines marked in each of three orders, the fit, the
    list's other lines, and the fit again, by a surface curved along the pixels. The fibres'
    frames have an order more, the first, left for the surface to find."""
    cursor, answers = [], []

    for ap in (1, 2, 3):
        cursor.append("0 0 1 o")
        answers.append(str(ap + (kind(case) == "foe")))
        for pixel, wave in LINES[f"{kind(case)}{ap}"][:2]:
            cursor.append(f"{pixel} 0 1 m")
            answers.append(str(wave))
    cursor += [f"0 0 1 {key}" for key in
               ("f", "q", "l", "f", f":xorder {case.get('i_xorder', 3)}", "f", "q", "q")]
    return "\n".join(cursor) + "\n", "\n".join(answers) + "\n"
