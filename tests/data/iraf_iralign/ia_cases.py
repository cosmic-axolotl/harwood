"""The sessions of the iralign gabarito: name: (task, grid, its parameters by IRAF's names).
Every one starts with irmosaic, which makes mo.fits and mo.db from the grid's frames."""


def _g(nx, ny, frames="f", **more):
    return dict(nxsub=nx, nysub=ny, frames=frames, **more)


GRIDS = {
    "g32": _g(3, 2), "g33": _g(3, 3), "short": _g(3, 2, "s"), "twenty": _g(2, 2, "b"),
    "over": _g(3, 2, nxoverlap=3, nyoverlap=2), "wide": _g(2, 2, nxoverlap=-4, nyoverlap=-3),
    "line": _g(4, 1), "pile": _g(1, 4), "pilecol": _g(1, 4, direction="column"),
    "ras23": _g(2, 3, raster=True), "ras24": _g(2, 4, raster=True),
    "ras34": _g(3, 4, raster=True), "col42": _g(4, 2, direction="column"),
}
for _c in ("ll", "lr", "ul", "ur"):
    for _d in ("row", "column"):
        for _r in (False, True):
            GRIDS[f"{_c}{_d[0]}{'r' if _r else ''}"] = _g(3, 2, corner=_c, direction=_d,
                                                         raster=_r)

FILES = {
    # Shifts, one line for each frame of g32: x, y and what is added.
    "all.shf": "9.3 7.2 0\n0.4 7.7 -12.5\n-8.6 7.1 INDEF\n# a remark\n9.1 -0.3\n\n"
               "0 0 4\n-9.45 0.5 100.25\n1 1 1\n",
    "few.shf": "9.3 7.2 0\n0.4 7.7 -12.5\n",
    # The links of g32 along the rows only, and with holes.
    "rows.crd": "20.1 10.2\n30.4 11.1\n45.2 12.3\n55.5 12.0\n20.1 33.2\n30.6 34.0\n"
                "45 34\n55 34.5\n",
    "holes.crd": "20.1 10.2\n30.4 11.1\n45.2 12.3\n55.5 12.0\n36.5 18.2\n36.1 27.0\n",
    "noise.crd": "# neighbours\nx y\n20.1 10.2\nwhat\n30.4 11.1\n45.2 12.3 star\n\n"
                 "55.5 12.0 star\n10 10\n60 40\n20.1 33.2\n30.6 34.0\n45 34\n55 34.5\n"
                 "10 18.2\n10.7 27.0\n36.5 18.2\n36.1 27.0\n61 18\n60.6 26.8\n12 12\n",
    "none.crd": "# nothing\n10 10\n12 12\n",
}

CASES = {}


def _add(name, task, grid, **more):
    CASES[name] = (task, grid, dict(coords=f"{grid}.crd") | more)


for _k in ("nearest", "linear", "poly3", "poly5", "spline3"):
    _add(f"al_{_k}", "iralign", "g32", interpolant=_k)
_add("al_33", "iralign", "g33")
_add("al_ref", "iralign", "g33", nxrsub=1, nyrsub=3)
_add("al_refout", "iralign", "g33", nxrsub=7, nyrsub=0)
_add("al_xref", "iralign", "g33", xref=5, yref=-4)
_add("al_far", "iralign", "g32", xref=60, yref=30)
_add("al_big", "iralign", "g32", nimcols=90, nimlines=60, oval=-7.5)
_add("al_small", "iralign", "g32", nimcols=30, nimlines=20)
_add("al_trim", "iralign", "g32", trimlimits="[3:2,4:1]")
_add("al_trim0", "iralign", "g32", trimlimits="[0:0,0:0]", interpolant="spline3")
_add("al_trim1", "iralign", "g32", trimlimits="[6,2]")
_add("al_trimnone", "iralign", "g32", trimlimits="")
_add("al_trimbad", "iralign", "g32", trimlimits="[2:x,1:1]")
_add("al_twenty", "iralign", "twenty")
_add("al_twentysp", "iralign", "twenty", interpolant="spline3")
_add("al_twenty0", "iralign", "twenty", trimlimits="[1:1,2:2]")
_add("al_over", "iralign", "over")
_add("al_wide", "iralign", "wide")
_add("al_short", "iralign", "short")
_add("al_line", "iralign", "line")
_add("al_pile", "iralign", "pile")
_add("al_col42", "iralign", "col42")
_add("al_shifts", "iralign", "g32", alignment="shifts", xshift=9.3, yshift=-8.25)
_add("al_shiftsref", "iralign", "g33", alignment="shifts", xshift=9.3, yshift=8.25, nxrsub=1)
_add("al_file", "iralign", "g32", alignment="file", coords="all.shf")
_add("al_few", "iralign", "g32", alignment="file", coords="few.shf")
_add("al_noise", "iralign", "g32", coords="noise.crd")
_add("al_rows", "iralign", "g32", coords="rows.crd")
_add("al_holes", "iralign", "g32", coords="holes.crd")
_add("al_none", "iralign", "g32", coords="none.crd")
_add("al_quiet", "iralign", "g32", verbose=False)

for _n in ("1", "2"):
    _t = f"irmatch{_n}d"
    for _c in ("ll", "lr", "ul", "ur"):
        for _d in ("r", "c"):
            for _r in ("", "r"):
                _add(f"m{_n}_{_c}{_d}{_r}", _t, f"{_c}{_d}{_r}")
    for _g2 in ("g33", "short", "over", "wide", "line", "pile", "pilecol", "ras23", "ras24",
                "ras34", "col42", "twenty"):
        _add(f"m{_n}_{_g2}", _t, _g2)
    _add(f"m{_n}_shifts", _t, "g32", alignment="shifts", xshift=9.3, yshift=8.25)
    _add(f"m{_n}_file", _t, "g32", alignment="file", coords="all.shf")
    _add(f"m{_n}_none", _t, "g32", match="")
    _add(f"m{_n}_some", _t, "g33", match="1-3,5-9")
    _add(f"m{_n}_step", _t, "g33", match="1-9x2")
    _add(f"m{_n}_first", _t, "g33", match="2-9")
    _add(f"m{_n}_bad", _t, "g33", match="two")
    _add(f"m{_n}_apart", _t, "g32", alignment="shifts", xshift=0, yshift=0)
    _add(f"m{_n}_sp", _t, "g33", interpolant="spline3", trimlimits="[2:2,2:2]")

#: The cases whose pixels are kept: the others only turn the same frames about, and the
#: printed lines say it all.
PIXELS = {c for c in CASES if c.startswith("al_")} | {
    f"m{n}_{c}" for n in "12" for c in ("llr", "urcr", "g33", "short", "file", "some", "sp",
                                        "ras24")}
