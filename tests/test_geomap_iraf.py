"""geomap against IRAF's own output.

tests/data/iraf_geomap holds what IRAF 2.18's immatch.geomap printed and wrote --
the messages, the database record and the results file -- for the matched M92 list
xyxymatch makes (iraf_xyxymatch_m92.out) and for synthetic lists: a rotated, scaled
and distorted field with outliers, a flipped one, two points, and points on a line.
Every geometry, the three functions, cross terms, higher orders, rejection, limits
and both precisions; runiraf.py there is the PyRAF script that made them. Each line
must be IRAF's, but the database's date.

One exception: for xyscale with chebyshev or legendre, IRAF's shift reads past the
surface's coefficients (its listing and its database disagree with each other);
those lines are left out.
"""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

_near = importlib.util.spec_from_file_location("near", Path(__file__).parent / "near.py")
near = importlib.util.module_from_spec(_near)
_near.loader.exec_module(near)
DATA = Path(__file__).parent / "data"
REF = DATA / "iraf_geomap"
CASES = {
    "g_def": ("m92.xy", {}),
    "g_dbl": ("m92.xy", dict(calctype="double")),
    "g_sh": ("m92.xy", dict(fitgeometry="shift")),
    "g_xys": ("m92.xy", dict(fitgeometry="xyscale")),
    "g_rot": ("m92.xy", dict(fitgeometry="rotate")),
    "g_rsc": ("m92.xy", dict(fitgeometry="rscale")),
    "g_rxy": ("m92.xy", dict(fitgeometry="rxyscale")),
    "g_cheb": ("m92.xy", dict(function="chebyshev", xxorder=3, xyorder=3, yxorder=3,
                              yyorder=3)),
    "d_leg": ("dist.xy", dict(function="legendre", xxorder=3, xyorder=3, xxterms="full",
                              yxorder=3, yyorder=3, maxiter=3, reject=2.5)),
    "d_pol4": ("dist.xy", dict(xxorder=4, xyorder=4, yxorder=4, yyorder=4, maxiter=2,
                               reject=3.0)),
    "d_rng": ("dist.xy", dict(xmin=50, xmax=400, ymin=100, ymax=700, maxiter=1)),
    "d_dbl": ("dist.xy", dict(calctype="double", function="chebyshev", xxorder=3,
                              xyorder=3, yxorder=3, yyorder=3, xxterms="none", maxiter=3,
                              reject=2.5)),
    "d_rotr": ("dist.xy", dict(fitgeometry="rotate", maxiter=2, reject=2.0)),
    "d_rscc": ("dist.xy", dict(fitgeometry="rscale", function="chebyshev", maxiter=2,
                               reject=2.0)),
    "d_rxyl": ("dist.xy", dict(fitgeometry="rxyscale", function="legendre")),
    "d_shc": ("dist.xy", dict(fitgeometry="shift", function="chebyshev")),
    "d_xysl": ("dist.xy", dict(fitgeometry="xyscale", function="legendre",
                               calctype="double")),
    "f_rot": ("flip.xy", dict(fitgeometry="rotate")),
    "f_rsc": ("flip.xy", dict(fitgeometry="rscale")),
    "f_gen": ("flip.xy", {}),
    "t_tiny": ("tiny.xy", {}),
    "t_tinyr": ("tiny.xy", dict(fitgeometry="rotate")),
    "t_line": ("line.xy", {}),
    "t_empty": ("dist.xy", dict(xmin=900, xmax=1000)),
}


def kept(text, tag, kind):
    out = []
    for line in text.splitlines():
        if kind == "db" and line.startswith("# "):
            continue                    # the date
        if tag == "d_xysl" and ("shift" in line):
            continue
        out.append(line)
    return out


@pytest.mark.parametrize("tag", list(CASES))
def test_geomap_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATA / "iraf_xyxymatch_m92.out", "m92.xy")
    for name in ("dist.xy", "flip.xy", "tiny.xy", "line.xy"):
        shutil.copy(REF / name, name)
    Path("iraf").mkdir()
    source, kw = CASES[tag]
    r = get_task("geomap").run(dict(input=[source], database=f"iraf/{tag}.db",
                                    results=[f"iraf/{tag}.res"], **kw))
    ours = {"out": "\n".join(r.stdout).replace("\\", "/") + "\n"}
    for kind in ("db", "res"):
        p = Path(f"iraf/{tag}.{kind}")
        ours[kind] = p.read_text().replace("\\", "/") if p.exists() else ""
    for kind in ("out", "db", "res"):
        p = REF / f"{tag}.{kind}"
        ref = p.read_text() if p.exists() else ""
        near.same(kept(ours[kind], tag, kind), kept(ref, tag, kind), f"{tag}.{kind}")


def test_records_are_appended_and_named(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(REF / "dist.xy", "a.xy")
    shutil.copy(REF / "flip.xy", "b.xy")
    get_task("geomap").run(dict(input=["a.xy", "b.xy"], database="t.db",
                                transforms=["first", "second"], verbose=False))
    get_task("geomap").run(dict(input=["a.xy"], database="t.db", verbose=False))
    begins = [line for line in Path("t.db").read_text().splitlines()
              if line.startswith("begin")]
    assert begins == ["begin\tfirst", "begin\tsecond", "begin\ta.xy"]
