"""pexamine against IRAF 2.18's: what it prints, the stars it keeps and deletes, and what it
draws -- each plot's window, scales, place on the page and texts, and every mark, curve and
contour of the metacode.

tests/data/iraf_ptools holds the sessions (pex_cases.py), their inputs (inputs.py and
pex_inputs.py) and what IRAF did (pex_run.py -> pexamine.json).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from harwood.core import images, pexamine, ptables, ptools, surface

HERE = Path(__file__).parent / "data" / "iraf_ptools"
GOLD = json.loads((HERE / "pexamine.json").read_text(encoding="utf-8"))
KINDS = {"linear": 0, "log": 1, "elog": 2}


def _load(name, where=HERE):
    spec = importlib.util.spec_from_file_location(name, where / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cases = _load("pex_cases")
inputs = _load("inputs")
pex_inputs = _load("pex_inputs")
gki = _load("gr_gki", HERE.parent / "iraf_graph")

#: What harwood does another way, each with a test of its own.
DIFFERENT = {"table", "two", "als", "image"}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    where = tmp_path_factory.mktemp("pexamine")
    inputs.write(where)
    pex_inputs.write(where)
    ptables.write(where / "mag.fits", ptables.convert(ptools.read_lines(where / "mag")))
    return where


def _session(tag, folder, cls=pexamine.Session):
    name, image, params, graphics, icursor = cases.CASES[tag]
    own = {k: v for k, v in params.items() if "." not in k and k not in cases.OUT}
    plots = pexamine.settings({k: v for k, v in params.items() if "." in k})
    session = cls(folder / name, images.read(folder / image)[0] if image else None, image,
                  plots=plots, **own)
    lines = []
    for text in (graphics, pex_inputs.cursor(folder, icursor)):
        where = folder / f"{tag}.cur"
        where.write_text("".join(f"{line}\n" for line in text), encoding="utf-8")
        lines.append(pexamine.read_cursor(where))
    pexamine.drive(session, *lines)
    return session


def _printed(tag):
    return GOLD[tag]["stdout"].replace("\f", "")


def _tidy(text):
    return [line.rstrip() for line in text.splitlines()]


@pytest.mark.parametrize("tag", [t for t in cases.CASES if t not in DIFFERENT])
def test_says_what_iraf_says(tag, folder):
    ours, iraf = _tidy(_session(tag, folder).out), _tidy(_printed(tag))
    assert ours == [line.replace("  is undefined", " is undefined") for line in iraf]


@pytest.mark.parametrize("tag", [t for t in cases.CASES if GOLD[t]["files"]
                                 and t not in ("first", "table")])
def test_keeps_and_deletes_the_same_stars(tag, folder):
    session = _session(tag, folder)
    kept, gone = (GOLD[tag]["files"][k] for k in ("kept", "gone"))
    if kept is None:
        assert session.ended == "quit"
        return
    assert session.ended == "exit"
    for deleted, iraf in ((False, kept), (True, gone)):
        target = folder / "out"
        session.catalogue.write(target, session.flags, session.first, deleted)
        if tag == "few" and not deleted:                      # and those never read stay
            assert target.read_text(encoding="utf-8").startswith(iraf)
        else:
            assert target.read_text(encoding="utf-8") == iraf


@pytest.mark.parametrize("tag", [t for t in cases.CASES if t not in ("table",)])
def test_draws_what_iraf_draws(tag, folder):
    ours, iraf = _session(tag, folder).frames, GOLD[tag]["frames"]
    if tag == "columns":                           # :unlearn nothing draws again in IRAF
        iraf = iraf[:-1]
    if tag == "rounded":                           # xyplot's round, not the histogram's
        ours, iraf = [ours[0], ours[2]], [iraf[0], iraf[2]]
    assert len(ours) == len(iraf)
    for frame, gold in zip(ours, iraf, strict=True):
        _same_frame(frame, gold, tag)


def _same_frame(frame, gold, tag):
    texts = [t for t in gold["texts"] if t]
    if frame.box or frame.kind == "surfplot":
        for line in [*frame.title, frame.xlabel, frame.ylabel]:
            assert not line or line in texts
    wcs = gold["wcs"][0]
    if frame.kind == "surfplot":
        s, axes = frame.drawing
        lines = (surface.draw(s, True) if axes else s.bare).lines
        assert [[list(p) for p in line] for line in lines] == \
            [_pairs(line[3]) for line in gold["lines"]]
        return
    assert frame.window == pytest.approx(wcs[:4], rel=3e-7, abs=1e-6)
    if frame.kind == "cntrplot":
        _same_contours(frame, gold)
        return
    assert [KINDS[frame.xtran], KINDS[frame.ytran]] == wcs[8:]
    if frame.box:
        assert frame.viewport == pytest.approx(wcs[4:8], abs=2e-6)
    drawn = [_pairs(line[3]) for line in gold["lines"]
             if line[0] >= len(gold["texts"])]
    ours = _strokes(frame, wcs)
    # IRAF's crosses that were taken away again, and the axes' last line, are there too
    missing = [m for m in ours if m not in drawn]
    assert not missing, (tag, frame.kind, len(ours), len(drawn), missing[:2], drawn[1:4])
    erased = [_pairs(line[3]) for line in gold["lines"] if line[2] == 0]
    extra = [d for d in drawn if d not in ours and d not in erased]
    assert len(extra) <= 1 + (frame.marker == "point"), (len(extra), extra[:3])


def _strokes(frame, wcs):
    """The plot's marks and curves as GIO writes them."""
    from harwood.core.plotgraph import Stroke

    if frame.kind == "histplot":
        strokes = [Stroke("line", frame.x, frame.y)]
    else:
        pairs = [(k, frame.marker, frame.szmarker) for k in range(len(frame.x))]
        at = {int(s): k for k, s in enumerate(frame.stars)}
        pairs += [(at[s], "cross", pexamine.CROSS) for s in frame.crosses if s in at]
        strokes = [Stroke(kind, frame.x[k:k + 1], frame.y[k:k + 1], 1, 1, size, size)
                   for k, kind, size in pairs]
    gio = gki.Gio({"window": wcs[:8], "transforms": wcs[8:]},
                  np.float32(0.0294) / np.float32(4), np.float32(0.77))
    return [[list(p) for p in stroke[3]] for stroke in gio.strokes(strokes)]


def _pairs(flat):
    return [list(p) for p in zip(flat[::2], flat[1::2], strict=True)]


def _same_contours(frame, gold):
    m = frame.drawing
    if frame.box:
        assert frame.title[-1] in gold["texts"]
    # the same map, on the place of the page glabax left IRAF
    again = frame.again(gold["wcs"][0][4:8])
    assert (again.interval, len(again.levels)) == (m.interval, len(m.levels))
    title = max(k for k, text in enumerate(gold["texts"]) if text.startswith("Contour plot"))
    drawn = [_pairs(line[3]) for line in gold["lines"] if line[0] > title]
    assert [[list(p) for p in line] for line in again.drawing.lines] == drawn


# ------------------------------------------------------------ what differs on purpose

def test_with_first_star_the_marked_ones_are_deleted(folder):
    session = _session("first", folder)
    marked = session.first - 1 + int(np.flatnonzero(session.flags == pexamine.DELETE)[0])
    session.catalogue.write(folder / "out", session.flags, session.first, True)
    ours = [r.split() for r in ptools.dump(ptools.read_lines(folder / "out"), "id,mag")]
    assert ours == [["33", "17.316"]] and marked == 32
    (folder / "iraf").write_text(GOLD["first"]["files"]["gone"], encoding="utf-8")
    iraf = list(ptools.dump(ptools.read_lines(folder / "iraf"), "id"))
    assert [r.strip() for r in iraf] == ["13"]                        # 33 less first_star


def test_a_table_s_indef_is_no_position(folder):
    session = _session("table", folder)
    assert "Star found" in session.out
    assert list(np.flatnonzero(session.flags)) == [33]
    assert GOLD["table"]["files"]["gone"].split() == ["40"]           # its last INDEF
    session.catalogue.write(folder / "out.fits", session.flags, 1, False)
    assert len(ptables.read(folder / "out.fits")) == 39
    assert session.frames[0].xlabel == "MAG in mag"


def test_an_array_is_listed_one_by_one(folder):
    ours, iraf = _tidy(_session("two", folder).out), _tidy(_printed("two"))
    assert len(ours) == len(iraf)
    for a, b in zip(ours, iraf, strict=True):
        assert a.replace("[1]", "[3]").replace("[2]", "[3]") == b


def test_the_plot_does_not_find_a_deleted_star(folder):
    ours, iraf = _session("als", folder), _printed("als")
    gone = int(np.flatnonzero(ours.flags == pexamine.DELETE)[0])
    wanted = f"ID                   {ours.columns['ID'][gone]:.0f}."
    assert wanted in iraf and wanted not in ours.out


def test_o_on_the_image_says_what_it_found(folder):
    ours, iraf = _tidy(_session("image", folder).out), _tidy(_printed("image"))
    at = iraf.index("Star not found")
    assert ours[at] == "Star found"
    assert ours[:at] + ours[at + 1:] == iraf[:at] + iraf[at + 1:]


def test_blank_and_undefined_things_are_said(folder):
    session = pexamine.Session(folder / "mag", np.full((75, 330), np.nan), "nan.fits")
    for key in "sc":
        session.feed(key, 17, 0.02)
        session.feed("x")
    assert session.out.count("blank (NaN) pixels") == 2
    for text, said in ((":nbins 0", "nbins = 10"), (":grid", "grid = no"),
                       (":yposcolumn nothing", "Column NOTHING not found"),
                       (":eparam histplot", "histplot.nbins = 10")):
        session.feed(":", text=text[1:])
        assert said in session.out
