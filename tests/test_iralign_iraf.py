"""iralign, irmatch1d and irmatch2d against IRAF 2.18's: the pixels, the type and the size of
what they write, and every line they print.

tests/data/iraf_iralign holds the frames (ia_inputs.py), the cases (ia_cases.py) and IRAF's
answers (run.py -> iralign.json). Where IRAF is wrong, the tests put its mistake back and ask
for its result. Two of its mistakes are in nearly every case, and the fixture `iraf_s_gap`
puts them back: the gap between the frames forgotten when their levels are compared, and the
overlap forgotten when they are moved."""

from __future__ import annotations

import base64
import importlib.util
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import dq, images, iralign, mef, msi
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_iralign"
GOLD = json.loads((HERE / "iralign.json").read_text(encoding="utf-8"))
f32 = np.float32


def _load(name: str, where: Path = HERE):
    spec = importlib.util.spec_from_file_location(f"iralign_{name}", where / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases, inputs = _load("ia_cases"), _load("ia_inputs")
near = _load("near", Path(__file__).parent)

#: What IRAF refuses too, and (al_trimbad, al_rows) what it does wrong without a word.
REFUSED = {"al_none": "no legal shifts", "al_few": "fewer shifts than subrasters",
           "m1_bad": "Cannot decode list", "m2_bad": "Cannot decode list",
           "al_trimbad": "not \\[left:right,below:above\\]",
           "al_rows": "ties two frames along y"}
#: A few lines are left at the end of each frame, and IRAF writes others there.
LEFTOVER = {"al_trim", "al_trim1", "al_twenty", "al_twentysp", "m1_sp", "m2_sp"}
#: The first frame of a row is not matched, and IRAF leaves out all of the row.
FIRST_OUT = {"m1_some", "m1_step", "m1_first"}
#: A raster of four rows.
RASTER = {"m2_ras24", "m2_ras34"}
DIFFERENT = LEFTOVER | FIRST_OUT | RASTER | {"al_holes"}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    where = tmp_path_factory.mktemp("iralign")
    inputs.write(where)
    return where


@pytest.fixture
def folder(made, tmp_path, monkeypatch):
    for path in made.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def iraf_s_gap(monkeypatch):
    """irmatch1d.x:92 (input limits plus shifts, the gaps still in them) and
    irlinks.x:268 (only a negative overlap is taken off)."""
    right = iralign._side_by_side
    monkeypatch.setattr(iralign, "_landing", lambda f, grid: (
        f.c1 + iralign.nint(f.dx), f.l1 + iralign.nint(f.dy)))
    monkeypatch.setattr(iralign, "_side_by_side",
                        lambda d, overlap: right(d, overlap) if overlap < 0 else d)


def _mosaic(grid: str):
    layout = {k: v for k, v in cases.GRIDS[grid].items() if k != "frames"}
    get_task("irmosaic").run(input=inputs.frames(cases.GRIDS[grid]), output="mo",
                             database="mo.db", **layout)


def _run(case: str, **more):
    task, grid, params = cases.CASES[case]
    _mosaic(grid)
    return get_task(task).run(input="mo", output="o", database="mo.db", **(params | more))


def _written():
    with fits.open("o.fits", memmap=False) as hdul:
        hdu = next(h for h in hdul if h.data is not None)
        return hdu.data, hdu.header["BITPIX"]


def _is_iraf_s(case: str, result) -> None:
    gold = GOLD[case]
    near.same(result.data.get("text", []), gold["out"], case)
    ours, bitpix = _written()
    assert (bitpix, list(ours.shape)) == (gold["bitpix"], gold["shape"])
    if "data" in gold:
        theirs = np.frombuffer(zlib.decompress(base64.b64decode(gold["data"])),
                               {16: ">i2", -32: ">f4"}[bitpix]).reshape(gold["shape"])
        if sys.platform == "win32":
            np.testing.assert_allclose(ours, theirs, rtol=1e-6, err_msg=case)
        else:
            np.testing.assert_array_equal(ours, theirs, err_msg=case)


@pytest.mark.parametrize("case", [c for c in cases.CASES
                                  if c not in REFUSED and c not in DIFFERENT])
def test_the_same_as_iraf(folder, iraf_s_gap, case):
    _is_iraf_s(case, _run(case))


@pytest.mark.parametrize("case", list(REFUSED))
def test_refused_with_a_reason(folder, case):
    if case not in ("al_trimbad", "al_rows"):
        assert GOLD[case]["err"]
    with pytest.raises(ValueError, match=REFUSED[case]) as error:
        _run(case)
    assert error.value.fix
    assert not (folder / "o.fits").exists()


# ------------------------------------------------------------- IRAF's mistakes, put back

def _the_wrong_lines(pixels, kind, c1, l1, ncols, nlines, dx, dy):
    """iralign.x:280: the interpolant is made again when the lines wanted are not between
    the first and the last it has; at the end of a frame they are, and then the lines are
    counted from another first one."""
    left = max(0, c1 - 4)
    cut = pixels[:, left:c1 + ncols + 4]
    x = np.clip(np.arange(1, ncols + 1).astype(f32) + f32(c1 - left) - dx, f32(1),
                f32(cut.shape[1]))
    out = np.empty((nlines, ncols), f32)
    first = last = None
    for start in range(0, nlines, 16):
        count = min(16, nlines - start)
        low, high = max(0, l1 + start - 4), min(len(cut), l1 + start + count + 4)
        if first is None or low < first or high > last:
            first, last, fit = low, high, msi.msifit(kind, cut[low:high])
        for k in range(count):
            y = min(max(f32(k + 1 + l1 + start - low) - dy, f32(1)), f32(high - low))
            out[start + k] = msi.msivector(fit, x, np.full(ncols, y, f32))
    return out


@pytest.mark.parametrize("case", sorted(LEFTOVER))
def test_the_last_lines_of_a_frame(folder, iraf_s_gap, monkeypatch, case):
    ours = _run(case)
    text = ours.data["text"]
    right = _written()[0]
    monkeypatch.setattr(iralign, "_resampled", _the_wrong_lines)
    _is_iraf_s(case, _run(case))
    assert ours.data["text"] == text and (_written()[0] != right).any()


def test_the_last_lines_are_the_frame_s_own(folder):
    """A frame that does not move comes out as it went in."""
    _mosaic("twenty")
    get_task("iralign").run(input="mo", output="o", database="mo.db", coords="twenty.crd",
                            trimlimits="[0:0,0:0]")
    alone = fits.getdata("b11.fits")
    np.testing.assert_array_equal(_written()[0][:11, :14], alone[:11, :14])
    get_task("iralign").run(input="mo", output="o", database="mo.db", alignment="shifts",
                            xshift=-1, yshift=-1)
    mosaic = images.read("mo.fits")[0]
    np.testing.assert_array_equal(_written()[0][1:19, 1:23], mosaic[1:19, 1:23])


@pytest.mark.parametrize("case", sorted(FIRST_OUT))
def test_the_first_of_a_row_left_out(folder, iraf_s_gap, case):
    """The rest of its row has the level it has when all are matched."""
    ours = [line.split()[-1] for line in _run(case).data["text"]]
    iraf = [line.split()[-1] for line in GOLD[case]["out"]]
    everyone = [line.split()[-1] for line in GOLD["m1_g33"]["out"]]
    wanted = {"m1_some": {4}, "m1_step": {2, 4, 6, 8}, "m1_first": {1}}[case]
    assert ours == ["INDEF" if n in wanted else v for n, v in enumerate(everyone, start=1)]
    row = {"m1_first": 1}.get(case, 4)
    assert ours[:row - 1] == iraf[:row - 1]
    assert ours != iraf
    assert set(iraf[6:]) == {"INDEF"}               # the last row, which nobody left out


@pytest.mark.parametrize("case", sorted(RASTER))
def test_a_raster_of_four_rows(folder, iraf_s_gap, case):
    """The first three are IRAF's; in the fourth IRAF does not follow the raster."""
    strip = cases.GRIDS[cases.CASES[case][1]]["nxsub"]
    ours, iraf = _run(case).data["text"], GOLD[case]["out"]
    assert ours[:3 * strip] == iraf[:3 * strip]
    assert [a.split()[:-1] for a in ours] == [b.split()[:-1] for b in iraf]
    assert ours[3 * strip:] != iraf[3 * strip:]


# ------------------------------------------------- against what the frames were made with

def _errors(case: str, lines: list[str]) -> tuple[float, float]:
    """The largest error in the frames' places, in pixels, and in their levels, in counts."""
    grid = cases.GRIDS[cases.CASES[case][1]]
    names = [(int(n[1]), int(n[2])) for n in inputs.frames(grid).split(",")]
    origin = inputs._origins(inputs.LINES[grid["frames"]])
    where = re.compile(r"\[(\d+):\d+,(\d+):\d+\]  \S+  \S+  o\.fits\[(\d+):\d+,(\d+):")
    place = [[int(o) - int(i) for i, o in ((m[1], m[3]), (m[2], m[4]))]
             for m in (where.search(line) for line in lines)]
    place = np.subtract(place, place[0]) - np.subtract([origin[n] for n in names],
                                                       origin[names[0]])
    sky = np.array([37 * i - 21 * j + 5 * i * j for i, j in names])
    level = np.array([float(line.split()[-1]) for line in lines])
    return np.abs(place).max(), np.abs(level - (sky[0] - sky)).max()


@pytest.mark.parametrize("task", ["m1", "m2"])
@pytest.mark.parametrize("grid", ["g33", "wide", "line", "pile", "col42", "ras23", "ras34",
                                  "twenty"])
def test_the_places_and_the_levels_are_the_true_ones(folder, task, grid):
    place, level = _errors(f"{task}_{grid}", _run(f"{task}_{grid}").data["text"])
    # Frames land on whole pixels; where two are off by most of one, among stars, the
    # medians feel it (IRAF: 39 in `twenty`).
    assert place < 1 and level < (20 if grid in ("ras34", "twenty") else 6)


def test_frames_that_irmosaic_overlapped(folder):
    """In their places; the levels cannot be right, and that is said."""
    result = _run("m2_over")
    assert _errors("m2_over", result.data["text"])[0] < 1
    assert any("the pixels below are lost" in str(note) for note in result.warnings)


def test_iraf_s_are_not():
    """How far IRAF is, with a gap of one pixel, a gap of four and an overlap of three."""
    assert _errors("m2_g33", GOLD["m2_g33"]["out"])[1] > 25
    assert _errors("m2_wide", GOLD["m2_wide"]["out"])[1] > 100
    assert _errors("m2_over", GOLD["m2_over"]["out"])[0] > 5


def test_a_frame_with_no_link_takes_the_others_shift(folder):
    """holes.crd ties the first row of the grid, and only its middle to the second. IRAF
    asks the wrong row whether it has links, and moves the second row's columns by 0."""
    ours, iraf = _run("al_holes").data["text"], GOLD["al_holes"]["out"]
    assert ours[:3] == iraf[:3]

    def x(lines):
        return [float(line.split()[2]) for line in lines]

    assert np.allclose(np.diff(x(ours[3:])), np.diff(x(ours[:3])))
    assert x(iraf[3:])[0] == pytest.approx(x(iraf[3:])[1])


# ------------------------------------------------------------------- what is not IRAF's

def test_the_last_record_of_a_mosaic_is_the_one(folder, iraf_s_gap):
    """irmosaic adds to the database, and the mosaic there now is the last one's."""
    _mosaic("g32")
    result = _run("m2_urr")
    near.same(result.data["text"], GOLD["m2_urr"]["out"])


def test_the_name_with_or_without_fits(folder):
    _mosaic("g32")
    text = [get_task("iralign").run(input=name, output="o", database="mo.db",
                                    coords="g32.crd").data["text"]
            for name in ("mo", "mo.fits")]
    assert text[0] == text[1]


def test_variance_and_dq_go_with_the_pixels(folder):
    _mosaic("g32")
    data = images.read("mo.fits")[0]
    quality = np.zeros(data.shape, dq.DTYPE)
    quality[9, 34] = 1                                       # in the frame that stays
    mef.save("mo.fits", data, fits.Header(), np.full(data.shape, 4.0, f32), quality)

    def go(**more):
        get_task("iralign").run(input="mo", output="o", database="mo.db", alignment="shifts",
                                xshift=5, yshift=4, **more)
        _, _, var, flags = mef.load("o.fits")
        return var, flags

    var, flags = go()
    assert var[9, 34] == 4 and flags[9, 34] == 1             # whole pixels: as they were
    assert flags[-1, -1] == dq.NO_DATA and (flags == 1).sum() == 1
    get_task("iralign").run(input="mo", output="o", database="mo.db", alignment="shifts",
                            xshift=5.5, yshift=4, trimlimits="[2:2,2:2]")
    _, _, var, flags = mef.load("o.fits")
    # Halfway between two pixels of variance 4: a quarter of each.
    assert var[9, 12] == pytest.approx(2) and var[9, 34] == 4


def test_frames_off_the_image_and_far_apart_are_told(folder):
    far = _run("al_far")
    assert any("fell off the image" in str(note) for note in far.warnings)
    apart = _run("m1_apart")
    assert any("no overlap with a neighbour" in str(note) for note in apart.warnings)


def test_a_star_that_is_not_on_the_mosaic(folder):
    (folder / "off.crd").write_text("10 10\n500 10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2 of the coordinates"):
        _run("al_linear", coords="off.crd")


def test_another_mosaic_s_database(folder):
    _mosaic("g32")
    with pytest.raises(ValueError, match="record not found.*mo"):
        get_task("iralign").run(input="f11", output="o", database="mo.db", coords="g32.crd")
    fits.writeto("mo.fits", np.zeros((30, 30), f32), overwrite=True)
    with pytest.raises(ValueError, match="grid needs more"):
        get_task("iralign").run(input="mo", output="o", database="mo.db", coords="g32.crd")


def test_a_line_for_each_frame_whatever_the_terminal(folder):
    """What is printed is a table to be read back with --alignment file."""
    from click.testing import CliRunner

    from harwood.cli.main import app

    _mosaic("g32")
    printed = CliRunner().invoke(app, ["iralign", "mo.fits", "a_long_name_for_it.fits",
                                       "mo.db", "g32.crd"], env={"COLUMNS": "60"}).output
    rows = [line.split() for line in printed.splitlines() if line.startswith(" mo.fits[")]
    assert [len(row) for row in rows] == [6] * 6
