"""proto's small tasks (imcntr, epix, imscale, ringavg, fields, joinlines, interp, hfix,
mkglbhdr, mskregions) against IRAF 2.18's: every pixel, card and line they give.

tests/data/iraf_proto2 holds the files (pro_inputs.py), the cases (pro_cases.py) and IRAF's
answers (run.py -> proto.npz, index.json). Where IRAF errs the case is in DIFFERS, with a test
of its own.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import plio, protools
from harwood.core.registry import get_task
from harwood.tasks import protools as tasks

HERE = Path(__file__).parent / "data" / "iraf_proto2"
PIXELS = np.load(HERE / "proto.npz")["pixels"]
INDEX = json.loads((HERE / "index.json").read_text(encoding="utf-8"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("pro_cases").CASES
WHERE, at = {}, 0
for _name, _entry in INDEX.items():
    if "image" in _entry:
        WHERE[_name] = at
        at += int(np.prod(_entry["image"][1]))

REFUSED = {
    "epix-u": "does not fit", "epix-short-big": "does not fit", "epix-out": "is outside",
    "fields-10": "Missing field in input", "fields-11": "Error in field specification",
    "fields-12": "Error in line specification", "fields-nofile": "Cannot open file",
    "joinlines-nofile": "Cannot open file", "interp-none": "Table has no entries",
    "interp-curve-loop": "implies infinite loop", "mskregions-noref": "Cannot open reference"}
#: No pixel in the limits: IRAF goes on, with a mean and a scale of 0.
EMPTY = ["imscale-i-cut", "imscale-u-cut", "imscale-none"]
DIFFERS = {"imcntr-edge", "imcntr-corner", "joinlines-all", "joinlines-three",
           "joinlines-delim", "interp-two-files", "interp-curve-linear", "interp-curve-down",
           "interp-curve-last", "mskregions-circles", "mskregions-circles-number",
           "mskregions-blob", "mskregions-blob-number", "mskregions-nine",
           "mskregions-nine-number"}


@pytest.fixture(scope="session")
def fresh(tmp_path_factory):
    where = tmp_path_factory.mktemp("proto2")
    _load("pro_inputs").write(where)
    return where


@pytest.fixture
def folder(fresh, monkeypatch):
    monkeypatch.chdir(fresh)
    return fresh


def _gold(name: str):
    kind, shape = INDEX[name]["image"]
    start = WHERE[name]
    return kind, PIXELS[start:start + int(np.prod(shape))].reshape(shape)


def _fits(names: str) -> list[str]:
    return [f"{n}.fits" for n in names.split(",")]


def run(name: str, where: Path):
    """The case by harwood, and the file it wrote."""
    task, given = CASES[name]
    p = {k: {"yes": True, "no": False}.get(v, v) for k, v in given.items()}
    file = where / f"{name}.fits"
    if task == "imcntr":
        p["input"] = _fits(p["input"])
    elif task == "ringavg":
        p["image"] += ".fits"
    elif task == "imscale":
        p.update(input=_fits(p["input"]), output=str(file), format="iraf")
    elif task == "epix":
        shutil.copy(p.pop("image_name") + ".fits", file)
        p["image"] = str(file)
    elif task == "hfix":
        shutil.copy(p["images"] + ".fits", file)
        p["images"] = [str(file)]
    elif task == "mkglbhdr":
        p.update(input=_fits(p["input"]), output=str(file))
        if "reference" in p:
            p["reference"] += ".fits"
    elif task == "fields":
        p["files"] = [p["files"]]
    elif task == "joinlines":
        p["input"] = [p.pop("list1"), *([p.pop("list2")] if "list2" in p else [])]
        p.setdefault("maxchars", 161)
    elif task == "interp" and "input" in p:
        p["input"] = [p["input"]]
    elif task == "mskregions":
        file = where / f"{name}.pl"
        p["masks"] = str(file)
        if p.get("refimages"):
            p["refimages"] += ".fits"
    return get_task(task).run(**p), file


def _said(result, name: str) -> list[str]:
    """What it printed, with the names as IRAF's run had them."""
    number = f"{list(CASES).index(name) + 1:03d}"
    out = []
    for line in result.stdout or []:
        for end in (".fits", ".pl"):
            line = line.replace(str(Path.cwd() / name) + end, f"out{number}")
        out.append(line.replace(".fits", "").rstrip())
    return out


def _of_iraf(name: str) -> list[str]:
    return [s.replace(".pl", "").rstrip() for s in INDEX[name].get("said", [])]


IMAGES = ("epix", "hfix", "mkglbhdr", "imscale", "mskregions")
SAME = [c for c in CASES if c not in REFUSED and c not in DIFFERS and c not in EMPTY]


@pytest.fixture
def as_iraf(monkeypatch):
    """IRAF's precision, where harwood's is better: the sum of imscale and ringavg's radii."""
    monkeypatch.setattr(tasks, "_mean", functools.partial(tasks._mean, single=True))
    monkeypatch.setattr(protools, "rings", functools.partial(protools.rings, listed=True))


@pytest.mark.parametrize("name", SAME)
def test_the_same_as_iraf(name, folder, tmp_path, monkeypatch, as_iraf):
    if name.startswith("hfix") and sys.platform == "win32":
        pytest.skip("IRAF's commands are for sh; test_hfix has one that runs anywhere")
    for item in folder.iterdir():
        shutil.copy(item, tmp_path)
    monkeypatch.chdir(tmp_path)
    task = CASES[name][0]
    result, file = run(name, tmp_path)
    assert _said(result, name) == _of_iraf(name)
    if "image" in INDEX[name] and task in IMAGES:
        kind, gold = _gold(name)
        if file.suffix == ".pl":
            data = plio.read(file)[0]
        else:
            with fits.open(file, do_not_scale_image_data=True) as hdul:
                data = hdul[0].data
                assert hdul[0].header["BITPIX"] == kind
        np.testing.assert_array_equal(np.asarray(data, np.float32), gold)
    if "cards" in INDEX[name]:
        own = ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "ORIGIN", "DATE", "IRAF-TLM")
        cards = [c.image.rstrip() for c in fits.getheader(file).cards]
        # IRAF's mkglbhdr leaves blank cards of what it took out.
        drop = (lambda c: not c) if task == "mkglbhdr" else (lambda c: False)
        gold = list(INDEX[name]["cards"])
        while gold and not gold[-1]:
            gold.pop()
        assert [c for c in cards if not c.startswith(own) and not drop(c)] == \
            [c for c in gold if not c.startswith(own) and not drop(c)]


@pytest.mark.parametrize("name", REFUSED)
def test_refused(name, folder, tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)) as error:
        run(name, tmp_path)
    assert REFUSED[name] in str(error.value)


@pytest.mark.parametrize("name", EMPTY)
def test_no_pixels_in_the_limits_is_refused(name, folder, tmp_path):
    assert "    Scale = 0." in INDEX[name]["said"]
    with pytest.raises(ValueError, match="no pixels between the limits"):
        run(name, tmp_path)


# ------------------------------------------------------- where IRAF errs

def test_imcntr_box_cut_by_the_edge(folder, tmp_path):
    """mpc_colsum takes the wrong pixels for y when the box is not square; x is the same, and y
    is that of the lines' own sums."""
    for name, y in (("imcntr-edge", 5.2), ("imcntr-corner", 44.0)):
        result, _ = run(name, tmp_path)
        said = _said(result, name)[0].split()
        gold = _of_iraf(name)[0].split()
        assert said[:3] == gold[:3] and said[4] != gold[4]
        assert abs(result.data["rows"][0]["y"] - y) < 0.02


def test_joinlines_last_line_with_no_newline(folder, tmp_path):
    """IRAF puts what stands for a missing line after the last of a file that does not end."""
    for name in ("joinlines-all", "joinlines-three", "joinlines-delim"):
        result, _ = run(name, tmp_path)
        said, gold = _said(result, name), _of_iraf(name)
        missing = CASES[name][1].get("missing", "Missing")
        assert said[:-1] == gold[:-1]
        assert said[-1].replace("10 100", "10 100" + missing) == gold[-1]


def test_interp_lines_that_are_not_numbers(folder, tmp_path):
    """IRAF gives the last y again for a blank line and for a word."""
    result, _ = run("interp-two-files", tmp_path)
    gold = _of_iraf("interp-two-files")
    again = [s for k, s in enumerate(gold) if k and s == gold[k - 1]]
    assert len(again) == 2
    assert _said(result, "interp-two-files") == [s for k, s in enumerate(gold)
                                                 if not k or s != gold[k - 1]]
    assert len([w for w in result.warnings if "not a number" in str(w)]) == 1


def test_interp_curves(folder, tmp_path):
    """IRAF's curve is a spline whatever int_mode is, loses its last point to the rounding of
    dx, and does not go down."""
    linear, _ = run("interp-curve-linear", tmp_path)
    gold = [float(s.split()[1]) for s in _of_iraf("interp-curve-linear")]
    x, y = np.array([(r["x"], r["y"]) for r in linear.data["rows"]]).T
    table = np.loadtxt(folder / "tab.txt")
    np.testing.assert_allclose(y, np.interp(x, *table.T))
    assert not np.allclose(y, gold, rtol=1e-3)
    last, _ = run("interp-curve-last", tmp_path)
    assert _said(last, "interp-curve-last")[:-1] == _of_iraf("interp-curve-last")
    assert last.data["rows"][-1]["x"] == pytest.approx(2)
    down, _ = run("interp-curve-down", tmp_path)
    assert not _of_iraf("interp-curve-down") and len(down.data["rows"]) == 7


def test_mskregions_circle_outside(folder, tmp_path):
    """IRAF marks the pixel at the edge on the lines of a circle that is past it."""
    for name in ("mskregions-circles", "mskregions-circles-number"):
        _, file = run(name, tmp_path)
        gold, own = _gold(name)[1], plio.read(file)[0]
        where = np.argwhere(gold != own)
        assert len(where) == 2 and set(where[:, 1]) == {63}
        assert not own[tuple(where.T)].any()


def test_mskregions_line_that_is_not_a_region(folder, tmp_path):
    """IRAF stops at an expression with a name it does not have, and marks nothing."""
    result, file = run("mskregions-blob", tmp_path)
    own = plio.read(file)[0]
    assert own[19, 19] and own[39, 39] and own.sum() == 84
    assert any("line 2 is not a region" in str(w) for w in result.warnings)


def test_mskregions_range_that_is_not_one(folder, tmp_path, monkeypatch):
    """IRAF marks nothing for 'columns 9a' and does not say so."""
    for item in folder.iterdir():
        shutil.copy(item, tmp_path)
    monkeypatch.chdir(tmp_path)
    for name in ("mskregions-nine", "mskregions-nine-number"):
        result, file = run(name, tmp_path)
        assert not plio.read(file)[0].any() and not _gold(name)[1].any()
        assert _said(result, name) == [*_of_iraf(name), "    Region 1 cannot be decoded"]


def test_precision(folder, tmp_path):
    """The mean of a large image, which IRAF adds up in single precision, and radii that
    pradprof's list rounds to two decimals."""
    big = np.full((3000, 3000), 1000.1, "f4")
    assert tasks._mean(big, None, None) == np.float32(1000.1)
    assert abs(tasks._mean(big, None, None, single=True) - 1000.1) > 1
    flat = np.ones((21, 21), "f4")
    exact = protools.rings(flat, 11, 11.09, 0, 5, 1)
    listed = protools.rings(flat, 11, 11.09, 0, 5, 1, listed=True)
    assert sum(r[2] for r in exact) == sum(r[2] for r in listed)
    y, x = np.mgrid[1:22, 1:22]
    dist = np.hypot(x - 11, y - 11.09)
    assert exact[0][2] == (dist <= 1).sum()


# --------------------------------------------------------------- the rest

def test_epix_in_place_and_its_history(folder, tmp_path):
    shutil.copy("s.fits", tmp_path / "x.fits")
    before = fits.getdata(tmp_path / "x.fits").copy()
    get_task("epix").run(image=str(tmp_path / "x.fits"), xcoord=5, ycoord=6, new_value=7.9)
    after = fits.getdata(tmp_path / "x.fits")
    assert after[5, 4] == 7 and (after != before).sum() == 1
    assert "[5,6]" in str(fits.getheader(tmp_path / "x.fits")["HISTORY"])
    look = get_task("epix").run(image=str(tmp_path / "x.fits"), xcoord=5, ycoord=6)
    assert not look.outputs and look.data["old"] == 7


def test_epix_of_unsigned_pixels(folder, tmp_path):
    shutil.copy("u.fits", tmp_path / "x.fits")
    get_task("epix").run(image=str(tmp_path / "x.fits"), xcoord=5, ycoord=6, new_value=60000)
    assert fits.getdata(tmp_path / "x.fits")[5, 4] == 60000


def test_hfix(folder, tmp_path):
    shutil.copy("h1.fits", tmp_path / "x.fits")
    image = str(tmp_path / "x.fits")
    script = tmp_path / "edit.py"
    script.write_text(
        "import sys\n"
        "text = open(sys.argv[1]).read().replace('M 92', 'M 13')\n"
        "open(sys.argv[1], 'w').write(text + 'NEW     = 4\\nNAXIS   = 7\\nbad line\\n')\n",
        encoding="utf-8")
    command = f'"{sys.executable}" "{script}" $fname'
    data = fits.getdata(image).copy()
    kept = get_task("hfix").run(images=[image], command=command, update=False)
    assert not kept.outputs and fits.getheader(image)["OBJECT"] == "M 92"
    result = get_task("hfix").run(images=[image], command=command)
    header = fits.getheader(image)
    assert header["OBJECT"] == "M 13" and header["NEW"] == 4 and header["NAXIS"] == 2
    assert len(result.warnings) == 2
    np.testing.assert_array_equal(fits.getdata(image), data)
    with pytest.raises(ValueError, match="stopped with status"):
        get_task("hfix").run(images=[image],
                             command=f'"{sys.executable}" -c "raise SystemExit(3)"')
    assert fits.getheader(image)["OBJECT"] == "M 13"


def test_the_header_of_harwoods_own_files(folder, tmp_path):
    """The exposure's cards are in the first header, and the pixels after it."""
    image = str(tmp_path / "x.fits")
    get_task("imscale").run(input=["h1.fits"], output=image, mean=5)
    script = tmp_path / "edit.py"
    script.write_text("import sys\ntext = open(sys.argv[1]).read().replace('KPNO', 'OPD ')\n"
                      "open(sys.argv[1], 'w').write(text)\n", encoding="utf-8")
    import sys

    get_task("hfix").run(images=[image], command=f'"{sys.executable}" "{script}" $fname')
    get_task("epix").run(image=image, xcoord=2, ycoord=3, new_value=9)
    with fits.open(image) as hdul:
        assert len(hdul) > 1
        assert hdul[0].header["OBSERVAT"].strip() == "OPD"
        assert "epix: [2,3]" in str(hdul[0].header["HISTORY"])
        assert next(h.data for h in hdul if h.data is not None)[2, 1] == 9


def test_stdin_and_append(folder, tmp_path, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("a b c\nd e f\n"))
    assert get_task("fields").run(files=["STDIN"], fields="3,1").stdout == ["c   a   ",
                                                                            "f   d   "]
    monkeypatch.setattr("sys.stdin", io.StringIO("2\n"))
    said = get_task("interp").run(tbl_file="two.txt", int_mode="linear").stdout
    assert said == ["          2.            3."]
    out = tmp_path / "joined.txt"
    for _ in range(2):
        get_task("joinlines").run(input=["t3.txt", "t2.txt"], output=str(out))
    assert out.read_text(encoding="utf-8").splitlines() == ["x 1 10", "y 2 20", "z 3 30"] * 2


def test_interp_refuses_a_table_out_of_order(folder, tmp_path):
    (tmp_path / "t.txt").write_text("1 1\n3 2\n2 5\n")
    with pytest.raises(ValueError, match="do not go one way"):
        get_task("interp").run(tbl_file=str(tmp_path / "t.txt"), x1=1, x2=3, dx=1)


def test_imscale_mean(folder, tmp_path):
    result = get_task("imscale").run(input=["r.fits"], output=str(tmp_path / "x.fits"),
                                     mean=2.0)
    with fits.open(tmp_path / "x.fits") as hdul:
        data = next(h.data for h in hdul if h.data is not None)
    assert data.mean(dtype=float) == pytest.approx(2.0, rel=1e-6)
    assert result.data["rows"][0]["scale"] == pytest.approx(2 / fits.getdata("r.fits").mean(
        dtype=float), rel=1e-6)
