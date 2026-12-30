"""nhedit, chpixtype, imdivide, imfunction, imslice, imstack and imtile against IRAF 2.18's:
what they print, and the type, the pixels, the world system and the cards of what they write.

tests/data/iraf_imutil2 holds the images (iu_inputs.py), the cases (iu_cases.py) and IRAF's
answers (run.py -> imutil2.json.gz). What differs on purpose is said where it is tested.
"""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_imutil2"
GOLD = json.loads(gzip.decompress((HERE / "imutil2.json.gz").read_bytes()))
sys.path.insert(0, str(HERE))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"imutil2_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("iu_cases").CASES
stored, cards = _load("run").stored, _load("run").cards
TYPES = {"s": "short", "u": "ushort", "i": "int", "r": "real", "d": "double"}
IMAGES = [c for c in CASES if CASES[c][0] != "nhedit"]
EDITS = [c for c in CASES if CASES[c][0] == "nhedit"]


@pytest.fixture(scope="session")
def fresh(tmp_path_factory):
    where = tmp_path_factory.mktemp("imutil2")
    _load("iu_inputs").write(where)
    return where


@pytest.fixture
def folder(fresh, tmp_path, monkeypatch):
    import shutil

    shutil.copytree(fresh, tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case: str, monkeypatch=None):
    task, params, typed = CASES[case]
    params = dict(params)
    if task == "nhedit":
        params["images"] = [params["images"]]
        monkeypatch.setattr("sys.stdin", io.StringIO(typed))
    else:
        params["format"] = "iraf"
    if task == "imstack":
        params["images"] = [params["images"]]
    for key in ("pixtype", "opixtype"):
        if key in params:
            params[key] = TYPES[params[key]]
    if "mean" in params:
        params["mean"] = float(params["mean"])
    return get_task(task).run(**params)


def _pixels(image: dict) -> np.ndarray:
    kind = {16: np.int16, 32: np.int32, -32: np.float32, -64: np.float64}[image["bitpix"]]
    return np.array(image["data"], kind)


REFUSED = {
    "fun_lists": "lists do not match", "pix_lists": "lists do not match",
    "slice_lists": "lists do not match", "div_dims": "different dimensions",
    "div_sizes": "different sizes", "stack_sizes": "not consistent",
    "stack_dims": "not consistent", "tile_count": "not equal to nxsub",
}
OURS = {"div_inplace"}                      # IRAF does not write over an image; harwood does


@pytest.mark.parametrize("case", [c for c in IMAGES if c not in REFUSED and c not in OURS])
def test_the_image_is_irafs(folder, case):
    result, gold = _run(case), GOLD[case]
    told = [str(w).split(".  ")[0] for w in result.warnings]
    if case in ("slice_line", "slice_flat3"):
        assert any(gold["out"][0].rstrip(".") in w for w in told)
        assert not result.outputs
        return
    assert result.data.get("text", []) == gold["out"]
    assert gold["images"], case
    for name, wanted in gold["images"].items():
        got = stored(folder / f"{name}.fits")
        ours, theirs = got["header"], wanted["header"]
        if case == "fun_neg" and name == "o5":
            # the negative of an unsigned image, which IRAF wraps round
            assert got["bitpix"] == 32
            assert (_pixels(got) == -(_pixels(stored(folder / "fu.fits")) + 32768.0)).all()
            continue
        assert (got["bitpix"], got["bzero"]) == (wanted["bitpix"], wanted["bzero"])
        if case != "pix_negative":          # IRAF drops the axis of [8:8,*], one pixel long
            assert got["shape"] == wanted["shape"]
        a, b = _pixels(got), _pixels(wanted)
        same = np.ones(a.shape, bool)
        if case == "fun_reciprocal" and name == "o2":
            continue                        # all zeros in IRAF: tested below
        if wanted["bitpix"] == 16:          # what does not fit wraps in IRAF, stops here
            same = (a != 32767) & (a != -32768)
        if case == "tile_size":             # IRAF forgets the last line of the added ones
            same[-20:] = False
            assert (a[-20:] == 5).all()
        if wanted["bitpix"] == -64:         # the last bit depends on the machine's libm
            np.testing.assert_allclose(a, b, rtol=1e-14)
        else:
            np.testing.assert_array_equal(a[same], b[same])
        if case in ("fun_wcs", "pix_negative"):
            # images.read moves the header with a section, and leaves out what is its default
            theirs = {k: v for k, v in theirs.items() if k in ours
                      and k not in ("CTYPE3", "WAT3_001")}
            ours = {k: v for k, v in ours.items() if k in theirs}
            assert case != "fun_wcs" or {"CRVAL1", "CRPIX2", "CD1_1", "LTV2"} <= set(theirs)
        assert set(ours) == set(theirs)
        for key, value in theirs.items():
            if isinstance(value, float):
                assert ours[key] == pytest.approx(value, rel=1e-13, abs=1e-15), key
            else:
                assert ours[key] == value, key


@pytest.mark.parametrize("case", REFUSED)
def test_what_iraf_refuses_is_refused_with_a_reason(folder, case):
    assert not GOLD[case]["images"]
    with pytest.raises(ValueError, match=REFUSED[case]):
        _run(case)
    assert not (folder / "o1.fits").exists()


# ------------------------------------------------------------------- nhedit

#: Where harwood does not do as IRAF, case by case: lines and cards of IRAF's, and harwood's
#: in their place (None: left out).
INSTEAD = {
    "nh_edit_bool": {"SHUTTER =                   no / closed":            # not valid FITS
                     "SHUTTER =                    F / closed"},
    "nh_edit_number_to_text": {"EXPTIME =                 long / text":    # nor this
                               "EXPTIME = 'long    '           / text"},
    "nh_add_long": {"LONGKEYW=                    5 / too long":           # nor cut names
                    "HIERARCH LONGKEYWORD = 5 / too long"},
    "nh_addonly_there": {"h1 updated": None},                             # nothing changed
    "nh_verify_no": {"h1 updated": None},
    "nh_verify_delete_no": {"h1 updated": None},
    "nh_delete_standard": {
        "h1 updated": "Warning: Cannot delete image header parameter (i_naxis)"},
    "nh_rename_title": {"h1 updated": "cannot update h1,i_title"},
    # a second keyword of the same name is refused
    "nh_rename_many": {"h1,EXPTIME: EXPTIME -> BAND": None,
                       "BAND    =                   20 / seconds":
                       "EXPTIME =                   20 / seconds"},
    # the backslash that says "take this as it is" is not part of the value
    "nh_verify_slash": {"h1,FILTER: V -> \\yes / the filter":
                        "h1,FILTER: V -> yes / the filter",
                        "FILTER  = '\\yes    '           / the filter":
                        "FILTER  = 'yes     '           / the filter"},
    "nh_verify_rename_other": {"h1,FILTER: FILTER -> colour": "h1,FILTER: FILTER -> COLOUR"},
    "nh_edit_long_comment": {}, "nh_print_all": {}, "nh_edit_wild": {},
}
#: What IRAF keeps for its own images, and not in a FITS file; hedit leaves it out as well.
IMIO = ("i_ctime", "i_history", "i_limtime", "i_maxpixval", "i_minpixval", "i_mtime",
        "i_pixfile", "i_pixtype", "i_title")


def _wanted(case: str, lines: list) -> list:
    """IRAF's lines, without the / of a comment that is not there."""
    out = []
    for line in lines:
        line = INSTEAD.get(case, {}).get(line, line)
        if line is None:
            continue
        if line.startswith(("add ", "NEWKEY  =")) and line.endswith(" / ."):
            line = line[:-4]
        if case in ("nh_print_all", "nh_edit_wild") and line.startswith(
                tuple(f"h1,{name}" for name in IMIO)):
            continue
        line = line.rstrip()
        out.append(line[:-1].rstrip() if line.endswith(" /") else line)
    return out


@pytest.mark.parametrize("case", [c for c in EDITS if c not in (
    "nh_comfile", "nh_rename_long", "nh_delete_noupdate")])
def test_the_edit_is_irafs(folder, monkeypatch, capsys, case):
    result, gold = _run(case, monkeypatch), GOLD[case]
    said = result.data.get("text", [])
    if case == "nh_edit_long_comment":                      # IRAF cuts what it prints
        said = [line[:len(gold["out"][0])] for line in said]
    assert said == _wanted(case, gold["out"])
    for name, wanted in gold["images"].items():
        ours = cards(folder / f"{name}.fits")
        assert [c for c in ours if not c.startswith("HISTORY nhedit:")] == _wanted(
            case, wanted)
    asked = "".join(gold["err"]) if "verify" in case else ""
    asks = capsys.readouterr().err
    if case in ("nh_verify_no", "nh_verify_delete_no"):     # nothing to update, no question
        asked = asked.removesuffix("update h1 ? (yes): ")
    assert asks == asked


def test_the_command_file(folder):
    """IRAF's nhedit reads a default_pars that names no operation as 'do nothing by default':
    the plain edits of the file, and what it is asked to print, are skipped in silence."""
    result = _run("nh_comfile", pytest.MonkeyPatch())
    said, gold = result.data["text"], GOLD["nh_comfile"]
    skipped = ["FILTER: V -> R / the filter of the night", 'OBSERVER = "A. Person" / who',
               "EXPTIME: 20 / seconds -> 40 / doubled"]
    ours = [line for line in said if not any(line.endswith(s) for s in skipped)
            and not line.endswith("updated")]
    assert ours == _wanted("", gold["out"])
    assert [f"{h},{s}" for h in ("h1", "h2") for s in skipped] == [
        line for line in said if line not in ours and not line.endswith("updated")]
    for name in ("h1", "h2"):
        found = [c for c in cards(folder / f"{name}.fits")
                 if not c.startswith("HISTORY nhedit:")]
        assert [c for c in found if c[:8] not in ("EXPTIME ", "FILTER  ")] == [
            c for c in gold["images"][name] if c[:8] not in ("EXPTIME ", "FILTER  ")]
        assert "EXPTIME =                   40 / doubled" in found
        assert "FILTER  = 'R       '           / the filter of the night" in found
    told = " ".join(map(str, result.warnings))
    assert "h1,gain already exists" in told and "h1,NOTTHERE not found" in told


def _edit(**params):
    return get_task("nhedit").run(images=["h1"], **params)


def test_what_nhedit_refuses(folder):
    before = (folder / "h1.fits").read_bytes()
    for params, said in [
            (dict(fields="FILTER", value="averylongname", rename=True), "name of a keyword"),
            (dict(), "no field to edit"),
            (dict(comfile="nofile"), "no command file"),
            (dict(fields="add_textf", value="nofile", add=True), "no file nofile"),
            (dict(fields="EXPTIME", value="(nokey * 2)"), "cannot evaluate")]:
        with pytest.raises((ValueError, FileNotFoundError), match=said):
            _edit(**params)
    for line, said in [("FILTER R nothing=3", "'nothing' is not one of nhedit's options"),
                       ("FILTER R a b", "and then 'b'"), ("FILTER R show=maybe", "yes or no"),
                       ("FILTER R after+", "after takes a value")]:
        (folder / "bad").write_text("# a line\n" + line + "\n")
        with pytest.raises(ValueError, match=said) as error:
            _edit(comfile="bad")
        assert "bad, line 2" in str(error.value)
    assert (folder / "h1.fits").read_bytes() == before


def test_a_delete_without_update_says_so_and_deletes_nothing(folder):
    before = (folder / "h1.fits").read_bytes()
    result = _edit(fields="FILTER", delete=True, update=False)
    assert result.data["text"] == ["h1,FILTER deleted, no update"]
    assert (folder / "h1.fits").read_bytes() == before


def test_the_command_files_words():
    from harwood.tasks.nhedit import Command, commands, parse

    # IRAF's own example, with its commas
    assert parse('"DETSIZE", \'[1:2048,1:2048]\'', "") == (["DETSIZE", "[1:2048,1:2048]"], {})
    assert parse("ONELE1 del+ show+", "") == (["ONELE1"], {"delete": True, "show": True})
    assert parse('key 1.5 "it\'s" before="WCSDIM" addonly+ show = no', "") == (
        ["key", "1.5", "it's"], {"before": "WCSDIM", "addonly": True, "show": False})
    assert parse("OFFSET -5 'below zero'", "")[0] == ["OFFSET", "-5", "below zero"]
    found = commands("default_pars upda+ add+ show-\nA 1\nB del+\ndefault_pars add-\nC 2\n",
                     "f", Command(""))
    assert [(c.fields, c.operation, c.show) for c in found] == [
        ("A", "add", False), ("B", "delete", False), ("C", "edit", False)]


def test_the_pixels_and_the_extension_named_are_the_ones_edited(folder):
    from astropy.io import fits

    data = np.array([[1, 65535]], np.uint16)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data),
                  fits.ImageHDU(data)]).writeto("m.fits")
    get_task("nhedit").run(images=["m.fits[2]"], fields="GAIN", value="2.5", comment="e-/ADU",
                           add=True)
    with fits.open("m.fits") as hdus:
        assert "GAIN" not in hdus[0].header and "GAIN" not in hdus[1].header
        assert (hdus[2].header["GAIN"], hdus[2].header.comments["GAIN"]) == (2.5, "e-/ADU")
        assert (hdus[2].data == data).all()


def test_a_long_line_of_history_goes_on_in_the_next_card(folder):
    _edit(fields="history", value="word " * 30, add=True)
    found = [c for c in cards(folder / "h1.fits") if c.startswith("HISTORY  word")]
    assert len(found) == 3 and " ".join(c[9:] for c in found).split() == ["word"] * 30


# ------------------------------------------------- what IRAF gets wrong, and VAR and DQ

def test_the_reciprocal_of_a_double_image(folder):
    get_task("imfunction").run(input="fd", output="o", function="reciprocal", format="iraf")
    before, after = (_pixels(stored(folder / f"{n}.fits")) for n in ("fd", "o"))
    good = before != 0
    np.testing.assert_allclose(after[good], 1 / before[good], rtol=1e-15)
    assert (after[~good] == 0).all() and not np.any(_pixels(
        GOLD["fun_reciprocal"]["images"]["o2"])[1:14] > 1e-30)


def test_a_pixel_that_does_not_fit_stops_at_the_limit(folder):
    result = get_task("chpixtype").run(input="wide,fr", output="o,p", newpixtype="short",
                                       format="iraf")
    wide, out = stored(folder / "wide.fits"), stored(folder / "o.fits")
    assert (_pixels(out) == np.clip(_pixels(wide), -32768, 32767)).all()
    assert "do not fit in short" in str(result.warnings[0])
    assert _pixels(stored(folder / "p.fits")).max() == 32767


def test_dividing_in_place(folder):
    ratio = get_task("imdivide").run(numerator="dr", denominator="dd", resultant="r",
                                     format="iraf")
    get_task("imdivide").run(numerator="dr", denominator="dd", resultant="dr", format="iraf")
    assert stored(folder / "dr.fits")["data"] == stored(folder / "r.fits")["data"]
    assert ratio.data["mean"] == pytest.approx(482.1064, abs=1e-3)
    with pytest.raises(ValueError, match="mean of the ratio is zero"):
        get_task("imfunction").run(input="dr", output="z", function="neg", format="iraf")
        get_task("imarith").run(operand1="dr", op="*", operand2="0", result="z.fits")
        get_task("imdivide").run(numerator="z.fits", denominator="dd", resultant="n")


def _with_errors(name, shape, seed=3):
    from astropy.io import fits

    from harwood.core import mef

    data = np.random.default_rng(seed).normal(50, 5, shape)
    quality = np.zeros(shape, np.uint16)
    quality[(0,) * len(shape)] = 1
    header = fits.Header()
    header["OBJECT"] = name
    mef.save(f"{name}.fits", data.astype(np.float32), header, data / 10, quality)
    return data.astype(np.float32).astype(float), data / 10, quality


def _planes(name):
    from harwood.core import mef

    data, _, var, quality = mef.load(f"{name}.fits")
    return data, var, quality


def test_the_uncertainty_and_the_flags_go_along(folder):
    data, var, quality = _with_errors("e", (3, 4, 5))
    get_task("imslice").run(input="e.fits", output="s", slice_dimension=3)
    get_task("imstack").run(images=["s001.fits,s002.fits,s003.fits"], output="back")
    for ours, wanted in zip(_planes("back"), (data, var, quality), strict=True):
        np.testing.assert_allclose(ours, wanted, rtol=1e-6)
    one = _planes("s001")
    assert one[2][0, 0] == 1 and not _planes("s002")[2].any()
    get_task("imfunction").run(input="s001", output="log", function="ln")
    log = _planes("log")
    np.testing.assert_allclose(log[1], one[1] / one[0] ** 2, rtol=1e-5)
    assert log[2][0, 0] == 1
    get_task("imtile").run(input="s001,s002", output="t", nctile=2, nltile=1)
    tiled = _planes("t")
    np.testing.assert_allclose(tiled[1][:, :5], one[1], rtol=1e-6)
    assert tiled[2][0, 5] == 16                              # the gap between the tiles
    get_task("imdivide").run(numerator="s001", denominator="s002", resultant="q",
                             rescale="mean", mean=10.0)
    q, two = _planes("q"), _planes("s002")
    np.testing.assert_allclose(
        q[1], q[0] ** 2 * (one[1] / one[0] ** 2 + two[1] / two[0] ** 2), rtol=1e-4)
    assert q[0].mean() == pytest.approx(10, rel=1e-5)


@pytest.mark.parametrize("name", _load("iu_cases").FUNCTIONS)
def test_the_variance_of_a_function_is_its_slope_squared(name):
    from harwood.core import imfunction

    x = np.array([0.2, 0.5, 0.9])
    step = 1e-6
    out, good = imfunction.apply(name, x, True)
    slope = (imfunction.apply(name, x + step, True)[0]
             - imfunction.apply(name, x - step, True)[0]) / (2 * step)
    np.testing.assert_allclose(imfunction.variance(name, x, out, np.full(3, 4.0), good),
                               4 * slope ** 2, rtol=1e-6)


def test_a_plane_knows_where_it_was_in_the_cube(folder):
    """The world coordinates of a slice are the cube's, and stacking slices in a row gives
    the cube's world system back."""
    get_task("imslice").run(input="tilt", output="s", slice_dimension=3, format="iraf")
    head = stored(folder / "s002.fits")["header"]
    assert (head["WAXMAP01"], head["LTV3"], head["WCSDIM"]) == ("1 0 2 0 0 1", -1.0, 3)
    get_task("imstack").run(images=["s001,s002,s003"], output="back", format="iraf")
    cube, back = stored(folder / "tilt.fits"), stored(folder / "back.fits")
    assert back["data"] == cube["data"] and "WAXMAP01" not in back["header"]
    for key in ("CRPIX1", "CRPIX3", "CD3_3", "CD1_3", "CRVAL3"):
        assert back["header"][key] == pytest.approx(cube["header"][key])


AXES = list(zip([(*a, w) for a in _load("iu_cases").AXES for w in ("physical", "world")],
                json.loads((HERE / "axes.json").read_text()), strict=True))


@pytest.mark.parametrize("asked, wanted", AXES)
def test_wcsctran_reads_a_slice_as_irafs_does(folder, asked, wanted):
    """The axis that was cut has its coordinate still, in physical and in world."""
    case, image, coords, system = asked
    _run(case)
    Path(coords).write_text(_load("iu_cases").COORDS[coords])
    name, bracket, section = image.partition("[")
    result = get_task("wcsctran").run(
        input=[coords], output=["STDOUT"], image=[f"{name}.fits{bracket}{section}"],
        inwcs="logical", outwcs=system, columns="1 2 3", verbose=False)
    assert result.stdout == wanted


def test_names_with_fits_and_what_is_left_out(folder):
    result = get_task("imslice").run(input="a,s1", output="col.fits,x", slice_dimension=1)
    assert [p.name for p in result.outputs][:2] == ["col001.fits", "col002.fits"]
    assert "1 dimensional" in str(result.warnings[0])
    result = get_task("chpixtype").run(input="r1", output="o", newpixtype="int",
                                       oldpixtype="short")
    assert not result.outputs and "none of the images is short" in str(result.warnings[0])
    with pytest.raises(ValueError, match="none is measured"):
        get_task("imtile").run(input="t1", output="o", nctile=1, nltile=1, subtract=True)


def test_they_run_from_the_command_line(folder):
    from click.testing import CliRunner

    from harwood.cli.main import app

    def shell(*words):
        done = CliRunner().invoke(app, list(words))
        assert done.exit_code == 0, done.output
        return done.output

    assert "fr.fits -> o.fits  function: sqrt" in shell("imfunction", "fr.fits", "o.fits",
                                                        "sqrt")
    shell("chpixtype", "r1.fits", "i.fits", "int")
    shell("imdivide", "ds.fits", "dr.fits", "q.fits", "--verbose")
    shell("imslice", "cube1.fits", "s", "3")
    shell("imstack", "s001.fits,s002.fits", "st.fits")
    shell("imtile", "t1.fits,t2.fits", "ti.fits", "2", "1")
    assert "h1.fits,FILTER: V -> R / red" in shell(
        "nhedit", "h1.fits", "--fields", "FILTER", "--value", "R", "--comment", "red")
    for task in ("nhedit", "chpixtype", "imdivide", "imfunction", "imslice", "imstack",
                 "imtile"):
        assert get_task(task).description
