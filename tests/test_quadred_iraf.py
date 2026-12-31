"""IRAF's quadred package against IRAF 2.18: quadproc, quadsplit, quadjoin, quadscale,
quadsections, gainmeasure, qstatistics, qhistogram and the three combines.
tests/data/iraf_quadred has the frames (quad_inputs.py), the calls (quad_cases.py) and what
IRAF said and wrote (run.py -> quadred.json, quadred.npz)."""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import images
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_quadred"
GOLD = json.loads((HERE / "quadred.json").read_text(encoding="utf-8"))
PIXELS = np.load(HERE / "quadred.npz")
sys.path.insert(0, str(HERE))
from quad_cases import CASES  # noqa: E402
from quad_inputs import write  # noqa: E402

POSITIONAL = {"quadproc": ["input"], "quadsplit": ["input"], "quadjoin": ["input"],
              "quadscale": ["input", "output"], "quadsections": ["images"],
              "gainmeasure": ["flat1", "flat2", "zero1", "zero2", "section"],
              "qstatistics": ["images"], "qhistogram": ["image"], "imdelete": ["input"]}
SHORT = {"low": "low_reject", "high": "high_reject", "naver": "naverage"}
#: IRAF's quadproc has these on; harwood's, as its ccdproc, does nothing unasked.
ON = ("fixpix", "overscan", "trim", "zerocor", "darkcor", "flatcor")


@pytest.fixture(scope="session")
def frames(tmp_path_factory):
    folder = tmp_path_factory.mktemp("quadred")
    write(folder)
    return folder


@pytest.fixture(autouse=True)
def folder(frames, tmp_path, monkeypatch):
    for name in frames.iterdir():
        (tmp_path / name.name).write_bytes(name.read_bytes())
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _params(task, words, shared):
    params, names = {}, list(POSITIONAL.get(task, ["input"]))
    for word in words:
        key, equals, value = word.partition("=")
        if equals and key.isidentifier():
            params[SHORT.get(key, key)] = value
        elif word and word[-1] in "+-" and word[:-1].isidentifier():
            params[word[:-1]] = word[-1] == "+"
        else:
            name = names.pop(0)
            params[name] = images.split_list(word) if name in ("images",) or \
                (name == "input" and task not in ("quadsplit", "quadjoin", "quadscale")) \
                else word
    params.pop("format", None)
    if task == "quadproc":
        params = {**dict.fromkeys(ON, True), **params, "inplace": True, **shared,
                  "format": "iraf"}
    elif task in ("quadsplit", "quadjoin"):
        params["logfile"] = "log"
        if task == "quadjoin":
            params.update({k: v for k, v in shared.items() if k == "backup"}, inplace=True)
    elif task.endswith("combine"):
        output = params.get("output", {"qz": "Zero", "qf": "Flat", "qd": "Dark"}[task[:2]])
        params.update(logfile="log", format="iraf", output=output + ".fits")
    return params


def run(case):
    """The case's commands, one after the other; the last result, and all that was said."""
    shared, said, result = {"logfile": "log"}, [], None
    settings = {}
    for line in CASES[case]:
        words = shlex.split(line.replace("\\n", "\\\\n"))
        if "=" in words[0]:
            key, _, value = words[0].partition("=")
            if key.startswith("quadproc."):
                settings[key[9:]] = value if value != "no" else False
            else:
                shared[key] = value
            continue
        if words[0] == "verbose+":
            shared["verbose"] = True
            continue
        params = _params(words[0], words[1:], shared)
        if words[0] == "quadproc":
            params.update(settings)
        elif words[0] == "imdelete":
            params["verify"] = False
        if params.pop("process", False) or words[0] == "qflatcombine" and settings:
            # process=yes, with the parameters the case gave quadproc
            kind = words[0][1:-7]
            get_task("quadproc").run(input=params["input"], ccdtype=kind, inplace=True,
                                     format="iraf", logfile="log",
                                     **{**dict.fromkeys(ON, True), **settings})
        result = get_task(words[0]).run(**params)
        said.extend(result.stdout or [])
    return result, said


def _undated(value):
    return re.sub(r"^[A-Z][a-z]{2} [ \d]\d [ \d]\d:\d\d ", "", value) \
        if isinstance(value, str) else value


#: Cards that harwood adds or writes its own way.
OWN = {"HARWOOD", "HRWDDATE", "HISTORY", "COMMENT", "SIMPLE", "BITPIX", "EXTEND", "CCDMEANT",
       "IMCMB001", "IMCMB002", "IMCMB003", "BZERO", "BSCALE", "BPM", ""}
#: The system IRAF writes out when it is the plain one.
PLAIN = re.compile(r"(WCSDIM|WAT\d_\d+|LTM\d_\d)$")


def _cards(header) -> dict:
    out = {}
    for key in header:
        if key in OWN or PLAIN.match(key):
            continue
        value = _undated(header[key])
        out[key] = value.replace(".fits", "") if isinstance(value, str) else value
    return out


def _same(case, folder, but=(), only=None):
    for name, image in GOLD[case]["images"].items():
        if only and name not in only:
            continue
        with fits.open(folder / name, memmap=False) as hdus:
            pixels = PIXELS[f"{case}/{name}"]
            assert hdus[0].data.dtype.newbyteorder("=") == pixels.dtype.newbyteorder("="), name
            np.testing.assert_array_equal(hdus[0].data, pixels, err_msg=name)
            mine, irafs = _cards(hdus[0].header), _cards(image["cards"])
            for key in but:
                mine.pop(key, None)
                irafs.pop(key, None)
            for key, value in irafs.items():
                # a card holds 68 characters, and harwood's names of files have .fits
                if key.endswith("COR") and str(value).startswith(str(mine.get(key))):
                    mine[key] = value
            assert mine == irafs, name


KINDS = ("q4h", "q2h", "p2h", "q4", "q2", "q1", "w2")
OT = [f"ot_{k}" for k in KINDS]
PROCESSED = [*OT, *(f"all_{k}" for k in KINDS), "fit", "fit_sample", "ovonly", "trimonly",
             "fix", "fix_old", "again", "params", "type", "flat_type", "mixed", "pixeltype",
             "backup", "zero", "zero_proc", "dark"]
#: Without sections for each amplifier in the header IRAF writes the line with no section.
BLANK = tuple(root + amp for root in ("OVERSC", "TRIM") for amp in ("11", "12", "21", "22"))


@pytest.mark.parametrize("case", PROCESSED)
def test_quadproc_and_the_combines_write_irafs_pixels(case, folder):
    run(case)
    # a calibration that is not among the images corrected is left as it was, and IRAF's
    # writes over it
    only = {"params": ["q4ho1.fits"], "flat_type": ["q4hf1.fits"],
            "pixeltype": ["q4ho1.fits"], "backup": ["q4ho1.fits", "Bq4ho1.fits"]}.get(case)
    _same(case, folder, BLANK, only)


def test_a_night_from_raw_frames_to_the_object(folder):
    """Zero, flats through quadproc, their combine and the object through all of it."""
    run("night")
    _same("night", folder, BLANK, ["FlatV.fits", "q4hf1.fits", "q4hf2.fits", "q4ho1.fits"])


def test_qflatcombine_scales_raw_integers_without_cutting_them(folder):
    """IRAF combines raw integer frames in integers: each pixel, once scaled, loses its
    fraction before the average, up to 1 ADU low. harwood keeps it."""
    run("flat")
    irafs = PIXELS["flat/FlatV.fits"]
    mine = fits.getdata(folder / "FlatV.fits")
    difference = mine - irafs
    assert difference.min() > -0.01 and difference.max() < 1.0
    assert 0.3 < difference.mean() < 0.7


def _log(text) -> list[str]:
    lines = [re.sub(r"[A-Z][a-z]{2} [ \d]\d [ \d]\d:\d\d ", "", line).replace(".fits", "")
             for line in text.splitlines()]
    return [line.rstrip() for line in lines if line.strip()]


@pytest.mark.parametrize("case", [*PROCESSED[:-3], "verbose"])
def test_the_log_is_irafs(case, folder):
    run(case)
    mine = _log((folder / "log").read_text(encoding="utf-8"))
    irafs = _log(GOLD[case]["log"])
    # IRAF's line of an old header names no section
    blank = [re.sub(r"section is \[[^]]*\]", "section is ", line).rstrip() for line in mine]
    empty = {line for line in irafs if re.search(r"AMP..: .*section is ?( with|$)", line)}
    mine = [bare if bare in empty else line for line, bare in zip(mine, blank, strict=True)]
    # the bad pixels go to the log too, and a calibration is said to be processed each time
    # it is, on the way or as one of the images: IRAF writes over it the first time
    mine = [line for line in mine if "Bad pixel file" not in line]
    if case.startswith("all"):
        mine, irafs = sorted(set(mine)), sorted(set(irafs))
    assert mine == irafs


def _lines(case) -> list[str]:
    return [line.rstrip() for line in GOLD[case]["out"].splitlines()]


#: A frame that one amplifier read, with the sections of the whole: IRAF leaves the right
#: margin that TRIMSEC takes off on, and cuts the other three.
TRIM_OF_ONE = ("[4:34,3:29]", "[4:31,3:29]")


def said_of_one(wanted) -> list[str]:
    return [line.rstrip() for line in get_task("quadsections").run(
        images=["q1o1"], window="trimsec", section=wanted, template="$A$S ").stdout]


def _moved(kind, wanted, first=3) -> str:
    """The section to give harwood for it to choose what IRAF chooses. With the sections of
    each amplifier in the header IRAF counts the place from column 0 and not from where
    the data of the first amplifier begin, 3 in the raw frame and 1 in one corrected."""
    x1, x2, y1, y2 = map(int, re.findall(r"\d+", wanted))
    if kind.endswith("h") or first == 1:
        x1, x2, y1, y2 = x1 + first, x2 + first, y1 + 1, y2 + 1
    return f"[{x1}:{x2},{y1}:{y2}]"


@pytest.mark.parametrize("window", ["datasec", "trimsec", "biassec", "reflect", "duplicate"])
@pytest.mark.parametrize("kind", KINDS)
def test_quadsections_writes_irafs_sections(kind, window):
    irafs = _lines(f"sec_{kind}_{window}")
    said = run(f"sec_{kind}_{window}")[1]
    if window in ("reflect", "duplicate") and kind.endswith("h"):
        # with no section the place is all of the data, and IRAF's is displaced
        assert [line.rstrip() for line in said] == _lines(f"sec_{kind}_datasec")
        said = get_task("quadsections").run(
            images=[f"{kind}o1"], window=window, template="$I $A $S\\n",
            section="[4:34,2:30]").stdout
    if (kind, window) == ("q1", "trimsec"):
        irafs = [line.replace(*TRIM_OF_ONE) for line in irafs]
    assert [line.rstrip() for line in said] == irafs


@pytest.mark.parametrize("window", ["datasec", "trimsec", "biassec", "reflect", "duplicate"])
@pytest.mark.parametrize("kind", KINDS)
def test_quadsections_inside_a_section(kind, window):
    wanted = "[10:50,5:40]"
    if window in ("reflect", "duplicate"):
        wanted = _moved(kind, wanted)
    if (kind, window) == ("q1", "trimsec"):
        assert said_of_one(wanted) == [_lines("part_q1_trimsec")[0].replace(":34,", ":31,")]
        return
    said = get_task("quadsections").run(images=[f"{kind}o1"], window=window, section=wanted,
                                        template="$A$S ").stdout
    assert [line.rstrip() for line in said] == _lines(f"part_{kind}_{window}")


@pytest.mark.parametrize("case", ["sec_default", "sec_name", "sec_tab"])
def test_quadsections_templates_and_names(case):
    assert [line.rstrip() for line in run(case)[1]] == _lines(case)


@pytest.mark.parametrize("kind", KINDS)
def test_quadsplit_writes_irafs_parts(kind, folder):
    run(f"split_{kind}")
    _same(f"split_{kind}", folder, ["TRIMSEC"] if kind == "q1" else ())
    if kind == "q1":
        assert (GOLD["split_q1"]["images"]["q1o1.11.fits"]["cards"]["TRIMSEC"],
                fits.getheader(folder / "q1o1.11.fits")["TRIMSEC"]) == TRIM_OF_ONE


@pytest.mark.parametrize("case", [*(f"splitjoin_{k}" for k in KINDS), "split_real",
                                  "join_inplace", "join_backup"])
def test_quadjoin_puts_them_together_as_iraf(case, folder):
    run(case)
    _same(case, folder, ["TSEC11"] if case == "splitjoin_q1" else ())


SCALED = [c for c in [*(f"scale_{k}" for k in KINDS), "scale_neg", "scale_div"]
          if all(f"{c}/{n}" in PIXELS for n in GOLD[c]["images"]) and c != "scale_p2h"]


@pytest.mark.parametrize("case", SCALED)
def test_quadscale(case, folder):
    run(case)
    _same(case, folder)


def test_quadscale_takes_the_gain_by_the_amplifiers_name(folder):
    """IRAF takes them in order: of a chip read out by 11 and 21 the second gets gain12."""
    get_task("quadscale").run(input="p2ho1", output="out", gain11=1.1, gain21=1.5,
                              format="iraf")
    _same("scale_p2h", folder)


@pytest.mark.parametrize("kind", KINDS)
def test_gainmeasure(kind):
    said = get_task("gainmeasure").run(
        flat1=f"{kind}f1", flat2=f"{kind}f2", zero1=f"{kind}z1", zero2=f"{kind}z2",
        section=_moved(kind, "[6:30,5:25]")).stdout
    assert [line.rstrip() for line in said] == _lines(f"gain_{kind}")


def test_gainmeasure_without_a_gain():
    result, said = run("gain_indef")
    assert [line.rstrip() for line in said] == _lines("gain_indef")
    assert "no gain for amplifier" in str(result.warnings[0])
    assert [line.rstrip() for line in run("gain_nohead")[1]] != _lines("gain_indef")


def test_gainmeasure_without_a_section_takes_all_of_the_data():
    """IRAF's leaves out the first columns and lines, by the displacement."""
    rows = run("gain_all")[0].data["amplifiers"]
    assert [row["section"] for row in rows] == ["[3:34,1:30]", "[47:78,1:30]",
                                                "[3:34,31:60]", "[47:78,31:60]"]
    said = get_task("gainmeasure").run(flat1="q4hf1", flat2="q4hf2", zero1="q4hz1",
                                       zero2="q4hz2", section="[4:34,2:30]").stdout
    assert [line.rstrip() for line in said] == _lines("gain_all")


@pytest.mark.parametrize("case", [*(f"stat_{k}" for k in KINDS), "stat_trim", "stat_bias"])
def test_qstatistics(case):
    rows = run(case)[0].data["rows"]
    irafs = [line.split() for line in _lines(case) if line and not line.startswith("#")]
    assert len(rows) == len(irafs)
    for row, line in zip(rows, irafs, strict=True):
        image, npix, *values = row.values()
        assert [image.replace(".fits", ""), npix] == [line[0], int(line[1])]
        digits = 7 if case == "stat_bias" else 4
        assert [float(f"{v:.{digits}g}") for v in values] == [float(v) for v in line[2:]]


@pytest.mark.parametrize("case", ["hist_list", "hist_trim"])
def test_qhistogram_lists_irafs_bins(case):
    assert [line.rstrip() for line in run(case)[1]] == _lines(case)


@pytest.mark.parametrize("kind", KINDS)
def test_a_processed_image_still_knows_its_amplifiers(kind, folder):
    case = f"red_{kind}"
    said = run(case)[1]
    if kind == "p2h":
        get_task("quadscale").run(input="p2ho1", output="out", gain11=2, gain21=3,
                                  opperation="divide", format="iraf")
    _same(case, folder, BLANK, [n for n in GOLD[case]["images"] if f"{case}/{n}" in PIXELS])
    amps = len([line for line in said if " " in line])
    assert said[:amps] == _lines(case)[:amps]
    again = get_task("quadsections").run(images=[f"{kind}o1"], window="reflect",
                                         section="[3:9,4:12]" if kind == "q1" else
                                         _moved(kind, "[3:9,4:12]", 1)).stdout
    assert again == _lines(case)[amps:]


def test_a_part_that_is_missing_and_no_part_at_all(folder):
    get_task("quadsplit").run(input="q4ho1", logfile="")
    (folder / "q4ho1.22.fits").unlink()
    with pytest.raises(ValueError, match="do not make a whole"):
        get_task("quadjoin").run(input="q4ho1", output="out", logfile="")
    assert (folder / "q4ho1.11.fits").exists() and not (folder / "out.fits").exists()
    with pytest.raises(FileNotFoundError, match="no part of nothere"):
        get_task("quadjoin").run(input="nothere", output="out")


def test_quadjoin_does_not_write_over_the_original_unasked(folder):
    before = (folder / "q4ho1.fits").read_bytes()
    get_task("quadsplit").run(input="q4ho1", logfile="")
    with pytest.raises(FileExistsError, match="would write over it"):
        get_task("quadjoin").run(input="q4ho1", logfile="")
    assert (folder / "q4ho1.fits").read_bytes() == before
    get_task("quadjoin").run(input="q4ho1", backup="B", logfile="")
    assert (folder / "Bq4ho1.fits").read_bytes() == before


def test_quadsplit_and_a_part_already_there():
    get_task("quadsplit").run(input="q2ho1", logfile="")
    with pytest.raises(FileExistsError, match="already there"):
        get_task("quadsplit").run(input="q2ho1", clobber=False, logfile="")


def test_quadscale_by_zero_and_on_a_processed_quad(folder):
    with pytest.raises(ValueError, match="zero"):
        get_task("quadscale").run(input="q4ho1", output="out", gain11=0, opperation="divide")
    # IRAF's dies on every image with two rows of amplifiers
    assert "scale_q4h/out.fits" not in PIXELS
    get_task("quadscale").run(input="q4ho1", output="out", gain11=2, gain22=3)
    raw, out = fits.getdata("q4ho1.fits"), fits.getdata("out.fits")
    np.testing.assert_array_equal(out[:30, :40], raw[:30, :40] * np.float32(2))
    np.testing.assert_array_equal(out[:30, 40:], raw[:30, 40:])
    np.testing.assert_array_equal(out[30:, 40:], raw[30:, 40:] * np.float32(3))


def test_quadproc_margins_do_what_they_say():
    """IRAF has them among quadproc's parameters and its answer never reads them."""
    asked = dict(images=["q4o1"], window="trimsec")
    plain = get_task("quadsections").run(**asked).stdout
    other = get_task("quadsections").run(**asked, xtrim1=5).stdout
    assert plain[0] == "q4o1[4:34,3:30]" and other[0] == "q4o1[6:34,3:30]"


def test_mixing_a_processed_image_with_raw_ones_keeps_the_window():
    """IRAF gives the data of every image after a processed one, whatever was asked."""
    said = run("sec_mixed")[1]
    assert said[:4] == _lines("sec_mixed")[:4]
    assert said[4:] == get_task("quadsections").run(images=["q4z1"], window="trimsec").stdout
    assert said[4:] != _lines("sec_mixed")[4:]


def test_bad_pixels_are_replaced_in_a_frame_of_several_amplifiers(folder):
    """IRAF asks for the word single_readout in the file; harwood reads it as it is."""
    assert "cannot be used" in GOLD["fix_multi"]["out"]
    run("fix_multi")
    _, irafs = run("fix")[0], PIXELS["fix/q4ho1.fits"]
    assert fits.getdata(folder / "q4ho1.fits").shape == irafs.shape


def test_ccdproc_says_that_quadproc_is_for_several_amplifiers():
    with pytest.raises(ValueError, match="more than one amplifier"):
        get_task("ccdproc").run(input=["q4ho1"], output="out.fits", trim=True)
    result = get_task("ccdproc").run(input=["q4o1"], output="out.fits", trim=True)
    assert any("more than one amplifier" in str(w) for w in result.warnings)


def test_quadproc_plan_and_the_parts_steps():
    task = get_task("quadproc")
    params = task.Params(input=["q4ho1"], overscan=True, trim=True)
    plan = " ".join(f"{step.action} {step.detail}" for step in task.plan(params))
    assert "Quad-readout" in plan and "11 12 21 22" in plan
    steps = task.run(input=["q4ho1"], output="out.fits", overscan=True, trim=True).steps
    assert [s.action for s in steps if "overscan" in s.action and not s.skipped] == \
        ["11: overscan", "12: overscan", "21: overscan", "22: overscan"]


def test_qhistogram_draws_a_page(folder):
    result = get_task("qhistogram").run(image="q4ho1", plotfile="page")
    page = (folder / "page.svg").read_text(encoding="utf-8")
    assert result.outputs == [Path("page.svg")]
    for amp in ("11", "12", "21", "22"):
        assert f"Amp{amp}" in page
    get_task("qhistogram").run(image="q2o1", plotfile="box", plot_type="box", logy=False,
                               hist_type="cumulative")
    assert (folder / "box.svg").exists()


def test_uncertainty_and_quality_travel_with_the_parts(folder):
    get_task("quadproc").run(input=["q4ho1"], output="whole.fits", overscan=True, trim=True,
                             gain=1.5, readnoise=4)
    with fits.open("whole.fits", memmap=False) as hdus:
        names = [hdu.name for hdu in hdus]
        sci, var = hdus["SCI"].data, hdus["VAR"].data
    assert {"SCI", "VAR", "DQ"} <= set(names) and sci.shape == var.shape == (55, 60)
    get_task("quadsplit").run(input="whole.fits", output="p", logfile="")
    get_task("quadjoin").run(input="p", output="back.fits", logfile="")
    with fits.open("back.fits", memmap=False) as hdus:
        np.testing.assert_array_equal(hdus["VAR"].data, var)


def test_each_part_gets_the_uncertainty_of_its_own_amplifier(folder):
    """Arcon writes the gain and the read noise of each: GTGAIN11, GTRON11."""
    with fits.open("q4ho1.fits", mode="update") as hdus:
        for amp, gain in (("11", 1.0), ("12", 2.0), ("21", 3.0), ("22", 4.0)):
            hdus[0].header[f"GTGAIN{amp}"] = gain
            hdus[0].header[f"GTRON{amp}"] = 4.0
    result = get_task("quadproc").run(input=["q4ho1"], output="w.fits", overscan=True,
                                      trim=True)
    assert not result.warnings
    with fits.open("w.fits", memmap=False) as hdus:
        sci, var = hdus["SCI"].data, hdus["VAR"].data
    for y, x, gain in ((5, 5, 1.0), (5, 50, 2.0), (50, 5, 3.0), (50, 50, 4.0)):
        assert var[y, x] == pytest.approx(sci[y, x] / gain + (4 / gain) ** 2, rel=0.01)
