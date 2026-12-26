"""irlincor, bscale, imtranspose, flatten, irmosaic and mosproc against IRAF 2.18's: the type,
the pixels and the world system of what they write, what they print and their text files.

tests/data/iraf_irred holds the images (ir_inputs.py), the cases (ir_cases.py) and IRAF's
answers (run.py -> irred.json). What differs on purpose is in the tests below, each by name.
"""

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

from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_irred"
GOLD = json.loads((HERE / "irred.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"irred_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("ir_cases").CASES
stored = _load("run").stored
WHEN = re.compile(r"\w{3} \d\d:\d\d:\d\d \d\d-\w{3}-\d{4}")
KINDS = {"s": "short", "r": "real"}
#: What IRAF refuses, or cannot do.
REFUSED = {"lin_count": "do not match", "bs_bad": "Invalid `bzero' parameter",
           "mo_count": "not equal to nxsub", "tr_spec": "nothing to transpose"}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    _load("ir_inputs").write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case: str, **more):
    task, params = CASES[case]
    params = {**params, **more}
    for ours_not in ("len_blk", "keeplog"):
        params.pop(ours_not, None)
    if "opixtype" in params:
        params["pixtype"] = KINDS[params.pop("opixtype")]
    if task == "flatten":
        params["output"] = params["images"]             # IRAF writes over them
        if params["output"].count(",") == 0:
            params["output"] += ".fits"
    return get_task(task).run(**params)


def _pixels(image: dict) -> np.ndarray:
    kind = {16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}[image["bitpix"]]
    return np.frombuffer(zlib.decompress(base64.b64decode(image["data"])),
                         kind).reshape(image["shape"])


@pytest.mark.parametrize("case", [c for c in CASES if c not in REFUSED and c != "ms_asis"])
def test_it_writes_what_iraf_writes(folder, case):
    result = _run(case)
    gold = GOLD[case]
    for name, wanted in gold["images"].items():
        got, theirs = stored(folder / name), _pixels(wanted)
        assert (got["bitpix"], got["bzero"]) == (wanted["bitpix"], wanted["bzero"]), name
        ours = got["data"]
        if case == "tr_cube":           # IRAF turns the first plane and leaves the rest at 0
            assert not theirs[1:].any() and ours[1:].any()
            ours, theirs = ours[:1], theirs[:1]
        if case == "mo_big":            # IRAF leaves the last line unwritten
            assert not theirs[-1].any() and (ours[-1] == 9).all()
            ours, theirs = ours[:-1], theirs[:-1]
        np.testing.assert_array_equal(ours, theirs, err_msg=name)
        if case.startswith("tr_"):
            head = got["header"]
            for key, value in wanted["header"].items():
                if case in ("tr_plane", "tr_sec") and key not in head:
                    continue            # images.read leaves out what is its default
                assert head[key] == (pytest.approx(value, rel=1e-14, abs=1e-15)
                                     if isinstance(value, float) else value), key
    if case.startswith("bs_"):
        assert result.data.get("text", []) == gold["out"]
    for name, lines in gold["files"].items():
        ours = (folder / name).read_text(encoding="utf-8").splitlines()
        assert [WHEN.sub("", x) for x in ours] == [WHEN.sub("", x) for x in lines]


@pytest.mark.parametrize("case", list(REFUSED))
def test_what_iraf_refuses_is_refused_with_a_reason(folder, case):
    assert not GOLD[case]["images"]
    with pytest.raises(ValueError, match=REFUSED[case]):
        _run(case)
    assert not (folder / "o.fits").exists()


# ------------------------------------------------------------------- what is not IRAF's

def _with_errors(folder, name="m"):
    """r with a variance of 4, a bad pixel at x=3, y=2."""
    from astropy.io import fits

    from harwood.core import mef

    data, header = fits.getdata(folder / "r.fits", header=True)
    quality = np.zeros(data.shape, np.int16)
    quality[1, 2] = 1
    mef.save(folder / f"{name}.fits", data, header, np.full(data.shape, 4.0), quality)
    return data


def _planes(path):
    from harwood.core import mef

    data, _, var, quality = mef.load(path)
    return data, var, quality


def test_the_uncertainty_and_the_dq_go_along(folder):
    data = _with_errors(folder)
    get_task("bscale").run(input="m", output="b", bzero="100", bscale="2")
    _, var, quality = _planes("b.fits")
    assert (var == 1).all() and quality[1, 2] == 1 and np.count_nonzero(quality) == 1

    get_task("imtranspose").run(input="m", output="t")
    out, var, quality = _planes("t.fits")
    assert var.shape == out.shape == data.T.shape and quality[2, 1] == 1

    get_task("irlincor").run(input="m", output="l", coeff1=2.0)
    assert (_planes("l.fits")[1] == 16).all()

    get_task("flatten").run(images="m", flatfield="flat", output="f.fits")
    out, var, quality = _planes("f.fits")
    assert var is None, "the flat's own uncertainty is not known"
    assert out[0, 0] == 0 and quality[0, 0] != 0, "the flat is 0 there"

    get_task("irmosaic").run(input="m,m,m", output="o", database="db", nxsub=2, nysub=2,
                             null_input="2")
    out, var, quality = _planes("o.fits")
    assert (var[:24, :30] == 4).all() and (quality[:24, 30:] != 0).all()
    assert quality[1, 2] == 1 and np.count_nonzero(quality[:24, :30]) == 1


def test_a_backward_section_measures_what_the_forward_one_does(folder):
    from harwood.core import bscale

    data = stored(folder / "r.fits")["data"].astype(np.float32)
    assert bscale.statistics(data, "[-*,20:3:2]") == bscale.statistics(data, "[*,3:20:2]")
    tiny = data[:4, :5]
    assert bscale.sample(tiny, "", 10).size == 20, "an axis shorter than the step, whole"
    for wrong in ("[0:5,*]", "[1:31,*]", "[a,*]", "[*,*,*]", "4:5", "[1:9:0,*]"):
        with pytest.raises(ValueError, match="section"):
            bscale.section(wrong, [30, 24], 10)


def test_frames_of_other_exposures_are_warned_about(folder):
    result = get_task("mosproc").run(input="n1,n2,n3,n4", output="o", nxsub=2, nysub=2)
    assert any("different exposure times" in w.message for w in result.warnings)
    result = get_task("mosproc").run(input="n1,n2,n3,n5", output="o", nxsub=2, nysub=2)
    assert not result.warnings


def test_what_would_go_wrong_in_silence_is_refused(folder):
    with pytest.raises(ValueError, match="the first frame 30 x 24"):
        get_task("irmosaic").run(input="n1,cube[*,*,1]", output="o", database="db", nxsub=2,
                                 nysub=1)
    with pytest.raises(ValueError, match="leaves no frame"):
        get_task("mosproc").run(input="n1,n2", output="o", nxsub=2, nysub=1, exclude="1-2")
    with pytest.raises(ValueError, match="scale is 0"):
        get_task("bscale").run(input="r", output="o", bscale="0")
    with pytest.raises(ValueError, match="cannot overlap"):
        get_task("irmosaic").run(input="n1,n2", output="o", database="db", nxsub=2, nysub=1,
                                 nxoverlap=30)
    assert not (folder / "o.fits").exists() and not (folder / "db").exists()


def test_fractions_lost_in_whole_numbers_are_said(folder):
    result = get_task("bscale").run(input="n1", output="o", bscale="mode")
    assert any("fractions are lost" in w.message for w in result.warnings)


def test_a_quarter_turn(folder):
    """[*,-*] counterclockwise: what was at the right is on top (y grows upwards)."""
    get_task("imtranspose").run(input="r[*,-*]", output="o")
    before, after = stored(folder / "r.fits")["data"], stored(folder / "o.fits")["data"]
    np.testing.assert_array_equal(after[::-1], np.rot90(before[::-1]))


def test_all_run_from_the_command_line(folder):
    from click.testing import CliRunner

    from harwood.cli.main import app

    for words in ("irlincor n1.fits o1.fits --coeff1 1.01 --coeff2 -0.13",
                  "bscale r.fits o2.fits --bscale mode",
                  "imtranspose r.fits o3.fits",
                  "flatten n1.fits flat.fits --output o4.fits --minflat 0.05",
                  "irmosaic n1.fits,n2.fits o5.fits o5.db 2 1",
                  "mosproc n1.fits,n2.fits,n3.fits o6.fits 3 1 --no-delete"):
        done = CliRunner().invoke(app, words.split())
        assert done.exit_code == 0, done.output
    assert all((folder / f"o{k}.fits").exists() for k in range(1, 7))
    assert (folder / "o6.sky.fits").exists() and (folder / "o6.norm.fits").exists()
    assert (folder / "dbo6").exists() and (folder / "n2.red.fits").exists()
