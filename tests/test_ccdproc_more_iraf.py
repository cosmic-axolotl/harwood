"""ccdproc against IRAF 2.18, bit by bit: every kind of overscan, trim and fixpix, each
calibration and image type, illumination and fringe, readcor and scancor, and sections of the
chip with calibrations of other sections.

tests/data/iraf_ccdproc holds the sha256 of the images IRAF wrote and their cards (run.py,
ccdp_cases.py). IRAF processes in place; harwood's inputs are left alone.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import ccdsections, images
from harwood.core.registry import get_task
from harwood.tasks import ccdred

HERE = Path(__file__).parent / "data" / "iraf_ccdproc"
GOLD = json.loads((HERE / "ccdp.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE))
from ccdp_cases import CASES  # noqa: E402
from ccdp_collect import FLAGS, NUMBER, TEXT, digest  # noqa: E402
from ccdp_inputs import write  # noqa: E402


@pytest.fixture
def irafs_mean(monkeypatch):
    """IRAF divides the mean of a long scan by the other axis (scancor.x). harwood does not,
    and with IRAF's in its place everything else is IRAF's, bit by bit."""
    right = ccdsections.longscan

    def longscan(data, header, line_axis):
        out, _ = right(data, header, line_axis)
        real = ccdsections.REAL
        return out, float(real(ccdsections.asum(out.ravel())
                               / real(data.shape[0 if line_axis else 1])))

    monkeypatch.setattr(ccdsections, "longscan", longscan)


def arguments(params):
    out = {}
    for key, value in params.items():
        if value in ("yes", "no"):
            value = value == "yes"
        if key in ("biassec", "trimsec") and value == "image":
            continue
        out["bpm" if key == "fixfile" else key] = value
    return out


def run(case):
    image, params = CASES[case]
    return get_task("ccdproc").run(input=[image], output="result.fits", logfile="",
                                   **arguments(params))


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path)
    return tmp_path


@pytest.mark.parametrize("case", list(GOLD))
def test_ccdproc_writes_what_iraf_writes(work, irafs_mean, case):
    image, _ = CASES[case]
    before = (work / image).read_bytes()
    run(case)
    assert (work / image).read_bytes() == before, "the input is untouched"
    expected = GOLD[case]
    pixels = fits.getdata("result.fits", memmap=False)
    shape, sha = digest(pixels)
    assert shape == expected["shape"]
    if sys.platform == "win32" and sha != expected["sha"]:
        # The last bit of a fit is the math library's there: ccdp_pixels.npz has IRAF's
        # pixels (each image of it has the sum above).
        with np.load(HERE / "ccdp_pixels.npz") as theirs:
            np.testing.assert_allclose(pixels, theirs[case], rtol=1e-6)
    else:
        assert sha == expected["sha"]
    header = images.read_header("result.fits")
    assert [key for key in FLAGS if key in header] == expected["flags"]
    assert {key: header[key] for key in TEXT if key in header} == expected["text"]
    for key in NUMBER:
        assert header.get(key, 0.0) == pytest.approx(expected["number"].get(key, 0.0),
                                                     abs=1e-9), key


@pytest.mark.parametrize("case, flag", [("illum-noflag", "MKILLUM"),
                                        ("fringe-noflag", "MKFRINGE")])
def test_with_no_flag_the_correction_is_left_out_with_a_warning(work, case, flag):
    result = run(case)
    assert any(flag in str(warning) for warning in result.warnings)
    assert flag in GOLD[case]["error"]


def test_a_scanned_calibration_is_kept_beside_the_one_it_came_from(work):
    run("scan-short")
    assert Path("flat.3.fits").exists() and Path("zero.3.fits").exists()
    run("scan-long")
    assert fits.getdata("flat.1d.fits").shape == (1, 52)


def test_a_named_calibration_goes_through_the_same_steps_in_memory(work):
    """As ccdcheck and ccdproc do inside set_flat, without writing over the file."""
    before = Path("flat.fits").read_bytes()
    named = get_task("ccdproc").run(input=["obj.fits"], output="named.fits", overscan=True,
                                    trim=True, biassec="[53:60,1:40]", trimsec="[1:52,1:37]",
                                    flatcor=True, flat="flat.fits", logfile="")
    assert Path("flat.fits").read_bytes() == before
    assert any(step.action.startswith("flat flat.fits") for step in named.steps)
    done = get_task("ccdproc").run(input=["flat.fits"], output="doneflat.fits", overscan=True,
                                   trim=True, biassec="[53:60,1:40]", trimsec="[1:52,1:37]",
                                   logfile="")
    assert done.outputs
    again = get_task("ccdproc").run(input=["obj.fits"], output="again.fits", overscan=True,
                                    trim=True, biassec="[53:60,1:40]", trimsec="[1:52,1:37]",
                                    flatcor=True, flat="doneflat.fits", logfile="")
    assert again.outputs
    assert np.array_equal(fits.getdata("named.fits"), fits.getdata("again.fits"))


@pytest.mark.parametrize("given, match", [
    (dict(overscan=True, function="median", biassec="[53:60,*]", readaxis="column"),
     "not allowed with readaxis column"),
    (dict(overscan=True, biassec="[1:60,1:40]"), "given as full image"),
    (dict(overscan=True, biassec="[53:90,*]"), "error in the bias section"),
    (dict(trim=True, trimsec="[1:900,*]"), "error in the trim section"),
    (dict(zerocor=True, zero="sub2.fits", trim=True, trimsec="[1:52,1:37]"),
     "CCD section error"),
])
def test_what_it_cannot_do_it_says(work, given, match):
    with pytest.raises(Exception, match=match):
        get_task("ccdproc").run(input=["obj.fits"], output="result.fits", logfile="", **given)


# ------------------------------------------------------------------ the log

LOG = json.loads((HERE / "ccdp_log.json").read_text(encoding="utf-8"))
_DATE = __import__("re").compile(r"[A-Z][a-z]{2} [ \d]\d [ \d]\d:\d\d ")


@pytest.mark.parametrize("case", list(LOG))
def test_ccdproc_logs_and_marks_what_iraf_does(work, irafs_mean, case, capsys):
    """ccdred's logfile and verbose: each step's line, in IRAF's order -- a calibration
    processed on the way logged where IRAF processes it -- and the same text in the
    header's processing flags; the dates (cnvdate's) apart."""
    image, params = CASES[case]
    with __import__("contextlib").suppress(ValueError, RuntimeError):
        get_task("ccdproc").run(input=[image], output="result.fits", logfile="logfile",
                                verbose=True, **arguments(params))
    gold = LOG[case]
    mine = (work / "logfile").read_text(encoding="utf-8") if (work / "logfile").exists() \
        else ""
    # IRAF processed in place; harwood wrote result.fits, the name readcor logs under
    mine = mine.replace("result.fits: ", f"{image}: ")
    assert _DATE.sub("", mine).splitlines() == gold["logfile"]
    said = [line for line in _DATE.sub("", capsys.readouterr().err.replace(
        "result.fits: ", f"{image}: ")).splitlines() if ": " in line]
    assert said == [line for line in gold["verbose"] if line in gold["logfile"]]
    if (work / "result.fits").exists():
        header = fits.getheader(work / "result.fits")
        flags = {key: _DATE.sub("", str(header[key])) for key in gold["flags"]
                 if key in header}
        assert flags == gold["flags"]


@pytest.mark.parametrize("case, name", [("scan-long", "flat"), ("scan-long-col", "cflat")])
def test_the_long_scan_has_its_own_mean(work, case, name):
    run(case)
    line, header = images.read(images.parse(f"{name}.1d.fits"))
    assert header["CCDMEAN"] == pytest.approx(float(line.mean(dtype=float)), rel=1e-6)


@pytest.mark.parametrize("case", ["scan-long-col", "scan-short", "scan-long"])
def test_a_second_that_goes_by_while_it_writes_changes_nothing(work, monkeypatch, case):
    """CCDMEANT and the file's date are whole seconds: with the clock turning over between
    the two, the mean was taken again, by other sums."""
    import os
    import time

    from harwood.core import mef

    run(case)
    first = fits.getdata("result.fits", memmap=False).copy()
    for made in [*Path().glob("*.1d.fits"), *Path().glob("*.3.fits"), Path("result.fits")]:
        made.unlink()
    save = mef.save

    def late(path, *args, **kwargs):
        out = save(path, *args, **kwargs)
        os.utime(path, (time.time() + 5, time.time() + 5))
        return out

    monkeypatch.setattr(mef, "save", late)
    run(case)
    np.testing.assert_array_equal(fits.getdata("result.fits", memmap=False), first)
    for made in [*Path().glob("*.1d.fits"), *Path().glob("*.3.fits")]:
        assert ccdred._ccdmean_valid(fits.getheader(made), made)


def test_a_mean_that_came_with_the_input_stays_out_of_date(tmp_path):
    file = tmp_path / "a.fits"
    now = ccdred.iraf_clock(file.write_bytes(b"") or file.stat().st_mtime)
    header = {"CCDMEAN": 3.0, "CCDMEANT": now - 100}
    ccdred._date_mean(file, header, now - 1)
    assert not ccdred._ccdmean_valid(header, file)
