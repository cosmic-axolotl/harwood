"""skysub and msresp1d against IRAF 2.18's.

tests/data/iraf_specred holds the frames (sp_inputs.py), the cases (sp_cases.py) and IRAF's
results (specred.json, from run.py)."""

from __future__ import annotations

import base64
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from harwood.core import spectrum
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_specred"
GOLD = json.loads((HERE / "specred.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE))
from sp_cases import CASES  # noqa: E402
from sp_inputs import spectra  # noqa: E402

DATE = re.compile(r"^[A-Z][a-z]{2} [ \d]\d [ \d]\d:\d\d: SCOMBINE$")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    spectra(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _gold(case, name="o.fits"):
    image = GOLD[case]["images"][name]
    return np.frombuffer(zlib.decompress(base64.b64decode(image["data"])),
                         np.float32).reshape(image["shape"])


def _run(case, **changes):
    task, params = CASES[case]
    params = {**params, **changes}
    if task == "msresp1d":
        # IRAF takes flat.ms when it is there; harwood, the spectra it is given.
        for key in ("flat", "throughput"):
            if params[key] in ("flat", "sky"):
                params[key] += ".ms"
        params["apreference"] = "flat.ms"
    return get_task(task).run(**params)


def _same(case, name="o.fits", mine=None):
    theirs = _gold(case, name)
    theirs = theirs if theirs.ndim > 1 else theirs[None]
    apertures = spectrum.read(mine or name)
    assert [[str(a.number), str(a.number if a.beam is None else a.beam)] for a in apertures] \
        == (GOLD[case]["images"][name]["aps"]
            or [s[:2] for s in GOLD[case]["images"][name]["specs"]])
    ours = np.array([a.flux for a in apertures], np.float32)
    np.testing.assert_array_equal(ours, theirs if theirs.ndim == 2 else theirs[0])
    return apertures


SKY = [c for c in CASES if c.startswith("sk_")
       and c not in ("sk_none", "sk_none_place", "sk_short")]


@pytest.mark.parametrize("case", SKY)
def test_skysub_as_iraf(folder, case):
    _run(case)
    for name in GOLD[case]["images"]:
        _same(case, name)
    assert {p.name for p in folder.glob("sky*.fits")} - {"sky.fits", "sky.ms.fits"} == \
        {n for n in GOLD[case]["images"] if n.startswith("sky")}


def test_the_log_is_irafs(folder):
    _run("sk_log")
    ours, theirs = ([line for line in lines if not DATE.match(line)] for lines in (
        Path("log.txt").read_text(encoding="utf-8").splitlines(), GOLD["sk_log"]["log"]))
    assert ours == theirs


MS = [c for c in CASES if c.startswith("ms_") and GOLD[c]["images"] and c != "ms_few"]


@pytest.mark.parametrize("case", MS)
def test_msresp1d_as_iraf(folder, case):
    result = _run(case)
    apertures = spectrum.read("r.fits")
    ours = np.array([a.flux for a in apertures], np.float32)
    np.testing.assert_array_equal(ours, _gold(case, "r.fits"))
    at = GOLD[case]["log"].index("Average aperture response:") + 1
    theirs = [line.split()[1] for line in GOLD[case]["log"][at:]]
    assert [line.split()[1] for line in result.data["text"][-8:]] == theirs


# --------------------------------------------------------- extracted from the frames

@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("mx_")])
def test_msresp1d_extracts_as_iraf(folder, case):
    from sp_cases import APALL

    for path in folder.glob("*.ms.fits"):
        path.unlink()
    get_task("apall").run(input="flat.fits", **APALL)
    get_task("msresp1d").run(**CASES[case][1])
    ours = np.array([a.flux for a in spectrum.read("r.fits")], np.float32)
    # The traces are fitted in double here and in real there: the edge pixels' fractions.
    np.testing.assert_allclose(ours, _gold(case, "r.fits"), rtol=2e-6)


# --------------------------------------------------------- what IRAF gets wrong, or lacks

@pytest.mark.parametrize("output", ["", "o"])
def test_no_sky_leaves_the_input_alone(folder, output):
    """IRAF empties the input when it is the output too, and goes on."""
    assert GOLD["sk_none_place"]["images"]["obj.fits"]["shape"] == []
    before = Path("obj.fits").read_bytes()
    with pytest.raises(ValueError, match="no sky spectra"):
        get_task("skysub").run(input="obj", output=output, skyaps="20")
    assert Path("obj.fits").read_bytes() == before
    assert not Path("o.fits").exists() and not Path("skyo.fits").exists()


def test_one_output_for_each_input(folder):
    """IRAF writes the second over its input."""
    assert "obj2.fits" in GOLD["sk_short"]["images"]
    with pytest.raises(ValueError, match="2 inputs and 1 outputs"):
        _run("sk_short")


def test_the_background_band_gains_the_sky(folder):
    before = spectrum.read("four.fits")
    _run("sk_four")
    after, theirs = spectrum.read("o.fits"), _gold("sk_four")
    sky = spectrum.read("skyo.fits")[0].flux
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        np.testing.assert_array_equal(new.raw.astype(np.float32), theirs[1, i])
        np.testing.assert_allclose(new.sky, old.sky + sky, rtol=1e-6)
        np.testing.assert_allclose(theirs[2, i], old.sky - sky, rtol=1e-6)
        np.testing.assert_array_equal(new.error, old.error)


def test_the_sky_is_not_written_over_an_input(folder):
    Path("obj.fits").rename("skyo.fits")
    before = Path("skyo.fits").read_bytes()
    with pytest.raises(ValueError, match="written over"):
        get_task("skysub").run(input="skyo", output="o", skyaps="2,5,8")
    assert Path("skyo.fits").read_bytes() == before


def test_a_star_in_a_sky_fibre_is_taken_away_by_hand(folder):
    """d on the third spectrum, the one with a star: the sky is that of 2 and 5."""
    values = spectrum.read("obj.fits")[7]
    Path("keys").write_text(f"4200. {np.median(values.flux[95:105])} 1 d\n4200. 0. 1 q\n",
                            encoding="utf-8")
    get_task("skysub").run(input="obj", output="a", skyaps="2,5,8", skyedit=True,
                           gcommands="keys")
    get_task("skysub").run(input="obj", output="b", skyaps="2,5")
    np.testing.assert_array_equal(spectrum.read("skya.fits")[0].flux,
                                  spectrum.read("skyb.fits")[0].flux)


def test_apertures_without_a_throughput_are_named(folder):
    warned = [str(w) for w in _run("ms_some").warnings]
    assert any("2, 4, 5, 6, 7, 8" in w and "1 was used" in w for w in warned)


def test_flat_and_sky_with_other_apertures(folder):
    """IRAF gives fibre 1 the level of fibre 3, and the last three that of fibre 5."""
    level = _gold("ms_few", "r.fits").mean(axis=1) / _gold("ms_flat", "r.fits").mean(axis=1)
    flat, few = ({a.number: a.flux for a in spectrum.read(f"{n}.ms.fits")}
                 for n in ("flat", "few"))
    true = {n: (few[n] / flat[n]).mean() for n in few}
    assert level[0] / level[2] == pytest.approx(true[3] / true[5], rel=1e-3)
    with pytest.raises(ValueError, match="same apertures: 1, 2, 6, 7, 8"):
        get_task("msresp1d").run(flat="flat.ms", throughput="few.ms", response="r")


@pytest.mark.parametrize("case, said", [("ms_nothing", "No flat field"),
                                        ("ms_missing", "nope not found")])
def test_msresp1d_refuses_what_iraf_does(folder, case, said):
    assert not GOLD[case]["images"]
    with pytest.raises((ValueError, FileNotFoundError), match=said):
        _run(case)


def test_the_response_is_not_written_over_the_flat(folder):
    with pytest.raises(ValueError, match="Bad response image name"):
        get_task("msresp1d").run(flat="flat.ms", response="flat.ms.fits")
