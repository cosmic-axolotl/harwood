"""doslit, against IRAF's own: tests/data/iraf_doslit holds a synthetic night (ds_inputs.py),
the cases (ds_cases.py) and what IRAF 2.18 made of them (run.py, doslit.json).

Extraction alone is IRAF's to single precision. In wavelength, IRAF inverts the dispersion
function to 0.0001 of a pixel, so the resampled pixels differ by about that times the slope of
the spectrum."""

import base64
import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import spectrum
from harwood.core.registry import get_task

DATA = Path(__file__).parent / "data" / "iraf_doslit"
GOLD = json.loads((DATA / "doslit.json").read_text(encoding="utf-8"))


def _module(name):
    spec = importlib.util.spec_from_file_location(name, DATA / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _module("ds_cases")


@pytest.fixture(scope="session")
def fresh(tmp_path_factory):
    folder = tmp_path_factory.mktemp("doslit")
    _module("ds_inputs").write(folder)
    return folder


@pytest.fixture
def night(fresh, tmp_path, monkeypatch):
    for path in fresh.glob("*.fits"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    (tmp_path / "table").write_text(CASES.TABLE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def doslit(**params):
    return get_task("doslit").run(**params)


def made(result):
    return result.steps[-1].measured["made"], result.steps[-1].measured["up to date"]


def pixels(entry):
    raw = np.frombuffer(zlib.decompress(base64.b64decode(entry["data"])), np.float32)
    return raw.reshape(entry["shape"])


@pytest.mark.parametrize("name", [n for n in CASES.CASES if n != "notimes"])
def test_as_iraf(night, name):
    gold = GOLD[name]
    for call in CASES.CASES[name]:
        doslit(**call)
    assert {p.name for p in night.glob("*.ms.fits")} == \
        {n for n in gold["images"] if n != "sens.fits"}
    assert sorted(p.name for p in (night / "database").glob("id*")) == gold["records"]
    waves = CASES.CASES[name][0].get("dispcor", True)
    for image, entry in gold["images"].items():
        theirs = pixels(entry)
        if image == "sens.fits":
            np.testing.assert_allclose(np.ravel(fits.getdata(image)), np.ravel(theirs),
                                       atol=2e-4)
            continue
        theirs = theirs.reshape(-1, theirs.shape[-1])[0]
        ours = spectrum.read(image)[0]
        scale = np.median(np.abs(theirs))
        if image.startswith("arc"):         # lines ten pixels wide on a low continuum
            scale = np.max(theirs)
        off = np.abs(ours.flux - theirs) / scale
        most, usual = (6e-4, 5e-5) if waves else (3e-6, 1e-6)
        if name == "variance":              # Marsh's fit, ill conditioned in IRAF's reals
            most, usual = 6e-3, 1e-3
        assert off.max() < most, (image, off.max(), off.argmax())
        assert np.median(off) < usual, (image, np.median(off))
        number, _, low, high = (entry["apnum"] or "1 1 36.99 42.99").split()
        assert ours.number == int(number)
        if entry["apnum"]:
            np.testing.assert_allclose([ours.centre + ours.low, ours.centre + ours.high],
                                   [float(low), float(high)],
                                   atol=0.011)
        if entry["cd"] and entry["log"] in (0, 1):
            wave = np.log10(ours.wavelength) if entry["log"] else ours.wavelength
            np.testing.assert_allclose(wave[[0, -1]], entry["crval"] + entry["cd"]
                                       * np.array([0, theirs.size - 1]),
                                       atol=1e-7 if entry["log"] else 1e-3)
        header = fits.getheader(image)
        if entry["airmass"]:
            assert header["AIRMASS"] == pytest.approx(entry["airmass"], abs=2e-6)
        for k, line in enumerate(entry["refspec"], 1):
            mine, theirs_ = header[f"DCLOG{k}"].split(), line.split()
            assert mine[:3] == theirs_[:3]
            np.testing.assert_allclose([float(w) for w in mine[3:]],
                                       [float(w) for w in theirs_[3:]], atol=2e-5)


def test_without_times(night):
    # IRAF stops in the middle, with only the arc made: "parameter not found (jd)".
    assert "jd" in " ".join(GOLD["notimes"]["err"])
    result = doslit(**CASES.CASES["notimes"][0])
    assert not (night / "plain.ms.fits").exists()
    assert any("plain" in w.message for w in result.warnings)


def test_the_frames_are_only_read(night, fresh):
    doslit(**CASES.FLUX)
    for path in fresh.glob("*.fits"):
        assert (night / path.name).read_bytes() == path.read_bytes()


def test_nothing_says_the_working_folder(night):
    import tempfile

    doslit(**CASES.FLUX)
    for path in [night / "std", *(night / "database").glob("*")]:
        assert tempfile.gettempdir() not in path.read_text(encoding="utf-8")
    history = "".join(map(str, fits.getheader("star1.ms.fits")["HISTORY"]))
    assert history.count("harwood.doslit") == 1
    assert history.endswith("extracted from star1.fits")


def test_done_again_only_when_something_changed(night):
    given = CASES.FLUX
    assert made(doslit(**given)) == (4, 0)
    before = {p.name: p.read_bytes() for p in night.glob("*.ms.fits")}
    assert made(doslit(**given)) == (0, 4)
    assert before == {p.name: p.read_bytes() for p in night.glob("*.ms.fits")}
    assert made(doslit(**given | {"fnu": True})) == (3, 1)          # the arc stays
    assert made(doslit(**given | {"b_order": 2})) == (4, 0)
    # A new exposure under the old name: that one is made again, and no other.
    with fits.open("star2.fits", mode="update") as hdul:
        hdul[0].data += 5
    assert made(doslit(**given | {"b_order": 2})) == (1, 3)
    # Apertures and lines changed by hand.
    path = night / "database" / "idarc1.ms"
    path.write_text(path.read_text(encoding="utf-8").replace("4713.14300000", "4713.24300000"),
                    encoding="utf-8")
    done = made(doslit(**given | {"b_order": 2}))
    assert done == (4, 0)
    assert "4713.24300000" in path.read_text(encoding="utf-8")
    assert made(doslit(**given | {"b_order": 2, "redo": True})) == (4, 0)
    assert "4713.24300000" not in path.read_text(encoding="utf-8")


def test_an_old_spectrum_is_not_taken_for_this_one(night):
    # IRAF finds star1.ms and goes on, though the width asked for is another.
    pixels = dict(objects="star1", dispcor=False)
    doslit(**pixels, width=6.0)
    first = spectrum.read("star1.ms.fits")[0].flux
    doslit(**pixels, width=6.0, lower=-6.0, upper=6.0, redo=True)
    assert spectrum.read("star1.ms.fits")[0].flux.sum() > first.sum()


@pytest.mark.parametrize(("params", "message"), [
    (dict(objects="star1"), "No reference arcs"),
    (dict(objects="arc1", arcs="arc2"), "No object spectra"),
    (dict(objects="star1", arcs="arc1"), "no approximate wavelength"),
    (dict(objects="star1", arcs="arc1", fluxcal=True), "No standard stars"),
    (dict(objects="star1", dispcor=False, extcor=True), "need wavelengths"),
    (dict(objects="nothere", arcs="arc1"), "not found"),
])
def test_refusals(night, params, message):
    with pytest.raises(Exception, match=message):
        doslit(**params)


def test_a_frame_of_another_kind_is_left_out(night):
    fits.setval("star2.fits", "IMAGETYP", value="flat")
    result = doslit(objects="star1,star2", dispcor=False)
    assert not (night / "star2.ms.fits").exists()
    assert any("IMAGETYP is flat" in w.message for w in result.warnings)
