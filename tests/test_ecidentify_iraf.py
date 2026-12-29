"""ecidentify, ecreidentify, and dispcor with their solutions, against IRAF 2.18.

tests/data/iraf_ecidentify holds whole sessions IRAF's ecidentify ran on a ten order
thorium arc, keys from a file: lines marked in three orders and the rest found from the
list, the orders counted the other way, every key and colon command, those of the fit, two
images one after the other. What they print and the records they write must be IRAF's: the
features one by one, the order offset, the surface. Then ecreidentify with a shift given,
none, and one to be found, and dispcor of the other arc with one solution and with two.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import ecidentify, spectrum
from harwood.core.registry import get_task

DATA = Path(__file__).parent / "data" / "iraf_ecidentify"
GOLD = json.loads((DATA / "gold.json").read_text(encoding="utf-8"))
_spec = importlib.util.spec_from_file_location("ec_cases", DATA / "ec_cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
CASES = _cases.cases()
LIST = Path(__file__).parent / "data" / "iraf_ecidentify" / "thorium.dat"


@pytest.fixture
def night(tmp_path, monkeypatch):
    """The arcs as harwood keeps them, and where they are the working directory."""
    monkeypatch.chdir(tmp_path)
    with np.load(DATA / "arcs.npz") as stored:
        arcs = {name: stored[name] for name in ("arc1", "arc2")}
        world = stored["world"]
    arcs["arcr"], arcs["arcw"] = arcs["arc1"][::-1], arcs["arc1"]
    pixel = np.arange(1.0, 513.0)
    for name, data in arcs.items():
        spectrum.write(tmp_path / f"{name}.fits", [
            spectrum.Aperture(number=i, pixel=pixel, flux=row.astype(float), beam=i,
                              centre=i * 10 + 2.5, low=-2.5, high=2.5,
                              wavelength=world[i - 1][0] + world[i - 1][1] * (pixel - 1)
                              if name == "arcw" else None)
            for i, row in enumerate(data, 1)])
    (tmp_path / "thorium.dat").write_bytes(LIST.read_bytes())
    return tmp_path


def _run(name, folder):
    images, options, (cursor, answers) = CASES[name]
    (folder / "cur").write_text(cursor, encoding="utf-8")
    (folder / "ans").write_text(answers, encoding="utf-8")
    names = {"lowreject": "low_reject", "highreject": "high_reject"}
    task = get_task("ecidentify")
    return task.execute(task.Params(
        images=images, coordlist="thorium.dat", gcommands="cur", answers="ans",
        **{names.get(k, k): v for k, v in options.items()}))


def _words(text):
    """The text's words, numbers as numbers."""
    text = re.sub(r"(?m)^(\w{3} \d\d:\d\d:\d\d \d\d-\w{3}-\d{4}|IRAF|harwood)$", "", text)
    # %5f runs one number into the next words
    out = []
    for word in re.split(r"[\s=,():]+", text.replace("\a", " ")):
        try:
            out.append(float(word))
        except ValueError:
            out.append(word)
    return [w for w in out if w != ""]


def _same_text(ours, theirs, rel=2e-7, small=6e-3):
    a, b = _words(ours), _words(theirs)
    for i, (p, q) in enumerate(zip(a, b, strict=False)):
        where = f"word {i}: ...{a[max(0, i - 6):i + 3]} != {b[max(0, i - 6):i + 3]}"
        if isinstance(p, float) and isinstance(q, float):
            assert p == pytest.approx(q, rel=rel, abs=small if abs(q) < 1 else 0.0101), where
        else:
            assert p == q, where
    assert len(a) == len(b), (a[-8:], b[-8:])


def _record(text, folder, name):
    path = folder / "theirs" / "database" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return ecidentify.read_record(name[2:], folder / "theirs")


def _same_record(ours, theirs, fit=1e-6):
    assert [(f.ap, f.order, f.used, f.ftype) for f in ours.features] == \
        [(f.ap, f.order, f.used, f.ftype) for f in theirs.features]
    for a, b in zip(ours.features, theirs.features, strict=True):
        assert a.pix == pytest.approx(b.pix, abs=0.00501)
        assert a.fit == pytest.approx(b.fit, rel=2e-9, abs=fit)
        assert a.user == (None if b.user is None else pytest.approx(b.user, rel=1e-9))
        assert a.fwidth == b.fwidth
    e, i = ours.ecf, theirs.ecf
    if i.surface is None:
        assert e.surface is None
        return
    assert (e.function, e.xorder, e.yorder, e.slope, e.offset, e.niterate) == \
        (i.function, i.xorder, i.yorder, i.slope, i.offset, i.niterate)
    assert e.shift == pytest.approx(i.shift, rel=1e-5, abs=1e-6)
    p, q = e.surface, i.surface
    assert (p.xmin, p.xmax, p.ymin, p.ymax) == (q.xmin, q.xmax, q.ymin, q.ymax)
    # of a function of half a million: 1e-4 is 1e-6 Angstroms
    np.testing.assert_allclose(p.coeff, q.coeff, rtol=0, atol=2e-4)


@pytest.mark.parametrize("name", list(CASES))
def test_a_session_is_irafs(name, night):
    result = _run(name, night)
    gold = GOLD[name]
    # harwood names the folder database/ is in, IRAF database/ itself
    ours = re.sub(r"(?m)^database \.$", "database database", result.data["stdout"])
    _same_text(ours, gold["out"])
    _same_text(result.data["stderr"], gold["err"].replace(
        "Cannot open file (database/ecarc1)", "Entry not found"))
    for file, text in gold["records"].items():
        # `colon` reads its record back, and IRAF's has lost all but two decimals of the
        # pixel: 0.005 of one is 0.0004 Angstroms
        _same_record(ecidentify.read_record(file[2:], night), _record(text, night, file),
                     4e-4 if name == "colon" else 1e-6)
    written = {p.name for p in (night / "database").glob("ec*")} \
        if (night / "database").exists() else set()
    assert written == set(gold["records"])


def _reidentified(name, night):
    options = dict(_cases.REID[name])
    _run("good", night)
    task = get_task("ecreidentify")
    if "shift" in options:
        options["shift"] = str(options["shift"])
    return task.execute(task.Params(images=options.pop("images"), reference="arc1", **options))


@pytest.mark.parametrize("name", list(_cases.REID))
def test_a_reidentified_arc_is_irafs(name, night):
    result = _reidentified(name, night)
    gold = GOLD[f"re-{name}"]
    ours = [line for line in result.data["text"] if "/" in line]
    theirs = [line for line in gold["out"].splitlines() if re.search(r"\d/\d", line)]
    if name == "norefit":
        # The arc on itself: IRAF's shift is what its record's two decimals of a pixel
        # lose, and harwood's, with seven, is the centring's own.
        own, iraf = ours.pop().split(), theirs.pop().split()
        assert own[:3] == iraf[:3]
        assert abs(float(own[3])) < abs(float(iraf[3])) < 0.001
    # %.3g of means: a digit of the last place
    _same_text("\n".join(ours), "\n".join(theirs), rel=0.006, small=2e-3)
    for file, text in gold["records"].items():
        if file[2:] in _cases.REID[name]["images"].split(","):
            _same_record(ecidentify.read_record(file[2:], night),
                         _record(text, night, file))


def test_too_few_lines_found_is_said(night):
    """IRAF writes the solution of ten lines out of 91 and says nothing."""
    result = _reidentified("strict", night)
    assert any("lines were found" in str(w) for w in result.warnings)
    assert not _reidentified("indef", night).warnings


@pytest.mark.parametrize("name", list(_cases.DISP))
def test_dispcor_with_an_echelle_solution_is_irafs(name, night):
    refs, options = _cases.DISP[name]
    for file in ("ecarc1", "ecarc2"):
        _record(GOLD["re-given"]["records"].get(file) or GOLD["good"]["records"][file],
                night, file)
    with fits.open(night / "arc2.fits", mode="update", memmap=False) as hdus:
        for i, ref in enumerate(refs.split(";"), 1):
            hdus[0].header[f"REFSPEC{i}"] = ref
    task = get_task("dispcor")
    result = task.execute(task.Params(input="arc2.fits", output="out.fits",
                                      database=night / "theirs", check=False, **options))
    gold = GOLD[f"dc-{name}"]
    first = 0
    if name == "pair":
        # dc_gec writes the second solution against the last coefficient of the first, with
        # no space: 7.33986707939359E-4 and 0.75 are read back as 7.3E-40 and .75, and the
        # coefficient is lost. Only an aperture whose last one is that small has it.
        first = 1
        curve = ecidentify.read_record("arc1", night / "theirs").multispec(1).extra["curve"]
        assert 0 < curve[-1] < 1e-3
        ours = spectrum.read(night / "out.fits")[0].wavelength[0]
        # at the first pixel the cubic is -1, its weight 0.25
        assert float(gold["wcs"][0].split()[3]) - ours == pytest.approx(
            0.25 * curve[-1], rel=1e-6)
    _same_text("\n".join(result.data["text"]), gold["out"], rel=2e-6)
    theirs = np.frombuffer(zlib.decompress(base64.b85decode(gold["data"])), "<f4")
    theirs = theirs.reshape(gold["shape"])
    for a, row, wcs in list(zip(spectrum.read(night / "out.fits"), theirs, gold["wcs"],
                                strict=True))[first:]:
        number, beam, _, w1, dw, npts = wcs.split()[:6]
        assert (a.number, a.beam if a.beam is not None else a.number) == \
            (int(number), int(beam))
        assert len(a.flux) == int(npts)
        wave = np.log10(a.wavelength) if options.get("log") else a.wavelength
        assert wave[0] == pytest.approx(float(w1), rel=1e-9)
        assert (wave[-1] - wave[0]) / (len(wave) - 1) == pytest.approx(float(dw), rel=1e-7)
        np.testing.assert_allclose(a.flux, row[:len(a.flux)], rtol=2e-5, atol=0.05)
