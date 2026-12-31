"""doecslit, dofoe and apscatter against IRAF 2.18's: the frames in, the spectra out. The
cases are in tests/data/iraf_echelle (run.py says how they were made)."""

import base64
import importlib.util
import json
import zlib
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import ecidentify, spectrum
from harwood.core.registry import get_task
from harwood.tasks import doechelle

HERE = Path(__file__).parent / "data" / "iraf_echelle"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases = _load("el_cases")


@cache
def gold():
    return json.loads((HERE / "echelle.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    folder = tmp_path_factory.mktemp("echelle")
    _load("el_inputs").write(folder)
    return folder


@pytest.fixture
def night(frames, tmp_path, monkeypatch):
    for path in frames.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(task, monkeypatch=None, **case):
    """The task, with ecidentify's keys from the gold's file instead of a window."""
    if monkeypatch is not None:
        cursor, answers = cases.keys(case)
        Path("q").write_text(cursor, encoding="utf-8")
        Path("a").write_text(answers, encoding="utf-8")
        marking = doechelle._Orders.marking
        # IRAF counts the lines the fit rejected in a shift
        monkeypatch.setattr(ecidentify, "_trusted", lambda feature: True)
        monkeypatch.setattr(doechelle._Orders, "marking", lambda self, work: marking(
            self, work) | dict(gcommands="q", answers="a"))
        monkeypatch.setattr(doechelle._Orders, "identify", _marked)
    return get_task(task).run(**{"coordlist": str(HERE / "thorium.dat")} | case)


def _marked(self, work):
    self.task("ecidentify", **self.marking(work))


def theirs(case, name):
    """IRAF's spectra by aperture: (beam, w1, dw, flux)."""
    image = gold()[case]["images"][name]
    data = np.frombuffer(zlib.decompress(base64.b64decode(image["data"])), np.float32)
    data = data.reshape(image["shape"])
    data = data[0] if data.ndim == 3 else data.reshape(-1, data.shape[-1])
    if image["specs"]:
        return {int(s[0]): (int(s[1]), int(s[2]), float(s[3]), float(s[4]), flux)
                for s, flux in zip(image["specs"], data, strict=True)}
    aps = image["aps"] or [["1", "1"]]
    return {int(ap[0]): (int(ap[1]), -1, 0.0, 0.0, flux)
            for ap, flux in zip(aps, data, strict=True)}


def _shifts_of_the_second_arc_fibre(monkeypatch):
    """dc_gec adds REFSHFT2's shift to the first arc's (aaddd of pshift1, dcio.x), where the
    second's was meant: with it so, the rest can be compared."""
    from harwood.tasks import onedspec

    right = onedspec._refshift

    def irafs(header, keyword, *args):
        if keyword == "REFSHFT2" and header.get("REFSHFT1"):
            right(header, keyword, *args)
            return lambda record: 0.0
        shift = right(header, keyword, *args)
        if keyword != "REFSHFT1" or not header.get("REFSHFT2"):
            return shift
        ref, records, params, cache, _, spec = args
        second = right(header, "REFSHFT2", ref, records, params, cache, [], spec)
        return lambda record: shift(record) + second(record)

    monkeypatch.setattr(onedspec, "_refshift", irafs)


def compare(case):
    """Fluxes and wavelengths, to what single precision leaves: IRAF puts the spectra at the
    first arc's wavelengths as read from its header in it, 0.0005 Angstroms or 0.007 pixels.
    That shows most in the pixels at the ends, which are partly outside."""
    seen = 0
    for name in gold()[case]["images"]:
        if name.startswith("sens") or name in ("arc2.ec.fits", "farc2.ec.fits"):
            continue        # the sensitivity shows in the spectra; the second arc is not kept
        mine = {a.number: a for a in spectrum.read(name)}
        wanted = theirs(case, name)
        assert list(mine) == list(wanted), name
        level = np.median([np.median(np.abs(w[-1])) for w in wanted.values()])
        top = max(np.abs(w[-1]).max() for w in wanted.values())
        for number, (beam, dtype, w1, dw, flux) in wanted.items():
            order = mine[number]
            assert (order.beam if order.beam is not None else number) == beam, (name, number)
            if dtype in (0, 1):
                wave = np.log10(order.wavelength) if dtype == 1 else order.wavelength
                assert wave[0] == pytest.approx(w1, rel=6e-8), (name, number)
                assert np.diff(wave).mean() == pytest.approx(dw, rel=5e-5)
            off = np.abs(order.flux - flux)
            if "arc" in name:
                assert off.max() < 2e-4 * top, (name, number)
            else:
                assert off[1:-1].max() < 5e-3 * level, (name, number)
                assert off.max() < 0.02 * level, (name, number)
        seen += 1
    assert seen >= 2


@pytest.mark.parametrize("case", list(cases.DOECSLIT))
def test_a_slit_night_is_irafs(night, monkeypatch, case):
    run("doecslit", monkeypatch, **cases.DOECSLIT[case])
    compare(f"doecslit-{case}")


@pytest.mark.parametrize("case", list(cases.DOFOE))
def test_a_fibre_night_is_irafs(night, monkeypatch, case):
    _shifts_of_the_second_arc_fibre(monkeypatch)
    run("dofoe", monkeypatch, **cases.DOFOE[case])
    compare(f"dofoe-{case}")


def _iraf_reuses_the_positions(frame, options):
    """Without smoothing, ap_scatter tells ic_fit that the pixels between the apertures are
    new only when their number changes: where the orders moved a pixel and it did not, the
    values of this line are fitted at the positions of an earlier one. What that changes."""
    from harwood.core import apextract, database, icfit

    data = fits.getdata(f"{frame}.fits", memmap=False).astype(np.float32)
    apertures = [apextract.from_record(r, len(data)) for r in database.read(
        frame, ".", prefix="ap").extra["apertures"]]
    spec = icfit.FitSpec(**{"function": "spline3", "order": 1, "low_reject": 5.0,
                            "high_reject": 2.0, "niterate": 5} | {
        k[:-1]: v for k, v in options.items() if k[-1] == "1"})
    x = np.arange(1.0, data.shape[1] + 1)
    change, held = np.zeros(data.shape), np.empty(0)
    for i, row in enumerate(data):
        free = apextract.between(apertures, i + 1, x.size, options.get("buffer", 1.0))
        if free.sum() != held.size:
            held = x[free]
        ends = (1.0, float(x.size))
        change[i] = icfit.fit(held, row[free], spec, xrange=ends)(x) \
            - icfit.fit(x[free], row[free], spec, xrange=ends)(x)
    return change


@pytest.mark.parametrize("case", list(cases.SCATTER))
def test_the_scattered_light_is_irafs(night, case):
    frame, options = cases.SCATTER[case]
    get_task("apscatter").run(input=f"{frame}.fits", output="clean.fits",
                              scatter="light.fits", nfind=3, minsep=5.0, lower=-3.0,
                              upper=3.0, **options)
    for name in ("clean.fits", "light.fits"):
        image = gold()[f"apscatter-{case}"]["images"][name]
        want = np.frombuffer(zlib.decompress(base64.b64decode(image["data"])), np.float32)
        got = fits.getdata(name, memmap=False)
        if case in ("rough", "shapes"):
            stale = _iraf_reuses_the_positions(frame, options)
            assert (np.abs(stale).max() > 0.1) == (case == "shapes")
            got = got + stale if name == "light.fits" else got - stale
        np.testing.assert_allclose(got, want.reshape(image["shape"]), rtol=0, atol=4e-3)
    assert fits.getheader("clean.fits")["APSCATTE"] == "Scattered light subtracted"


# ------------------------------------------------------------------ harwood's own

def test_the_second_arc_fibre_moves_the_second_arc(night, monkeypatch):
    """What IRAF gets wrong, and by how much: each arc's own shift, by its weight."""
    from harwood.tasks import onedspec

    seen, right = {}, onedspec._refshift

    def watched(header, keyword, ref, records, *args):
        shift = right(header, keyword, ref, records, *args)
        seen.setdefault(header.get("OBJECT"), {})[keyword] = shift(records.multispec(1))
        return shift

    monkeypatch.setattr(onedspec, "_refshift", watched)
    run("dofoe", monkeypatch, **cases.DOFOE["plain"])
    mine = spectrum.read("fobj1.ec.fits")[0].flux
    iraf = theirs("dofoe-plain", "fobj1.ec.fits")[1][-1]
    assert seen["fobj1"]["REFSHFT1"] != 0 and seen["fobj1"]["REFSHFT2"] != 0
    assert np.abs(mine - iraf).max() > 0.05 * np.median(iraf)


@pytest.mark.parametrize("which", ["plain", "scat"])
def test_a_second_run_does_nothing_and_a_lost_spectrum_comes_back(night, monkeypatch, which):
    case = cases.DOFOE[which]
    run("dofoe", monkeypatch, **case)
    said = run("dofoe", **case).data["text"]
    assert said == ["Up to date: flatnorm, farc1, fobj1, fobj2"]
    before = {a.number: a.flux for a in spectrum.read("fobj2.ec.fits")}
    Path("fobj2.ec.fits").unlink()
    assert run("dofoe", **case).data["text"][-1].endswith("farc1, fobj1")
    for order in spectrum.read("fobj2.ec.fits"):
        np.testing.assert_array_equal(order.flux, before[order.number])


def test_the_frames_are_only_read(night, monkeypatch):
    before = {p.name: p.read_bytes() for p in night.glob("*.fits")}
    result = run("doecslit", monkeypatch, **cases.DOECSLIT["scat"])
    assert all((night / name).read_bytes() == was for name, was in before.items())
    assert str(night) not in "".join(result.data["text"])
    for path in (night / "database").iterdir():
        assert "/tmp" not in path.read_text(encoding="utf-8")


def test_without_a_solution_it_says_how_to_get_one(night):
    with pytest.raises(ValueError, match="marked by hand") as error:
        run("doecslit", **cases.DOECSLIT["plain"])
    assert "--solution" in error.value.fix


def test_another_nights_solution_starts_this_one(night, monkeypatch):
    """The lines marked once, on arc1; a night whose first arc is arc2 starts from them."""
    run("doecslit", monkeypatch, **cases.DOECSLIT["plain"])
    marked = {a.number: a for a in spectrum.read("obj2.ec.fits")}
    monkeypatch.undo()
    monkeypatch.chdir(night)
    (night / "next" / "database").mkdir(parents=True)
    (night / "next" / "database" / "ecold.ec").write_bytes(
        (night / "database" / "ecarc1.ec").read_bytes())
    run("doecslit", **cases.DOECSLIT["plain"] | dict(
        arcs="arc2,arc1", solution="old.ec", database="next"))
    for order in spectrum.read("next/obj2.ec.fits"):
        was = marked[order.number]
        assert order.beam == was.beam
        again = np.interp(was.wavelength[5:-5], order.wavelength, order.flux)
        assert np.corrcoef(again, was.flux[5:-5])[0, 1] > 0.95


def test_scattered_light_is_not_taken_off_twice(night):
    task = get_task("apscatter")
    task.run(input="obj1.fits", output="once.fits", nfind=3)
    with fits.open("once.fits", memmap=False) as hdus:
        assert "APSCATTE" in hdus[0].header or "APSCATTE" in hdus[1].header
    result = task.run(input="once.fits", output="twice.fits", nfind=3)
    assert any("already" in str(w) for w in result.warnings)


def test_orders_without_room_between_them(night):
    with pytest.raises(ValueError, match="too few to fit"):
        get_task("apscatter").run(input="obj1.fits", output="x.fits", nfind=3, resize=False,
                                  lower=-60.0, upper=60.0)


def test_light_that_is_a_guess_is_said(night):
    """Where the apertures touch, the only free pixels are at one end of the frame. IRAF's fit
    goes on across all of it, to half a million counts, and says nothing."""
    result = get_task("apscatter").run(input="flat.fits", output="x.fits", nfind=8,
                                       minsep=1.0, lower=-5.0, upper=5.0, resize=False,
                                       scatter="light.fits")
    assert any("is a guess" in str(w) for w in result.warnings)
    # as it advises, on the apertures that are now in the database
    fine = get_task("apscatter").run(input="flat.fits", output="y.fits", ylevel=0.3,
                                     buffer=0.0, scatter="light.fits")
    assert not any("is a guess" in str(w) for w in fine.warnings)
    assert np.ptp(fits.getdata("light.fits", memmap=False)) < 60
