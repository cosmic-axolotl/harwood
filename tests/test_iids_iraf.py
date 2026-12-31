"""noao.imred.iids -- the spectra of the IIDS and the IRS, one to a file -- against IRAF 2.18:
tests/data/iraf_iids/run.py had IRAF do each case, on the spectra iids_inputs.py makes."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_iids"
GOLD = json.loads((HERE / "iids.json").read_text())
f32 = np.float32


@pytest.fixture(scope="module")
def pixels():
    with np.load(HERE / "iids.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture
def night(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    sys.modules.pop("iids_inputs", None)
    from iids_inputs import write

    write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def go(name, **params):
    return get_task(name).run(**params)


def said(*results) -> list[str]:
    return [line.rstrip() for r in results for line in r.data["text"]]


def iraf(case: str) -> list[str]:
    return [line.rstrip() for line in GOLD[case]["out"].splitlines()]


#: harwood's own: its stamp, and every name of the exposure kept in step.
OWN = {"HARWOOD", "HRWDDATE", "HISTORY"}
TIMES = {"EXPOSURE", "ITIME", "EXPTIME"}


def same(case: str, pixels, only=None, but=(), cards=True) -> None:
    images = {n: v for n, v in GOLD[case]["images"].items() if only is None or n in only}
    assert images
    for name, want in images.items():
        if name in but:
            continue
        with fits.open(name, memmap=False) as hdus:
            data, header = hdus[0].data, hdus[0].header
        gold = pixels[f"{case}/{name}"]
        np.testing.assert_array_equal(data, gold, err_msg=f"{case} {name}")
        assert header["BITPIX"] == -32
        if not cards:
            continue
        for key, value in want["cards"].items():
            if key in TIMES:
                continue
            got = header[key]
            assert got == pytest.approx(value) if isinstance(value, float) else got == value, \
                (case, name, key)
        assert not set(header) - set(want["cards"]) - OWN - TIMES - {
            "SIMPLE", "BITPIX", "EXTEND"}, name


def exposure(name: str) -> set:
    header = fits.getheader(name)
    return {header[k] for k in TIMES if k in header}


# ------------------------------------------------------------- adding

def test_addsets(night, pixels) -> None:
    r = go("addsets", input="n", records="1-8", output="o")
    assert said(r) == iraf("addsets")
    same("addsets", pixels)
    assert exposure("o.0001.fits") == {120.0}          # IRAF leaves ITIME at 60
    assert r.data["next record"] == 5


def test_addsets_left_over(night, pixels) -> None:
    r = go("addsets", input="n", records="1-8", output="o", start_rec=11, subset=3)
    # IRAF dies writing the third, of an image it has closed
    assert said(r)[:len(iraf("addsets3"))] == iraf("addsets3")
    assert said(r)[-1] == "Unfulfilled subset accumulation written - missing 1 spectra"
    same("addsets3", pixels)
    want = sum(fits.getdata(f"n.000{k}.fits").astype(f32) for k in (7, 8))
    np.testing.assert_array_equal(fits.getdata("o.0013.fits"), want)
    assert any("made of 2, not 3" in str(w) for w in r.warnings)


def test_addsets_in_flux(night, pixels) -> None:
    rs = [go("addsets", input="c", records="1-4", output="o"),
          go("addsets", input="c", records="1-4", output="p", weighting=False),
          go("addsets", input="c", records="1-4", output="q", subset=1)]
    assert said(*rs) == iraf("addsets_cal")
    same("addsets_cal", pixels)


def test_addsets_order_and_missing(night, pixels) -> None:
    rs = [go("addsets", input="n", records="3,1,5-1x4", output="o"),
          go("addsets", input="n", records="1,99,2", output="p")]
    assert sorted(said(*rs)) == sorted(iraf("addsets_order"))    # IRAF's warning comes first
    same("addsets_order", pixels)
    assert any("n.0099" in str(w) for w in rs[1].warnings)


def test_addsets_refuses_a_mixture(night) -> None:
    fits.setval("n.0002.fits", "CA-FLAG", value=0)
    with pytest.raises(ValueError, match="some in counts"):
        go("addsets", input="n", records="1-2", output="o")


def test_nothing_is_written_over(night) -> None:
    go("addsets", input="n", records="1-2", output="o")
    with pytest.raises(FileExistsError, match="already there"):
        go("addsets", input="n", records="3-4", output="o")
    go("addsets", input="n", records="3-4", output="o", clobber=True)


def test_other_wavelengths_are_said(night) -> None:
    fits.setval("n.0002.fits", "CRVAL1", value=4100.0)
    r = go("addsets", input="n", records="1-2", output="o")
    assert any("one wavelength" in str(w) for w in r.warnings)


def test_subsets(night, pixels) -> None:
    rs = [go("subsets", input="n", records="1-8", output="o", start_rec=5),
          go("subsets", input="n", records="1-3", output="p"),
          go("subsets", input="n.000*.fits", records="", output="q")]
    assert said(*rs) == iraf("subsets")
    same("subsets", pixels)
    assert any("without its pair" in str(w) for w in rs[1].warnings)


def test_sums(night, pixels) -> None:
    """IRAF's dies in any 64-bit machine; its addsets makes the same four sums."""
    assert "segmentation violation" in GOLD["sums_dies"]["end"]
    r = go("sums", input="n", records="1-8", output="s")
    same("sums", pixels, cards=False)
    lines = said(r)
    assert lines[0] == "Accumulating spectra --"
    assert lines[1] == "[n.0001] object spectrum added to aperture 0"
    assert lines[2] == "[n.0002] sky    spectrum added to aperture 1"
    assert lines[-4:] == ["Sky    sum for aperture 0 --> [s.0001]",
                          "Object sum for aperture 0 --> [s.0002]",
                          "Sky    sum for aperture 1 --> [s.0003]",
                          "Object sum for aperture 1 --> [s.0004]"]
    header = fits.getheader("s.0002.fits")
    assert header["OBJECT"] == "Summation:star 1"
    assert (header["BEAM-NUM"], header["OFLAG"], header["EXPOSURE"]) == (0, 1, 120.0)
    assert fits.getheader("s.0001.fits")["OFLAG"] == 0


# ------------------------------------------------- the counts missed

def test_coincor(night, pixels) -> None:
    rs = [go("coincor", input="n", records="1-3", output="o"),
          go("coincor", input="n", records="1-3", output="p", power=1.0),
          go("coincor", input="n", records="1-3", output="q", ccmode="photo", deadtime=7e-4),
          go("coincor", input="o", records="1", output="r"),
          go("coincor", input="d", records="1-4", output="s"),
          go("coincor", input="n", records="4", inplace=True)]
    assert said(*rs) == iraf("coincor")
    same("coincor", pixels)
    with pytest.raises(ValueError, match="no output root"):
        go("coincor", input="n", records="4")


def test_powercor(night, pixels) -> None:
    rs = [go("powercor", input="d", records="1-4", output="o"),
          go("powercor", input="n", records="1", output="p", power=1.02)]
    assert said(*rs) == iraf("powercor")
    same("powercor", pixels)


def test_coincor_without_an_exposure(night) -> None:
    fits.setval("d.0004.fits", "EXPOSURE", value=0.0)
    r = go("coincor", input="d", records="4", output="o")
    assert any("exposure of 0 s" in str(w) for w in r.warnings)
    assert "CO-FLAG" not in fits.getheader("o.0001.fits")
    np.testing.assert_array_equal(fits.getdata("o.0001.fits"), fits.getdata("d.0004.fits"))


def test_saturated_pixels_are_said(night) -> None:
    fits.setval("d.0004.fits", "EXPOSURE", value=10.0)
    r = go("coincor", input="d", records="4", output="o")
    assert any("saturated" in w.fix for w in r.warnings)


# --------------------------------------------------------- the flat

FITS = {"flatfit": {"coincor": True},
        "flatfit_leg": dict(function="legendre", order=3, niter=4, lower=1.5, upper=2.5,
                            ngrow=1),
        "flatfit_sp3": dict(function="spline3", order=4, niter=2)}


@pytest.mark.parametrize("case", FITS)
def test_flatfit(night, pixels, case) -> None:
    r = go("flatfit", input="f", records="1-4", output="o", **{"coincor": False, **FITS[case]})
    assert said(r) == iraf(case)
    same(case, pixels)


def test_flatfit_spline1_and_photo(night, pixels) -> None:
    rs = [go("flatfit", input="f", records="1-4", output="o", coincor=False,
             function="spline1", order=5, lower=0, upper=0),
          go("flatfit", input="d", records="2-4", output="p", ccmode="photo", order=1)]
    out = Path("o.0000.fits").exists()
    assert out and said(*rs)[-len(iraf("flatfit_sp1")):] == iraf("flatfit_sp1")
    same("flatfit_sp1", pixels)


def cursor(case: str, name: str, values: dict) -> str:
    """IRAF asks for the values, given on its command line; here they follow the key."""
    lines = Path(name).read_text().splitlines()
    text = "\n".join(f"{line} {values.get(line.split()[3], '')}".rstrip() for line in lines)
    Path("k").write_text(text + "\n")
    return "k"


@pytest.mark.parametrize("case, name, params", [
    ("flatfit_keys", "keys", {}), ("flatfit_keys2", "keys2", {"ngrow": 1}),
    ("flatfit_all", "keys2", {"all_interact": True, "lower": 3.0})])
def test_flatfit_keys(night, pixels, case, name, params) -> None:
    # u is given 2.2 on IRAF's command line, and s has just made new_upper 1.7
    keys = cursor(case, name, {"o": 4, "s": 1.7, "l": 1.7, "u": 1.7, "n": 2})
    r = go("flatfit", input="f", records="1-4", output="o", interact=True, coincor=False,
           cursor=keys, **params)
    same(case, pixels)
    want = re.findall(r"Fit type: .*? out of \d+", GOLD[case]["out"])
    assert [line for line in said(r) if line.startswith("Fit type")] == want


def test_flatfit_session(night) -> None:
    from harwood.core import idsrecords as ids
    from harwood.tasks.iids import FlatfitSession

    y = fits.getdata("f.0001.fits")
    asked = []
    session = FlatfitSession(ids.FlatFit(y, "chebyshev", 6, 2, 2, 0), 1, f32(100), 0,
                             lambda prompt: asked.append(prompt) or "3")
    assert "order:  6" in session.said
    session.key("o")
    assert asked == ["enter order"] and "order:  3" in session.said
    session.key("e")
    assert session.errors and "error in fit" in "".join(i.text for i in session.page.items)
    session.key("/")
    assert session.said.startswith("e=err plot")
    session.key("/")
    assert session.said.startswith("r=incl reject")
    session.ask = lambda prompt: "no"
    session.key("n")
    assert "whole number" in session.said
    session.key("z")
    assert "not a key" in session.said
    assert session.page.svg().startswith("<")
    session.key("q")
    assert session.done
    with pytest.raises(ValueError, match="Interrupt"):
        session.key("I")


def test_flatfit_panel(night) -> None:
    pytest.importorskip("PySide6")
    from harwood.core import idsrecords as ids
    from harwood.tasks.iids import KEYS, FlatfitSession
    from harwood.viewer import page_panel
    from harwood.viewer.dock import application

    application()
    y = fits.getdata("f.0001.fits")
    session = FlatfitSession(ids.FlatFit(y, "chebyshev", 6, 2, 2, 0), 1, f32(100), 0,
                             lambda prompt: "4")
    panel = page_panel.PagePanel(session, KEYS)
    for key in "oieq":
        panel.key(key)
    assert session.done and session.fit.order == 4
    panel.close()
    panel.deleteLater()


def test_iraf_flatdiv_skips_the_dead_time(night, pixels) -> None:
    """Without a CO-FLAG in the header IRAF's goes on with the 0 the failed read left: the
    power law alone. The same spectrum through coincor and then flatdiv is harwood's."""
    from harwood.core import idsrecords as ids

    flat = fits.getdata("g.0000.fits").astype(f32)
    flat[flat == 0] = 1
    y, _ = ids.coincor(fits.getdata("n.0001.fits"), 60, 0, 1.424e-3, 0.975, "iids")
    np.testing.assert_array_equal(y / flat, pixels["flatdiv/o.0001.fits"])
    go("coincor", input="n", records="1", output="x")
    go("flatdiv", input="x", records="1", output="y", flat_file="g", coincor=False)
    go("flatdiv", input="n", records="1", output="z", flat_file="g")
    np.testing.assert_array_equal(fits.getdata("y.0001.fits"), fits.getdata("z.0001.fits"))
    assert fits.getheader("z.0001.fits")["CO-FLAG"] == 1


def test_flatdiv(night, pixels) -> None:
    flat = dict(flat_file="g")
    rs = [go("flatdiv", input="n", records="1-4", output="o", **flat),
          go("flatdiv", input="n", records="1-3", output="p", coincor=False, **flat),
          go("flatdiv", input="d", records="1-3", output="q", **flat),
          go("flatdiv", input="t", records="1", output="r", **flat),
          go("flatdiv", input="n", records="1,99,2", output="s", coincor=False, **flat),
          go("flatdiv", input="n", records="5-6", output="n", start_rec=5, coincor=False,
             **flat)]
    assert said(*rs) == iraf("flatdiv")
    same("flatdiv", pixels, but=[f"o.000{k}.fits" for k in range(1, 5)] + ["r.0001.fits"])
    assert rs[0].data["next record"] == 5              # IRAF says 4, the last one it wrote
    assert any("zero at 1 pixels" in str(w) for w in rs[0].warnings)
    with pytest.raises(FileNotFoundError, match="no flat for aperture 1"):
        go("flatdiv", input="n", records="2", output="z", flat_file="nothing")


# ------------------------------------------------- beam switching

def stats(name="st") -> list[str]:
    return [line.rstrip() for line in Path(name).read_text().splitlines()]


def dated(lines) -> list[str]:
    return ["DATE" if re.match(r"\w{3} \d\d:\d\d:\d\d \d\d-", line.strip()) else line.rstrip()
            for line in lines]


def same_stats(case: str, titles=True) -> None:
    want, got = dated(GOLD[case]["files"]["st"].splitlines()), dated(stats())
    if not titles:              # IRAF gives every aperture the title of the first
        want, got = ([x for x in lines if not x.startswith("Title:")] for lines in (want, got))
    assert got == want


SWITCHES = {"bswitch": [{}],
            "bswitch_weight": [dict(weighting=True, wave1=4300.0, wave2=5200.0)],
            "bswitch_noext": [dict(records="1-4", extinct=False, stats="")]}


@pytest.mark.parametrize("case", SWITCHES)
def test_bswitch(night, pixels, case) -> None:
    rs = [go("bswitch", **{"input": "n", "records": "1-8", "output": "o", "stats": "st", **p})
          for p in SWITCHES[case]]
    assert said(*rs) == iraf(case)
    same(case, pixels)
    if case != "bswitch_noext":
        same_stats(case, titles=False)
        titles = [line for line in stats() if line.startswith("Title")]
        assert titles == ["Title: star 4", "Title: star 3"]
        assert exposure("o.0001.fits") == {120.0}


def test_bswitch_subset(night, pixels) -> None:
    rs = [go("bswitch", input="n", records="1-8", output="o", stats="st", subset=4),
          go("bswitch", input="n", records="1-6", output="p", stats="st", subset=4)]
    lines = said(*rs)
    # aperture 1 had an object and no sky: IRAF writes its spectrum, all zeros
    want = iraf("bswitch_subset")
    assert not np.any(pixels["bswitch_subset/p.0003.fits"])
    assert [x for x in lines if "added" in x] == [x for x in want if "added" in x]
    same("bswitch_subset", pixels, only=[f"o.000{k}.fits" for k in range(1, 5)]
         + ["p.0001.fits", "p.0002.fits"])
    assert any("had no partner" in str(w) for w in rs[1].warnings)


def test_bswitch_any_number_of_each(night, pixels) -> None:
    common = dict(input="n", stats="st", ids_mode=False)
    rs = [go("bswitch", records="1-8", output="o", **common),
          go("bswitch", records="1-8", output="p", weighting=True, **common),
          go("bswitch", records="3-6", output="q", **common)]
    # where the last of an aperture was a sky, IRAF gives the difference the sky's header
    def bare(lines):
        return [re.sub(r"(writing: \S+).*", r"\1", line) for line in lines]
    assert bare(said(*rs)) == bare(iraf("bswitch_sep"))
    same("bswitch_sep", pixels, cards=False)
    same("bswitch_sep", pixels, only=["o.0001.fits", "p.0001.fits", "q.0001.fits",
                                      "q.0002.fits"])
    header = fits.getheader("o.0002.fits")
    assert (header["OBJECT"], header["OFLAG"]) == ("star 3", 1)
    same_stats("bswitch_sep", titles=False)


def test_bswitch_works_the_airmass_out(night, pixels) -> None:
    rs = [go("bswitch", input="m", records="1-4", output="o", stats="st", ids_mode=False),
          go("bswitch", input="m", records="1-2", output="p", stats="st", ids_mode=False)]

    def bare(lines):
        return [re.sub(r"(writing: \S+).*", r"\1", line) for line in lines]
    assert bare(said(*rs)) == bare(iraf("bswitch_airmass"))
    same("bswitch_airmass", pixels, cards=False)


def test_bswitch_leaves_the_extinction_done(night, pixels) -> None:
    r = go("bswitch", input="c", records="1-4", output="o", stats="st", ids_mode=False)
    assert said(r) == iraf("bswitch_done")
    same("bswitch_done", pixels)


@pytest.mark.parametrize("records, case, message", [
    ("1-2", "bswitch_pairs", "Spectra are not in quadruples"),
    ("3", "bswitch_pixels", "Spectrum not dispersion corrected"),
    ("4", "bswitch_twice", "Spectrum already beam-switched")])
def test_bswitch_refuses(night, records, case, message) -> None:
    assert message in GOLD[case]["end"]
    with pytest.raises(ValueError, match=message):
        go("bswitch", input="b", records=records, output="o")
    assert not list(night.glob("o.*"))


def test_extinct(night, pixels) -> None:
    rs = [go("extinct", input="n", records="1-4", output="o"),
          go("extinct", input="c", records="1-2", output="p")]
    assert sorted(said(*rs)) == sorted(iraf("extinct"))
    same("extinct", pixels)


# ------------------------------------------------------ the headers

def test_slist1d(night) -> None:
    rs = [go("slist1d", input="n", records="1-8"),
          go("slist1d", input="n", records="8,2-3", long_header=True),
          go("slist1d", input="c,m,t", records="1", long_header=True),
          go("slist1d", input="t", records="1"), go("slist1d", input="d,w", records="1-2"),
          go("slist1d", input="b", records="99,3")]
    assert said(*rs) == iraf("slist1d")


def test_coefs(night) -> None:
    from harwood.core import database

    r = go("coefs", input="w", records="1-3")
    assert said(r) == iraf("coefs")[:3]
    go("coefs", input="w", records="1")
    for k in (1, 2):
        text = dated(x.removeprefix("# ") for x in
                     Path(f"database/idw.000{k}").read_text().splitlines())
        want = dated(x.removeprefix("# ") for x in
                     GOLD["coefs"]["files"][f"database/idw.000{k}"].splitlines())
        assert text == want[-len(text):]                # IRAF adds it again
        assert text.count("DATE") == 1
    solution = database.read("w.0001")
    assert solution.function == "legendre" and solution.order == 4


def test_coefs_are_dispcors(night, pixels) -> None:
    """IRAF's dispcor and harwood's, each with the terms its coefs wrote."""
    from harwood.core import spectrum

    go("coefs", input="w", records="1-2")
    for k in (1, 2):
        fits.setval(f"w.000{k}.fits", "REFSPEC1", value=f"w.000{k}")
        go("dispcor", input=f"w.000{k}.fits", output=f"o.000{k}.fits", w1=4400.0, w2=6000.0,
           dw=20.0)
        got = spectrum.read(f"o.000{k}.fits")[0].flux
        np.testing.assert_allclose(got, pixels[f"coefs_dispcor/o.000{k}.fits"], rtol=2e-6)


# ------------------------------------------- the whole reduction

@pytest.mark.parametrize("kind, near", [("iraf", 3e-6), ("harwood", 3e-5)])
def test_the_whole_reduction(night, pixels, kind, near) -> None:
    r = go("batchred", input="n", output="o", records="1-4;5-8", stars="hz44=1-4", order=3)
    text = Path("process.sh").read_text()
    assert text.count("harwood calibrate") == 4 and "addsets co 1-4 ao 1" in text
    with pytest.raises(FileExistsError, match="already exists"):
        go("batchred", input="n", output="o", records="1-4", standard=False)
    assert "standard" in [s.action for s in get_task("process").plan(
        get_task("process").Params())]
    if kind == "iraf":          # IRAF's std has five figures, and harwood's all of them
        Path("process.sh").write_text(text.replace("--star-name", "--format iraf --star-name"))
    done = go("process")
    assert said(done) == ["standard: done", "sensfunc: done"] + ["bswitch: done"] * 2 + \
        ["calibrate: done"] * 4 + ["addsets: done"]
    assert "writing [ao.0001]" in Path("ttylog").read_text(encoding="utf-8")
    from harwood.core import spectrum

    for name in ("bo.0001", "bo.0002", "bo.0003", "bo.0004"):
        np.testing.assert_array_equal(fits.getdata(f"{name}.fits"),
                                      pixels[f"batch/{name}.fits"])
    for name in ("co.0001", "co.0002", "co.0003", "co.0004", "ao.0001", "ao.0002"):
        got = spectrum.read(f"{name}.fits")[0]
        np.testing.assert_allclose(got.flux, pixels[f"batch/{name}.fits"], rtol=near)
        np.testing.assert_allclose(got.wavelength, 4000 + 20.0 * np.arange(96))
    assert "CRVAL1" not in fits.getheader("co.0001.fits")
    assert r.outputs == [Path("process.sh")]


def test_process_runs_only_harwood(night) -> None:
    Path("process.sh").write_text("# nothing\nrm -rf x\n")
    with pytest.raises(ValueError, match="line 2 is not a task"):
        go("process")
    Path("process.sh").write_text("harwood addsets n 1-2 o\nharwood addsets n 1-2 o\n"
                                  "harwood addsets n 1-2 p\n")
    with pytest.raises(ValueError, match="line 2 of process.sh failed.*already there"):
        go("process")
    assert Path("o.0001.fits").exists() and not Path("p.0001.fits").exists()
    assert os.path.exists("ttylog")


def test_batchred_asks_for_what_it_needs(night) -> None:
    with pytest.raises(ValueError, match="no standard stars"):
        go("batchred", input="n", output="o", records="1-4")
    with pytest.raises(ValueError, match="no records"):
        go("batchred", input="n", output="o", stars="hz44=1-4")
    with pytest.raises(FileNotFoundError, match="not found: n.0009"):
        go("batchred", input="n", output="o", records="1-9", standard=False)


# --------------------------------------------- the reader of spectra

def test_spectrum_reads_irafs_images(night) -> None:
    from harwood.core import spectrum

    one = spectrum.read("n.0002.fits")[0]
    assert (one.number, one.title, one.flux.size) == (1, "star 1", 96)
    np.testing.assert_allclose(one.wavelength, 4000 + 20.0 * np.arange(96))
    assert spectrum.read("f.0001.fits")[0].wavelength is None
    with pytest.raises(ValueError, match="holds no extracted spectra"):
        spectrum.read("t.0001.fits")


def test_uncertainties_follow(night) -> None:
    """A spectrum with VAR keeps it, and it is what the counts' noise becomes."""
    from harwood.core import mef

    for k in (1, 2):
        data, header, _, _ = mef.load(f"n.000{k}.fits")
        mef.save(f"v.000{k}.fits", data.astype(f32), header, data.astype(f32), None)
    go("addsets", input="v", records="1-2", output="o")
    data, _, var, _ = mef.load("o.0001.fits")
    np.testing.assert_allclose(var, data)
    go("coincor", input="v", records="1", output="p")
    before, _, var0, _ = mef.load("v.0001.fits")
    after, _, var1, _ = mef.load("p.0001.fits")
    assert (np.sqrt(var1) / after > 0.9 * np.sqrt(var0) / before).all()
