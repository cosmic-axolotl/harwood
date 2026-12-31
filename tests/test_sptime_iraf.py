"""sptime and cgiparse against IRAF 2.18's: the whole page and every list and graph of 31
runs, over a made-up spectrograph with gratings, grisms, an echelle and fibres.

tests/data/iraf_obsutil holds the tables (spt_inputs.py), the cases (spt_cases.py) and IRAF's
answers (spt_run.py -> spt.json.gz).
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

from harwood.core import spgrating, sptables, sptext, sptime
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_obsutil"
with gzip.open(HERE / "spt.json.gz") as _handle:
    GOLD = json.loads(_handle.read())


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("spt_cases")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    where = tmp_path_factory.mktemp("spt")
    _load("spt_inputs").write(where)
    (where / "irregular.dat").write_text("3000 0 1\n3000 1 1\n4000 0 1\n", encoding="utf-8")
    return where


@pytest.fixture
def here(folder, monkeypatch):
    monkeypatch.chdir(folder)
    return folder


def _run(**given):
    return get_task("sptime").run(**{"graphics": "", "interactive": False, **given})


@pytest.fixture
def as_iraf(here, monkeypatch):
    """IRAF takes the background's area with the pixel's size along the dispersion."""
    monkeypatch.setattr(sptime.Setup, "along_slit", 0)
    drawn = []
    real = sptext.graph

    def graph(*args):
        drawn.append(real(*args))
        return drawn[-1]

    monkeypatch.setattr(sptext, "graph", graph)

    def go(name):
        drawn.clear()
        Path("list.txt").unlink(missing_ok=True)
        result = _run(list="list.txt", **CASES.CASES[name])
        lines = [line.rstrip() for line in result.stdout if line.strip()]
        listed = (Path("list.txt").read_text(encoding="utf-8").splitlines()
                  if Path("list.txt").exists() else [])
        return lines, listed, [g for g in drawn if g]
    return go


#: What harwood writes on purpose otherwise, for IRAF's reason or number is not the true one.
OTHERWISE = [r"Source pixels: \d+ pixels"]
ONLY = {"echelle": [r"\tCentral dispersion = .*/mm$", r"\tBlaze = 4"],
        "binned": [r"    Source +\d+ "]}


@pytest.mark.parametrize("name", CASES.CASES)
def test_the_page_the_lists_and_the_graphs_are_irafs(as_iraf, name):
    lines, listed, graphs = as_iraf(name)
    gold = GOLD[name]
    theirs = [line.rstrip() for line in gold["said"] if line.strip()]
    if name == "grism":        # its wavelengths run backwards, and IRAF looks at one end
        lines = [line for line in lines if "extrapolated" not in line]
    if name == "ir":           # IRAF has no line for H, Ks, K, L, L' and M, nor ends it
        assert theirs[2] == "Reference flux: Extinction:"
        assert lines.pop(2) == "Reference flux: Ks = 16. (1.70E-17 ergs/s/cm^2/A)"
        theirs[2] = "Extinction:"
    assert len(lines) == len(theirs)
    for ours, his in zip(lines, theirs, strict=True):
        if ours != his:
            assert any((m := re.match(p, ours)) and (n := re.match(p, his)) and m[0] == n[0]
                       or p.startswith(r"\tC") and re.match(p, ours) and re.match(p, his)
                       for p in OTHERWISE + ONLY.get(name, [])), (ours, his)
    his = gold.get("list", [])
    assert len(listed) == len(his)
    for a, b in zip(listed, his, strict=True):
        if a != b and not a.startswith("# Column"):
            assert [float(v) for v in a.split()] == pytest.approx(
                [float(v) for v in b.split()], rel=3e-5)
    assert len(graphs) == len(gold.get("graphs", []))
    for g, frame in zip(graphs, gold.get("graphs", []), strict=True):
        texts = "\n".join(frame["text"])
        assert all(t in texts for t in (*g.title, g.xlabel, g.ylabel))
        low, high = g.limits or sptext._wider(min(c[2].min() for c in g.curves),
                                              max(c[2].max() for c in g.curves))
        if high - low < 1e-5 * abs(high):
            continue
        curves = [line for line in frame["lines"] if len(line[1]) == g.x.size]
        for (_, kind, values), (style, points) in zip(g.curves, curves[-len(g.curves):],
                                                      strict=True):
            y = (0.15 + 0.7 * (values - low) / (high - low)) * 32767
            assert style == kind
            assert np.abs(np.array(points)[:, 1] - y).max() <= 3


@pytest.mark.parametrize("name", ["no-table", "irregular", "nowhere"])
def test_what_iraf_refuses_is_refused_and_says_what_to_do(here, name):
    with pytest.raises(ValueError) as error:
        _run(**CASES.WRONG[name])
    assert str(error.value).removeprefix("disperser: ") in GOLD[name]["error"][-1]


def test_a_wavelength_out_of_the_gratings_reach(here):
    """IRAF prints -9223372036854775808 photons."""
    result = _run(**CASES.WRONG["too-far"])
    assert result.data["source"] == 0
    said = [str(w) for w in result.warnings]
    assert any("300 lines/mm" in w for w in said) and any("no light" in w for w in said)


def test_the_sky_goes_by_the_pixels_along_the_slit(here):
    """The help says the aperture's area; IRAF multiplies the pixels along the slit by their
    size along the dispersion, which binning and the grating change."""
    given = dict(CASES.CASES["binned"], skysub="longslit", length=60.0,
                 width=1.0)
    ours = _run(**given).data
    one = _run(**{**given, "xbin": 1}).data
    # Twice the binning along the dispersion is twice the light, of the sky too.
    assert ours["source"] / one["source"] == pytest.approx(2, rel=0.01)
    assert ours["background"] / one["background"] == pytest.approx(2, rel=0.01)


def test_a_round_aperture_without_a_fibre(here):
    """IRAF never reads its diameter."""
    small = _run(**{**CASES.CASES["round"], "diameter": 1.0})
    assert any('Size: 1.00"' in line for line in small.stdout)
    pixels = _run(**{**CASES.CASES["round"], "diameter": -5.0})
    assert any("5.0 pixels" in line for line in pixels.stdout)


def test_the_noise_of_the_sky_taken_out_is_told(here):
    result = _run(**CASES.CASES["faint"])
    assert any("all the noise of taking the sky out" in str(w) for w in result.warnings)


def test_the_vignetting_is_in_the_cumulative_column(here):
    Path("dim.dat").write_text("-30 0.5\n30 0.5\n", encoding="utf-8")
    result = _run(**{**CASES.CASES["spec"], "vignetting": "dim.dat"})
    lines = [line.split() for line in result.stdout]
    k = next(i for i, line in enumerate(lines) if line[:1] == ["Vignetting"])
    before, now = float(lines[k - 1][-1][:-1]), float(lines[k][-1][:-1])
    assert now == pytest.approx(before / 2, abs=0.06)


def test_a_table_with_more_phases_than_wavelengths(here):
    """IRAF holds the phase at the number of wavelengths, and the full moon is never full."""
    Path("few.dat").write_text("".join(f"{w} {p} {p + 1}e-17\n" for w in (3000, 11000)
                                       for p in (0, 5, 10, 14)), encoding="utf-8")
    tables = sptables.Tables([])
    tables.load("sky", "few.dat")       # and here the second column is the faster one
    assert tables.at2("sky", 5000, 14) == pytest.approx(15e-17)
    assert tables.at2("sky", 5000, 7.5) == pytest.approx(8.5e-17)
    assert tables.at2("sky", 20000, 20) == pytest.approx(15e-17)


def test_the_spectrographs_parameters_from_irafs_file(here):
    Path("bench.par").write_text(
        'spectrograph,s,h,"spec.dat",,,Spectrograph table\ntitle,s,h,"My bench",,,\n'
        "width,r,h,1.5,,,not of the pset but taken\ndnmax,r,h,INDEF,,,\nmode,s,h,\"ql\",,,\n",
        encoding="utf-8")
    result = _run(specpars="bench.par", wave=6000.0, time=100.0)
    assert "Spectrograph: My bench" in result.stdout
    assert any('Size: 1.50"' in line for line in result.stdout)
    again = _run(specpars="bench.par", wave=6000.0, time=100.0, title="Other")
    assert "Spectrograph: Other" in again.stdout


@pytest.mark.parametrize("given, why", [
    ({"time": -1.0}, "greater than 0"), ({"sn": 0.0}, "greater than 0"),
    ({"funits": "Z"}, "unknown flux units"), ({"skysub": "all"}, "unknown sky"),
    ({"aptype": "square"}, "Unknown aperture"), ({"disptype": "prism"}, "unknown disperser"),
    ({"output": "nothing"}, "unknown output"), ({"specpars": "no.par"}, "no parameter file"),
    ({"search": "nodir"}, "no directory"), ({"graphics": "xterm", "output": "snr"}, "device"),
    ({"disptype": "grism", "gmm": 400.0, "blaze": 20.0, "disperser": "none"}, "refraction"),
    ({"funits": "F_nu", "refflux": -1.0}, "greater than 0")])
def test_what_makes_no_sense_is_refused(here, given, why):
    with pytest.raises(Exception, match=why):
        _run(**{**CASES.CASES["spec"], **given})


def test_every_way_of_knowing_a_grating_is_the_same_grating():
    """From any two or three of its numbers, the others."""
    known = {"w": None, "order": 1, "peak": 1, "oref": 1, "n": 1}
    whole = spgrating.Grating(wb=None, db=None, f=230, gmm=600, blaze=13, phi=40, **known)
    wb, db = float(whole.wb), float(whole.db)
    for given in ({"wb": wb, "gmm": 600, "blaze": None, "db": None, "f": 230, "phi": 40},
                  {"wb": wb, "gmm": None, "blaze": 13, "db": None, "f": 230, "phi": 40},
                  {"wb": None, "gmm": None, "blaze": 13, "db": db, "f": 230, "phi": 40},
                  {"wb": wb, "gmm": 600, "blaze": 13, "db": db, "f": None, "phi": 40}):
        one = spgrating.Grating(**given, **known)
        assert (float(one.g) * 1e7, float(one.blaze) * 57.29578, float(one.f), float(one.wb),
                float(one.db)) == pytest.approx((600, 13, 230, wb, db), rel=2e-3)


def test_the_graphs_one_after_the_other(here):
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from harwood.tasks.sptime import KEYS
    from harwood.viewer import page_panel

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    result = _run(**{**CASES.CASES["star"], "graphics": "night.svg"})
    assert [Path(p).name for p in result.outputs] == [
        f"night_{n}.svg" for n in ("counts", "snr", "object", "thruput")]
    st = sptime.Setup({"spectrograph": "spec.dat", "time": 60.0, "wave": 6000.0}, [])
    st.expose()
    graphs = [sptext.graph(st, n, st.waves()[::10]) for n in ("snr", "telescope")]
    panel = page_panel.PagePanel(sptext.Session(graphs, "harwood"), KEYS)
    panel.resize(800, 600)
    app.processEvents()
    assert not panel.canvas.grab().toImage().isNull()
    for key, at in ((" ", 1), ("b", 0), ("n", 1)):
        panel.key(key)
        assert panel.session.at == at
    panel.key(" ")
    assert panel.session.done


@pytest.mark.parametrize("name", CASES.CGI)
def test_cgiparse_sets_what_iraf_sets(tmp_path, monkeypatch, name):
    import yaml

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QUERY_STRING", CASES.CGI[name])
    result = get_task("cgiparse").run()
    text = Path("harwood.yaml").read_text(encoding="utf-8")
    held = yaml.safe_load(text)["params"]
    for key, theirs in GOLD[f"cgi-{name}"].items():
        task, param = key.split(".")
        model = type(get_task(task)).Params
        if param not in model.model_fields:
            continue
        ours = held.get(task, {}).get(param, model.model_fields[param].default)
        ours = {True: "yes", False: "no"}.get(ours, ours) if isinstance(ours, bool) else ours
        assert str(ours) == theirs
    assert len(result.warnings) == (name != "special")


def test_cgiparse_says_what_it_does_not_take(tmp_path, monkeypatch):
    """IRAF stops at a task it does not know, or says nothing."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QUERY_STRING", raising=False)
    assert get_task("cgiparse").run().outputs == []
    result = get_task("cgiparse").run(query="nobody.x=1&alone=2&sptime.none=3&sptime.nw=-4")
    assert len(result.warnings) == 4 and not Path("harwood.yaml").exists()
