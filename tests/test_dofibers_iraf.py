"""dofibers against IRAF 2.18's, whole: the frames in, the calibrated fibres out. The cases are
in tests/data/iraf_dofibers (run.py says how they were made)."""

import base64
import importlib.util
import json
import os
import zlib
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from harwood.core import spectrum
from harwood.core.registry import get_task
from harwood.tasks import dofibers

HERE = Path(__file__).parent / "data" / "iraf_dofibers"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases = _load("df_cases")
#: What IRAF gets wrong, and the case of its own that says what is right.
RIGHT = {"noarcs": "arcfibres"}


@cache
def gold():
    return json.loads((HERE / "dofibers.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fibres")
    _load("df_inputs").write(folder)
    return folder


@pytest.fixture
def night(frames, tmp_path, monkeypatch):
    for path in frames.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    (tmp_path / "table").write_text(cases.TABLE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(**params):
    return get_task("dofibers").run(**params)


def fibres(path):
    return {a.number: a for a in spectrum.read(path)}


def theirs(case, name):
    """IRAF's spectra by aperture: beam, title and flux."""
    image = gold()[case]["images"][name]
    data = np.frombuffer(zlib.decompress(base64.b64decode(image["data"])), np.float32)
    data = data.reshape(image["shape"])
    data = data[0] if data.ndim == 3 else data.reshape(-1, data.shape[-1])
    aps = image["aps"] or image["specs"]
    return {int(ap[0]): (int(ap[1]), flux) for ap, flux in zip(aps, data, strict=True)}


@pytest.mark.parametrize("case", list(cases.CASES))
def test_a_night_is_irafs(night, case, monkeypatch):
    if case in ("arcfibres", "noarcs"):     # its one record for the shifts from two arcs
        monkeypatch.setattr(dofibers._Fibres, "beside", lambda self, name, k: f"{name}arc.ms")
    run(**cases.CASES[case])
    source = RIGHT.get(case, case)
    images = gold()[source]["images"]
    seen = 0
    for name in images:
        own = name.replace("fibres.dat.ms", ".ms")
        path = Path(own)
        if not path.exists() and own.startswith(("flat", "twi")):
            path = Path(own.replace(".ms", "norm.ms"))
        if own == "arc2.ms.fits" or own.startswith("mov") or own.startswith("through"):
            continue                # not left behind: only their solutions are
        mine, wanted = fibres(path), theirs(source, name)
        if case == "noarcs":
            wanted = {n: v for n, v in wanted.items() if n in mine or v[0] != 2} \
                if own.startswith("obj") else wanted
        assert list(mine) == list(wanted), name
        level = np.median([np.median(np.abs(flux)) for _, flux in wanted.values()])
        # An arc's median is its dark sky: its lines stand a thousand times above it.
        limit = {True: 2e-2, False: 1.5e-3}[own.startswith("arc")] if cases.CASES[case].get(
            "dispcor", True) else 5e-6
        for number, (beam, flux) in wanted.items():
            assert (mine[number].beam if mine[number].beam is not None else number) == beam
            assert np.abs(mine[number].flux - flux).max() < limit * level, (name, number)
        seen += 1
    assert seen >= 2


def test_the_lamp_beside_the_objects_puts_the_sky_lines_right(night):
    """The spectrograph moved 0.6 pixels between the arcs, and the objects 0.2 and 0.4 from
    the first. IRAF writes the shift from the second arc over the one from the first, and
    uses it for both: its sky lines are half a pixel off."""
    run(**cases.CASES["arcfibres"])
    for name in ("obj1", "obj2"):
        mine = fibres(f"{name}.ms.fits")
        wave = mine[2].wavelength
        iraf = theirs("arcfibres", f"{name}.ms.fits")
        for number in (2, 6, 9, 12):
            for line in (5577.3, 6300.3):
                near = np.abs(wave - line) < 14.0

                def centre(flux, near=near, wave=wave, line=line):
                    light = flux[near] - np.median(flux[np.abs(wave - line) < 60.0])
                    return (light * wave[near]).sum() / light.sum()

                assert abs(centre(mine[number].flux) - line) < 0.4, (name, number, line)
                if name == "obj1":
                    assert abs(centre(iraf[number][1]) - line) > 1.5


def test_iraf_loses_the_second_arc_without_savearcs():
    """doarcs takes the arc fibres out after the first arc, and the second has none to be
    shifted by: its spectra are not those of the same reduction with savearcs."""
    kept = theirs("arcfibres", "obj1.ms.fits")
    lost = theirs("noarcs", "obj1.ms.fits")
    assert np.abs(lost[7][1] - kept[7][1]).max() > 0.1 * np.median(kept[7][1])


def test_the_broken_fibre_is_passed_over_and_the_others_keep_their_names(night):
    run(**cases.CASES["all"])
    found = fibres("obj1.ms.fits")
    assert 5 not in found
    assert found[3].title == "galaxy 3"
    from harwood.core import database

    assert {r.aperture for r in database.read_all("arc1.ms", Path("."))} == \
        {1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13}


def test_a_second_run_does_nothing_and_a_lost_spectrum_comes_back(night):
    case = cases.CASES["align"]
    run(**case)
    first = Path("obj2.ms.fits").read_bytes()
    assert "obj1, obj2" in run(**case).data["text"][-1]
    before = fibres("obj2.ms.fits")
    os.remove("obj2.ms.fits")
    assert run(**case).data["text"][-1].endswith("arc1, obj1")
    after = fibres("obj2.ms.fits")
    assert first
    for number, fibre in before.items():
        np.testing.assert_array_equal(fibre.flux, after[number].flux)


def test_the_parts_of_a_fibre_add_up_to_it(night):
    """nsubaps: IRAF stops here, its scombine wanting --renumber."""
    run(**cases.CASES["nosky"])
    whole = fibres("obj1.ms.fits")
    for path in night.glob("*.ms.fits"):
        path.unlink()
    run(**cases.CASES["nosky"], nsubaps=2, redo=True)
    parts = fibres("obj1.ms.fits")
    assert list(parts) == list(whole)
    for number, fibre in whole.items():
        assert np.median(parts[number].flux / fibre.flux) == pytest.approx(1, abs=2e-3)


def test_the_frames_are_only_read(night):
    before = {p.name: p.read_bytes() for p in night.glob("*.fits")}
    run(**cases.CASES["all"])
    for name, data in before.items():
        assert (night / name).read_bytes() == data


@pytest.mark.parametrize("change, said", [
    (dict(apidtable=""), "Which fibres are on the sky"),
    (dict(skyaps="40", skybeams=""), "none of its fibres is on the sky"),
    (dict(arcaps="40"), "no arc fibres"),
    (dict(arcs1=""), "No reference arcs"),
    (dict(fibers=14), "off the frame"),
    (dict(apref="nada"), "not found"),
])
def test_what_cannot_be_done_is_said(night, change, said):
    with pytest.raises((ValueError, FileNotFoundError), match=said):
        run(**cases.COMMON | change)


def test_a_wrong_number_of_fibres_is_a_warning(night):
    result = run(**cases.CASES["noids"] | dict(fibers=11))
    assert len(fibres("obj1.ms.fits")) == 11
    assert not any("were found" in str(w) for w in result.warnings)
    result = run(**cases.CASES["noids"] | dict(fibers=12, minsep=15.0, redo=True))
    assert any("fibres were found on flat, and --fibers is 12" in str(w)
               for w in result.warnings)
