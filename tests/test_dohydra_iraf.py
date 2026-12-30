"""dohydra, doargus and do3fiber against IRAF 2.18's, whole: the frames in, the calibrated
fibres out. The cases are in tests/data/iraf_dohydra (run.py says how they were made)."""

import base64
import importlib.util
import json
import zlib
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from harwood.core import database, spectrum
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_dohydra"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases = _load("hy_cases")
#: Pixels where a sky fibre is at the limit of avsigclip: a hundredth of a count in it, less
#: than the last digits of the wavelengths make, decides whether it is averaged.
EDGE = {("hydra", "obj2"): 477, ("argus", "obj2"): 450}


@cache
def gold():
    return json.loads((HERE / "dohydra.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    folder = tmp_path_factory.mktemp("nights")
    _load("hy_inputs").write(folder)
    return folder


@pytest.fixture
def night(frames, tmp_path, monkeypatch):
    def begin(task):
        for path in (frames / task).iterdir():
            (tmp_path / path.name).write_bytes(path.read_bytes())
        for name, text in cases.REPLACE.items():
            (tmp_path / name).write_text(text, encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        return tmp_path

    return begin


def fibres(path):
    return {a.number: a for a in spectrum.read(path)}


def theirs(case, name):
    """IRAF's spectra by aperture: beam and flux."""
    image = gold()[case]["images"][name]
    data = np.frombuffer(zlib.decompress(base64.b64decode(image["data"])), np.float32)
    data = data.reshape(image["shape"])
    data = data[0] if data.ndim == 3 else data.reshape(-1, data.shape[-1])
    aps = image["aps"] or image["specs"]
    return {int(ap[0]): (int(ap[1]), flux) for ap, flux in zip(aps, data, strict=True)}


@pytest.mark.parametrize("case", [name for name in cases.CASES if name != "arcs"])
def test_a_night_is_irafs(night, case):
    task, given = cases.CASES[case]
    night(task)
    get_task(task).run(**given)
    seen = 0
    for name in gold()[case]["images"]:
        own = name.replace("fibres.dat.ms", ".ms").replace("arc1obj1.ms", "arc1.ms")
        path = Path(own)
        if own.startswith("flat"):
            path = Path(own.replace(".ms", "norm.ms")) if not path.exists() else path
        if own in ("arc2.ms.fits", "part3.ms.fits"):
            continue                # not left behind: only their solutions are
        mine, wanted = fibres(path), theirs(case, name)
        assert list(mine) == list(wanted), name
        level = max(np.median(np.abs(flux)) for _, flux in wanted.values())
        limit = 2e-2 if own.startswith(("arc", "part")) else 5e-6 if own.startswith("flat") \
            else 3e-3
        for number, (beam, flux) in wanted.items():
            assert (mine[number].beam if mine[number].beam is not None else number) == beam
            off = np.abs(mine[number].flux - flux)
            edge = EDGE.get((case, own.removeprefix("sky").split(".")[0]))
            if edge is not None:
                off[edge] = 0.0
            assert off.max() < limit * level, (name, number)
        seen += 1
    assert seen >= 3


def test_the_names_of_the_fibres_come_from_the_header(night):
    task, given = cases.CASES["header"]
    night(task)
    get_task(task).run(**given)
    ids = gold()["header"]["images"]["obj1.ms.fits"]["ids"]
    assert [a.title for a in fibres("obj1.ms.fits").values()] == ids


def test_with_two_arcs_the_lamp_beside_the_star_corrects_both(night):
    """IRAF takes the arc fibres out after the first arc, and the second is used without its
    shift; its record of the first shift is by then written over too. With one arc for each
    object it is right, and so are harwood's two."""
    task, given = cases.CASES["arcs"]
    night(task)
    get_task(task).run(**given)
    for name in ("obj1.ms.fits", "obj2.ms.fits"):
        right = theirs("coude", name)[2][1]
        level = np.median(right)
        inner = slice(20, 480)              # beyond the arc's last lines each arc has its own
        mine = np.abs(fibres(name)[2].flux - right)[inner].max() / level
        iraf = np.abs(theirs("arcs", name)[2][1] - right)[inner].max() / level
        assert mine < 0.06, name
        assert iraf > 4 * mine, name


def test_the_apertures_follow_the_star(night):
    """recenter: the light of a star that moved by most of a pixel is all there."""
    task, given = cases.CASES["coude"]
    night(task)
    get_task(task).run(**given | dict(lower=-2.0, upper=2.0))
    moved = fibres("obj2.ms.fits")[2].flux
    get_task(task).run(**given | dict(lower=-2.0, upper=2.0, recenter=False))
    still = fibres("obj2.ms.fits")[2].flux
    assert np.median(moved) > 1.01 * np.median(still)
    assert not Path("database/apobj2").exists()


def test_what_replaces_an_arc_is_part_of_what_a_spectrum_is_made_from(night):
    task, given = cases.CASES["halves"]
    night(task)
    run = get_task(task).run
    run(**given)
    assert "part1, obj1, obj2" in run(**given).data["text"][-1]
    Path("replace").write_text("part1 part2 2,4,7-9\npart1 arc1 1\n", encoding="utf-8")
    assert "Up to date" not in run(**given).data["text"][-1]


@pytest.mark.parametrize("change, said", [
    (dict(arcreplace="nada"), "nada not found"),
    (dict(arcreplace="fibres.dat"), "not found"),
    (dict(arcreplace="short"), "short: part1 part2"),
    (dict(arcreplace="wrong"), "has none of the fibres 40"),
])
def test_what_cannot_be_replaced_is_said(night, change, said):
    task, given = cases.CASES["halves"]
    night(task)
    Path("short").write_text("part1 part2\n", encoding="utf-8")
    Path("wrong").write_text("part1 part2 40\n", encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError), match=said):
        get_task(task).run(**given | change)


def test_no_arcs_names_the_tasks_own_parameter(night):
    for task, option in (("do3fiber", "--arcs,"), ("doargus", "--arcs1,")):
        night(task)
        with pytest.raises(ValueError, match="No reference arcs") as error:
            get_task(task).run(objects="obj1", apref="flat", fibers=3)
        assert option in str(getattr(error.value, "fix", "")) + str(error.value)


def test_a_reviewed_aperture_is_kept_and_used_again(night, monkeypatch):
    """--edit: apedit's window opens once for each object."""
    opened = []
    cls = type(get_task("apall"))
    real = cls.execute

    def execute(self, params):
        if params.edit:
            opened.append((Path(params.input).stem, params.references))
            params = params.model_copy(update={"edit": False})
        return real(self, params)

    monkeypatch.setattr(cls, "execute", execute)
    task, given = cases.CASES["coude"]
    night(task)
    given = given | dict(edit=True)
    get_task(task).run(**given)
    assert opened == [("obj1", "flat"), ("obj2", "flat")]
    assert Path("database/apobj1").exists()
    first = fibres("obj1.ms.fits")[2].flux
    opened.clear()
    get_task(task).run(**given)
    assert not opened
    Path("obj1.ms.fits").unlink()
    get_task(task).run(**given)
    assert opened == [("obj1", "")]             # from its own apertures
    assert np.abs(fibres("obj1.ms.fits")[2].flux - first).max() < 1e-2 * np.median(first)


def test_a_negative_beam_is_not_extracted(night):
    """t_apall: a fibre the table calls broken, or on nothing, keeps its aperture and has no
    spectrum. Hydra's own headers have beam -1 for them."""
    night("dohydra")
    table = Path("fibres.dat").read_text(encoding="utf-8")
    Path("fibres.dat").write_text(table.replace("7 1 galaxy 7", "7 -1 broken"),
                                  encoding="utf-8")
    result = get_task("apall").run(input="flat.fits", nfind=12, width=5.0, minsep=6.0,
                                   maxsep=13.0, apidtable="fibres.dat", order="decreasing",
                                   output="flat.ms.fits")
    assert 7 not in fibres("flat.ms.fits")
    assert len(fibres("flat.ms.fits")) == 11
    assert result.data["apertures"] == 12


def test_the_width_of_the_lines_goes_from_identify_to_reidentify(night):
    """IRAF keeps it with each line; reidentify centred with 4 pixels whatever it was."""
    task, given = cases.CASES["noarcs"]
    night(task)
    get_task(task).run(**given)
    records = database.read_all("arc1.ms", Path("."))
    assert [r.extra["fwidth"] for r in records] == [3.5] * 3
