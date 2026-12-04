"""The daophot tasks against IRAF's own output.

tests/data/iraf_daophot holds what IRAF 2.18's daophot wrote:

- dtest.*: IRAF's daotest on its test frame, which harwood bundles, so the whole
  chain -- daofind to addstar -- is held to IRAF's log row by row and the PSF,
  subtracted and added images pixel by pixel wherever the suite runs;
- m92010.pars: setimpars' file, read and written back byte for byte;
- the rest: the M92 frame of the phot exercise (skipped when it is not installed)
  through pstselect, psf (in batch and from IRAF's cursor file k1.cur), group,
  grpselect, pfmerge, nstar, allstar, substar, addstar and daoedit, with the
  parameters of the IRAF runs. Text files are compared line for line, but for the
  #K lines naming the host, user, date and time; images by the SHA-256 of their
  pixels (images.json), which IRAF and harwood must share to the bit.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core.registry import get_task

DATA = Path(__file__).parent / "data" / "iraf_daophot"
PHOT = Path(os.environ.get("HARWOOD_TEST_DATA", "~/iraf/exercises")).expanduser() / "phot"
M92 = PHOT / "m92010.fits"
SKIP = ("#K IRAF", "#K USER", "#K HOST", "#K DATE", "#K TIME")
#: run.py's datapars for the psf and pstselect runs
DATAPARS = dict(fwhmpsf=2.5, sigma=3.5, datamax=9000.0, datamin=10.0, readnoise=6.5,
                epadu=14.0)
RADII = dict(psfrad=9.0, fitrad=2.5)

needs_m92 = pytest.mark.skipif(not M92.exists(), reason=f"IRAF tutorial data not under {PHOT}")


def lines(path):
    return [line.rstrip() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if not line.startswith(SKIP)]


def same_file(ours, iraf):
    a, b = lines(ours), lines(DATA / iraf)
    assert len(a) == len(b), f"{ours}: {len(a)} lines, IRAF {len(b)}"
    for n, (x, y) in enumerate(zip(a, b, strict=True), start=1):
        assert x == y, f"{ours}:{n}\n  harwood {x!r}\n  IRAF    {y!r}"


def digest(path):
    d = fits.getdata(path)
    big = d.astype(d.dtype.newbyteorder(">"))
    return d.dtype.str, hashlib.sha256(big.tobytes()).hexdigest()


def same_image(ours, key):
    ref = json.loads((DATA / "images.json").read_text())[key]
    dtype, sha = digest(ours)
    assert dtype == ref["dtype"]
    assert sha == ref["sha256"], f"{ours}: pixels differ from IRAF's {key}"


def say(result):
    return [line.rstrip() for line in "\n".join(result.stdout).splitlines()]


@pytest.fixture
def m92(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(M92, "m92010.fits")
    for name in ("m.mag", "m.pst", "q_g2.psf.fits", "k1.cur", "e1.cur", "e2.cur"):
        shutil.copy(DATA / name, name)
    return tmp_path


# ----------------------------------------------------------------- self-contained


def test_daotest_is_iraf_s_daotest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    get_task("daotest").run({"imname": "dtest"})

    def section(log, title):
        out, on = [], False
        for line in log:
            if line.startswith("TESTING THE"):
                on = line.startswith(title)
                continue
            if on and line and not line.startswith("#") and line.lstrip()[:1] in "0123456789-":
                out.append(line.rstrip())
        return out

    iraf = (DATA / "dtest.log").read_text(encoding="utf-8").splitlines()
    ours = Path("dtest.log").read_text(encoding="utf-8").splitlines()
    for task in ("DAOFIND", "PHOT", "PSTSELECT", "PSF", "PEAK", "GROUP", "GRPSELECT",
                 "NSTAR", "ALLSTAR", "SUBSTAR", "ADDSTAR"):
        title = f"TESTING THE {task} TASK"
        a, b = section(ours, title), section(iraf, title)
        if task == "ALLSTAR" and len(b) == 2 * len(a):
            b = b[:len(a)]          # IRAF's log lists the .als twice
        assert a == b, task
    for ours_name, iraf_name in (("dtest.psf.fits", "dtest.psf.1.fits"),
                                 ("dtest.sub.fits", "dtest.sub.1.fits"),
                                 ("dtest.add.fits", "dtest.add.1.fits")):
        assert np.array_equal(fits.getdata(ours_name), fits.getdata(DATA / iraf_name)), \
            ours_name


def test_setimpars_reads_and_writes_iraf_s_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "harwood.yaml").write_text("params: {}\n", encoding="utf-8")
    shutil.copy(DATA / "dtest.psf.1.fits", "m92010.fits")
    get_task("setimpars").run({"image": "m92010.fits", "restore": False, "update": False,
                               "parfile": str(DATA / "m92010.pars")})
    get_task("setimpars").run({"image": "m92010.fits", "restore": False, "update": True})
    assert Path("m92010.pars").read_text() == (DATA / "m92010.pars").read_text()


# ------------------------------------------------------------------------- M92


@needs_m92
def test_pstselect(m92):
    get_task("pstselect").run({"image": "m92010.fits", "photfile": "m.mag",
                               "pstfile": "h.pst", "maxnpsf": 25, **DATAPARS, **RADII})
    same_file("h.pst", "m.pst")


@needs_m92
def test_psf_gauss_varying_quadratically(m92):
    r = get_task("psf").run({"image": "m92010.fits", "photfile": "m.mag", "pstfile": "m.pst",
                             "psfimage": "q_g2.psf", "opstfile": "q_g2.pso",
                             "groupfile": "q_g2.psg", "function": "gauss", "varorder": 2,
                             **DATAPARS, **RADII})
    same_file("q_g2.pso", "q_g2.pso")
    same_file("q_g2.psg", "q_g2.psg")
    assert say(r) == lines(DATA / "q_g2.log")
    assert np.array_equal(fits.getdata("q_g2.psf.fits"), fits.getdata(DATA / "q_g2.psf.fits"))


@needs_m92
def test_psf_from_iraf_s_cursor_file(m92):
    r = get_task("psf").run({"image": "m92010.fits", "photfile": "m.mag",
                             "psfimage": "k_k1.psf", "opstfile": "k_k1.pso",
                             "groupfile": "k_k1.psg", "icommands": "k1.cur", "fwhmpsf": 2.5,
                             **RADII})
    same_file("k_k1.pso", "k_k1.pso")
    same_file("k_k1.psg", "k_k1.psg")
    assert np.array_equal(fits.getdata("k_k1.psf.fits"), fits.getdata(DATA / "k_k1.psf.fits"))
    assert say(r) == lines(DATA / "k_k1.log")


@needs_m92
def test_group_grpselect_and_nstar(m92):
    r = get_task("group").run({"image": "m92010.fits", "photfile": "m.mag",
                               "psfimage": "q_g2.psf", "groupfile": "g_g2.grp", **RADII})
    same_file("g_g2.grp", "g_g2.grp")
    assert say(r) == lines(DATA / "g_g2.log")
    get_task("grpselect").run({"ingroupfile": "g_g2.grp", "outgroupfile": "i_sel.grp",
                               "min_group": 2, "max_group": 4})
    same_file("i_sel.grp", "i_sel.grp")
    r = get_task("nstar").run({"image": "m92010.fits", "groupfile": "g_g2.grp",
                               "psfimage": "q_g2.psf", "nstarfile": "n_g2.nst", **RADII})
    same_file("n_g2.nst", "n_g2.nst")
    assert say(r) == lines(DATA / "n_g2.log")


@needs_m92
def test_allstar_substar_and_pfmerge(m92):
    r = get_task("allstar").run({"image": "m92010.fits", "photfile": "m.mag",
                                 "psfimage": "q_g2.psf", "allstarfile": "a_g2.als",
                                 "rejfile": "a_g2.arj", "subimage": "a_g2.sub", **RADII})
    same_file("a_g2.als", "a_g2.als")
    same_file("a_g2.arj", "a_g2.arj")
    assert say(r) == lines(DATA / "a_g2.log")
    same_image("a_g2.sub.fits", "a_g2.sub.fits")
    shutil.copy(DATA / "n_g2.nst", "n_g2.nst")
    get_task("pfmerge").run({"inphotfiles": ["a_g2.als", "n_g2.nst"],
                             "outphotfile": "i_merge.als"})
    same_file("i_merge.als", "i_merge.als")
    r = get_task("substar").run({"image": "m92010.fits", "photfile": "a_g2.als",
                                 "psfimage": "q_g2.psf", "subimage": "s_g2", **RADII})
    assert say(r) == lines(DATA / "s_g2.log")
    same_image("s_g2.fits", "s_g2.fits")


@needs_m92
def test_addstar_with_iraf_s_random_numbers(m92):
    r = get_task("addstar").run({"image": "m92010.fits", "psfimage": "q_g2.psf",
                                 "addimage": "d_r0", "minmag": 12.0, "maxmag": 16.0,
                                 "nstar": 30, "seed": 0, "epadu": 14.0, **RADII})
    same_file("d_r0.art", "d_r0.art")
    assert say(r) == lines(DATA / "d_r0.log")
    same_image("d_r0.fits", "d_r0.fits")


@needs_m92
@pytest.mark.parametrize("case", ["e1", "e2"])
def test_daoedit(m92, case):
    cursor = f"{case}.cur"
    if case == "e1":        # IRAF stops at the star off the image; harwood warns, goes on
        keep = Path(cursor).read_text().splitlines()[:24] + ["q"]
        Path(cursor).write_text("\n".join(keep) + "\n")
    r = get_task("daoedit").run({"image": "m92010.fits", "icommands": cursor})
    want = lines(DATA / f"{case}.log")
    if case == "e1":
        assert len(r.warnings) == 1
        want = want + ["     3.84  297.51      41.9     6.60    1.41    -11.4   INDEF"]
        # IRAF shows daophot's centerpars, whose default is none; harwood's phot is
        # apphot's, which centroids by default, and daoedit shows what it will use.
        want[want.index('calgorithm = "none"')] = 'calgorithm = "centroid"'
    assert say(r) == want
