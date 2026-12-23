"""What XStarFinder's window does after the first pass -- the PSF made again with the stars
known, its support cut -- as harwood's tasks do it, against StarFinder's IDL run in GDL
(tests/data/gdl_starfinder/build_window.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from harwood.tasks import starfinder as tasks

HERE = Path(__file__).parent / "data" / "gdl_starfinder"
GOLD = np.load(HERE / "starfinder.npz")
WINDOW = np.load(HERE / "window.npz")


@pytest.fixture
def field(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fits.writeto("field.fits", GOLD["input.image"])
    fits.writeto("psf.fits", GOLD["input.psf"])
    fits.writeto("bg.fits", GOLD["psf_extract2.background"])
    Table({"x": GOLD["starfinder1.x"].astype(float) + 1,
           "y": GOLD["starfinder1.y"].astype(float) + 1,
           "flux": GOLD["starfinder1.f"].astype(float)}).write("stars.ecsv")
    return tmp_path


@pytest.mark.parametrize("case", ["again", "again_sat"])
def test_the_psf_made_again_with_the_stars_known(field, case):
    source = WINDOW if case == "again" else GOLD
    prefix = "again.in" if case == "again" else "psf_extract2.in"
    Table({"x": source[f"{prefix}.xs"] + 1.0,
           "y": source[f"{prefix}.ys"] + 1.0}).write("use.ecsv")
    upper = {} if case == "again" else {"upper_level": float(GOLD["psf_extract2.in.up"])}
    r = tasks.PsfExtract().run(image="field.fits", stars="use.ecsv", psf_size=64, boxsize=0,
                               known="stars.ecsv", known_psf="psf.fits",
                               known_background="bg.fits", output="again.fits", **upper)
    assert np.array_equal(fits.getdata("again.fits"), WINDOW[f"{case}.psf_e"])
    assert r.data["fwhm"] == pytest.approx(float(WINDOW[f"{case}.psf_fwhm"]))


def test_known_goes_with_its_psf_and_without_secondary(field):
    Table({"x": [50.0], "y": [50.0]}).write("use.ecsv")
    with pytest.raises(ValueError, match="go together"):
        tasks.PsfExtract().run(image="field.fits", stars="use.ecsv", psf_size=64,
                               known="stars.ecsv")
    with pytest.raises(ValueError, match="among the stars known"):
        tasks.PsfExtract().run(image="field.fits", stars="use.ecsv", psf_size=64,
                               known="stars.ecsv", known_psf="psf.fits",
                               secondary="stars.ecsv")


def test_the_support_is_ximage_support_s(field):
    thr = float(WINDOW["support.in.thr"])
    run = tasks.ImageSupport().run
    run(psf="psf.fits", output="a.fits", radius=12)
    run(psf="psf.fits", output="b.fits", threshold=thr)
    run(psf="psf.fits", output="c.fits", radius=12, threshold=thr, normalize=True)
    for name in "abc":
        assert np.array_equal(fits.getdata(f"{name}.fits"), WINDOW[f"support.{name}"]), name


def test_the_support_refuses_what_would_leave_nothing(field):
    with pytest.raises(ValueError, match="nothing to do"):
        tasks.ImageSupport().run(psf="psf.fits", output="a.fits")
    with pytest.raises(ValueError, match="above the PSF's peak"):
        tasks.ImageSupport().run(psf="psf.fits", output="a.fits", threshold=10.0)


def test_halo_smooth_normalizes_when_asked(field):
    tasks.HaloSmooth().run(psf="psf.fits", output="h.fits", radius=16)
    tasks.HaloSmooth().run(psf="psf.fits", output="n.fits", radius=16, normalize=True)
    h, n = fits.getdata("h.fits"), fits.getdata("n.fits")
    # IDL adds in single precision
    assert float(n.sum(dtype=float)) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(n, h / h.sum(dtype=float), rtol=1e-5)


def test_the_pairs_carry_both_fluxes(field):
    t = Table.read("stars.ecsv")
    t["flux"] = t["flux"] * 2
    t[::-1].write("other.ecsv")
    tasks.CompareLists().run(list1="stars.ecsv", list2="other.ecsv", output="pairs.ecsv")
    p = Table.read("pairs.ecsv")
    np.testing.assert_allclose(p["flux2"], 2 * p["flux1"])
