"""The starfinder package's tasks: XStarFinder's steps from the command line, on the synthetic
field of tests/data/gdl_starfinder -- and what they write is what StarFinder's IDL code gives
for the same call (the answers frozen in starfinder.npz), the coordinates 1-based."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from harwood.tasks import starfinder as tasks

HERE = Path(__file__).parent / "data" / "gdl_starfinder"
GOLD = np.load(HERE / "starfinder.npz")
sys.path.insert(0, str(HERE))
from field import noise_map  # noqa: E402


@pytest.fixture
def field(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    image = GOLD["input.image"]
    fits.writeto("field.fits", image)
    fits.writeto("psf.fits", GOLD["input.psf"])
    fits.writeto("noise.fits", noise_map(image))
    xs, ys = GOLD["psf_extract2.in.xs"], GOLD["psf_extract2.in.ys"]
    Table({"x": xs + 1.0, "y": ys + 1.0}).write("psfstars.coo", format="ascii.ecsv")
    return tmp_path


def test_psf_extract_writes_starfinder_s_psf(field):
    r = tasks.PsfExtract().run(image="field.fits", stars="psfstars.coo", psf_size=64,
                               upper_level=float(GOLD["psf_extract2.in.up"]), boxsize=0,
                               output="psf_e.fits", background="bg.fits")
    assert np.array_equal(fits.getdata("psf_e.fits"), GOLD["psf_extract2.psf_e"])
    assert np.array_equal(fits.getdata("bg.fits"), GOLD["psf_extract2.background"])
    assert r.data["saturated"] == 2
    assert fits.getheader("psf_e.fits")["PSFFWHM"] == pytest.approx(
        float(GOLD["psf_extract2.psf_fwhm"]))


def test_psf_extract_combines_by_the_mean_when_asked(field):
    tasks.PsfExtract().run(image="field.fits", stars="psfstars.coo", psf_size=64,
                           upper_level=float(GOLD["psf_extract0.in.up"]), boxsize=0,
                           combine="mean", output="psf_e.fits")
    assert np.array_equal(fits.getdata("psf_e.fits"), GOLD["psf_extract0.psf_e"])


def test_psf_extract_moves_each_star_to_its_maximum_as_a_click_does(field):
    """The fourth star's brightest pixel is one to the right of where it is rounded to."""
    r = tasks.PsfExtract().run(image="field.fits", stars="psfstars.coo", psf_size=64,
                               output="psf_e.fits")
    assert r.data["stars"] == 4
    assert not np.array_equal(fits.getdata("psf_e.fits"), GOLD["psf_extract2.psf_e"])


def test_psf_extract_asks_for_the_size(field):
    with pytest.raises(ValueError, match="side of the PSF"):
        tasks.PsfExtract().run(image="field.fits", stars="psfstars.coo")


def test_starfinder_writes_starfinder_s_stars_one_based(field):
    r = tasks.Starfinder().run(image="field.fits", psf="psf.fits", noise="noise.fits",
                               threshold="3", n_iter=1, output="stars.ecsv",
                               stars_image="model.fits", residual="resid.fits")
    t = Table.read("stars.ecsv")
    assert r.data["stars"] == len(t) == GOLD["starfinder1.x"].size
    np.testing.assert_allclose(t["x"], GOLD["starfinder1.x"] + 1.0, atol=1e-4)
    np.testing.assert_allclose(t["y"], GOLD["starfinder1.y"] + 1.0, atol=1e-4)
    np.testing.assert_allclose(t["flux"], GOLD["starfinder1.f"], rtol=1e-5)
    np.testing.assert_allclose(t["correlation"], GOLD["starfinder1.c"], atol=1e-6)
    model = fits.getdata("model.fits")
    assert model.shape == GOLD["input.image"].shape and model.max() > 0
    assert abs(float(np.median(fits.getdata("resid.fits")))) < 5


def test_starfinder_deblends(field):
    tasks.Starfinder().run(image="field.fits", psf="psf.fits", noise="noise.fits",
                           threshold="3", deblend=True, deblost=True, output="stars.ecsv")
    t = Table.read("stars.ecsv")
    assert len(t) == GOLD["starfinder2.x"].size
    np.testing.assert_allclose(t["flux"], GOLD["starfinder2.f"], rtol=1e-5)
    assert (t["correlation"] == -1).sum() == (GOLD["starfinder2.c"] == -1).sum()


def test_starfinder_takes_the_noise_from_the_image_when_none_is_given(field):
    r = tasks.Starfinder().run(image="field.fits", psf="psf.fits", threshold="3",
                               n_iter=1, output="stars.ecsv")
    assert r.steps[0].measured["Gaussian sigma"] == f"{float(GOLD['noise3.std']):.4g}"
    assert r.data["stars"] > 0


def test_starfinder_refuses_a_threshold_that_is_not_numbers(field):
    with pytest.raises(ValueError, match="not a list of numbers"):
        tasks.Starfinder().run(image="field.fits", psf="psf.fits", threshold="three")


def test_gauss_noise_std_finds_starfinder_s_sigma_and_writes_the_map(field):
    r = tasks.GaussNoiseStd().run(image="field.fits", output="n.fits", gain=2.0)
    assert r.data["sigma"] == pytest.approx(float(GOLD["noise3.std"]), rel=1e-5)
    n = fits.getdata("n.fits")
    assert n.min() >= r.data["sigma"] * 0.999 and n.max() > 2 * r.data["sigma"]


def test_image_background_is_starfinder_s(field):
    tasks.ImageBackground().run(image="field.fits", output="b.fits", step=24,
                                sky_median=True)
    assert np.array_equal(fits.getdata("b.fits"), GOLD["background.b3"])


def test_halo_smooth_is_starfinder_s(field):
    tasks.HaloSmooth().run(psf="psf.fits", output="h.fits", radius=16, r_width=8)
    assert np.array_equal(fits.getdata("h.fits"), GOLD["halo_smooth.h"])


def test_replace_pix_takes_one_based_pixels(field):
    bx, by = GOLD["replace_pix.in.bx"], GOLD["replace_pix.in.by"]
    Table({"x": bx + 1.0, "y": by + 1.0}).write("bad.coo", format="ascii.ecsv")
    r = tasks.ReplacePix().run(image="field.fits", output="fixed.fits", pixels="bad.coo")
    assert r.data["replaced"] == bx.size
    assert np.array_equal(fits.getdata("fixed.fits"), GOLD["replace_pix.r"])


def test_compare_lists_and_match_coord_are_starfinder_s(field):
    for name in ("1", "2"):
        Table({"x": GOLD[f"lists.in.x{name}"] + 1.0, "y": GOLD[f"lists.in.y{name}"] + 1.0}
              ).write(f"l{name}.coo", format="ascii.ecsv")
    Table({"x": GOLD["lists.in.xr"] + 1.0, "y": GOLD["lists.in.yr"] + 1.0}
          ).write("ref.coo", format="ascii.ecsv")
    r = tasks.CompareLists().run(list1="l1.coo", list2="l2.coo", max_distance=2.0,
                                 output="pairs.ecsv")
    t = Table.read("pairs.ecsv")
    assert r.data["pairs"] == GOLD["lists.s1"].size
    assert list(t["id1"]) == list(GOLD["lists.s1"] + 1)
    assert list(t["id2"]) == list(GOLD["lists.s2"] + 1)
    tasks.MatchCoord().run(list1="l1.coo", list2="l2.coo", refstars="ref.coo",
                           output="matched.ecsv")
    m = Table.read("matched.ecsv")
    np.testing.assert_allclose(m["x"], GOLD["lists.x2rt"] + 1.0, atol=1e-3)
    np.testing.assert_allclose(m["y"], GOLD["lists.y2rt"] + 1.0, atol=1e-3)


def test_image_model_puts_the_stars_back(field):
    tasks.Starfinder().run(image="field.fits", psf="psf.fits", noise="noise.fits",
                           threshold="3", n_iter=1, output="stars.ecsv",
                           stars_image="model.fits")
    tasks.ImageModel().run(stars="stars.ecsv", psf="psf.fits", output="synth.fits",
                           like="field.fits")
    np.testing.assert_allclose(fits.getdata("synth.fits"), fits.getdata("model.fits"),
                               atol=1e-3 * float(fits.getdata("model.fits").max()))
