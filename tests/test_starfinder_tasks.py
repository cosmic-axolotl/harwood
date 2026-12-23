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


SV = np.load(HERE / "svpsf.npz")


@pytest.fixture
def svfield_dir(tmp_path, monkeypatch):
    import svfield

    monkeypatch.chdir(tmp_path)
    image = SV["input.image"]
    fits.writeto("field.fits", image)
    fits.writeto("sky.fits", np.full(image.shape, svfield.SKY, np.float32))
    fits.writeto("noise.fits", svfield.noise_map(image))
    return tmp_path


def _svpsf(**kw):
    return tasks.SvpsfExtract().run(**{"image": "field.fits", "psf_size": 33, "nx": 3,
                                       "ny": 2, "nstar": 5, "threshold": 1000,
                                       "output": "sv.fits", **kw})


def test_svpsf_extract_writes_starfinder_s_stack_and_its_regions(svfield_dir):
    r = _svpsf(background="sky.fits")
    assert np.array_equal(fits.getdata("sv.fits"), SV["sv1.stack"])
    t = Table.read("sv.fits", hdu="REGIONS")
    assert list(t["x1"][:3]) == [1, 67, 133] and list(t["x2"][:3]) == [66, 132, 200]
    assert list(t["y1"][::3]) == [1, 86] and list(t["y2"][::3]) == [85, 171]
    assert r.data["regions"] == 6 and not r.warnings


def test_starfinder_with_the_stack_and_image_model(svfield_dir):
    _svpsf(background="sky.fits")
    r = tasks.Starfinder().run(image="field.fits", psf="sv.fits", noise="noise.fits",
                               threshold="5,5", n_iter=1, output="stars.ecsv",
                               stars_image="model.fits")
    t = Table.read("stars.ecsv")
    # The background is estimated here and flat in the gabarito.
    assert abs(r.data["stars"] - SV["sf_overlap.x"].size) < 10
    for x, y, f in zip(*(SV[f"sf_overlap.{k}"][:20] for k in "xyf"), strict=True):
        d = np.hypot(t["x"] - 1 - x, t["y"] - 1 - y)
        assert d.min() < 0.02 and t["flux"][d.argmin()] == pytest.approx(f, rel=0.02)
    tasks.ImageModel().run(stars="stars.ecsv", psf="sv.fits", output="synth.fits",
                           like="field.fits")
    np.testing.assert_allclose(fits.getdata("synth.fits"), fits.getdata("model.fits"),
                               atol=0.1)


def test_svpsf_extract_again_with_the_stars_known(svfield_dir):
    _svpsf(background="sky.fits")
    Table({"x": SV["sf_overlap.x"] + 1.0, "y": SV["sf_overlap.y"] + 1.0,
           "flux": SV["sf_overlap.f"]}).write("known.ecsv")
    _svpsf(background="sky.fits", stars="known.ecsv", known_psf="sv.fits", output="sv2.fits")
    np.testing.assert_allclose(fits.getdata("sv2.fits"), SV["sv_again.stack"], atol=1e-6)


def test_svpsf_extract_finds_background_and_threshold_itself(svfield_dir):
    r = _svpsf(threshold=None)
    assert r.data["regions"] == 6
    # The background estimated takes some of the wings, which moves the normalization: the
    # shapes are what is compared.
    for mine, idl in zip(fits.getdata("sv.fits"), SV["sv1.stack"], strict=True):
        assert np.corrcoef(mine.ravel(), idl.ravel())[0, 1] > 0.999


def test_svpsf_extract_names_the_region_without_stars(svfield_dir):
    with pytest.raises(ValueError, match="no PSF star in region 1, 1"):
        _svpsf(threshold=1e6)


def test_a_stack_of_another_field_is_refused(svfield_dir):
    _svpsf(background="sky.fits")
    fits.writeto("small.fits", SV["input.image"][:100, :100])
    with pytest.raises(ValueError, match="cover 200 x 171"):
        tasks.Starfinder().run(image="small.fits", psf="sv.fits")
