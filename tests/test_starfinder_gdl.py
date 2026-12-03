"""StarFinder against StarFinder: harwood's port beside the IDL code's own answers (StarFinder
1.8.2b run in GDL 1.1.3) on the synthetic field of tests/data/gdl_starfinder (field.py, made
for this; build.py froze the answers into starfinder.npz).

Most of it is the same to the last bit: the background, the PSF extracted, its smoothing, the
histogram of the noise, the bad pixels replaced, the pairs of two lists. Where a fit iterates
(the stars' positions and fluxes, the noise's Gaussian, the rotation between lists) float
rounding in the sums of the normal equations leaves differences of a few 1e-7 relative.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from harwood.core.starfinder import arrays, lists, noise, psf, search, starfinder

HERE = Path(__file__).parent / "data" / "gdl_starfinder"
GOLD = np.load(HERE / "starfinder.npz")
sys.path.insert(0, str(HERE))
from field import UPPER, noise_map  # noqa: E402

IMAGE = GOLD["input.image"]
PSF = GOLD["input.psf"]
NOISE = noise_map(IMAGE)


def gold(case, name):
    return GOLD[f"{case}.{name}"]


def test_background_is_the_same_to_the_bit():
    b2 = search.image_background(IMAGE, 33, cubic=True)
    assert np.array_equal(b2, gold("background", "b2"))
    b3 = search.estimate_background(IMAGE, 24, sky_median=True, cubic=True)
    assert np.array_equal(b3, gold("background", "b3"))


@pytest.mark.parametrize("nterms", [3, 6])
def test_noise_histogram_is_the_same_and_its_gaussian_too(nterms):
    case = f"noise{nterms}"
    e = noise.gauss_noise_std(IMAGE, nterms=nterms)
    assert np.array_equal(e.h, gold(case, "h"))
    assert np.array_equal(e.v, gold(case, "v"))
    assert np.array_equal(e.vmean, gold(case, "vm"))
    assert e.std == pytest.approx(float(gold(case, "std")), rel=1e-5)
    np.testing.assert_allclose(e.coeff, gold(case, "coeff"), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("avgtype", [0, 2])
def test_psf_extract_is_the_same_to_the_bit(avgtype):
    case = f"psf_extract{avgtype}"
    e = psf.psf_extract(gold(case, "in.xs"), gold(case, "in.ys"), IMAGE, 64, n_fwhm_back=9,
                        n_fwhm_fit=2, upper_level=gold(case, "in.up"), rad_norm=1.0,
                        avgtype=avgtype)
    assert e.psf_fwhm == gold(case, "psf_fwhm")
    assert np.array_equal(e.psf, gold(case, "psf_e"))
    if avgtype == 2:
        assert np.array_equal(e.background, gold(case, "background"))


def test_halo_smooth_is_the_same_to_the_bit():
    h = psf.halo_smooth(PSF, 16, r_width=8, a_width=np.float32(22.5) * np.float32(np.pi)
                        / np.float32(180.), r_exp=2, a_exp=3)
    assert np.array_equal(h, gold("halo_smooth", "h"))


def _starfinder(**kw):
    return starfinder.starfinder(IMAGE, PSF, [3.0], 0.7, back_box=32, cubic=-0.5,
                                 rel_threshold=True, pre_smooth=True, noise_std=NOISE,
                                 correl_mag=2, min_distance=1.0, **kw)


CASES = {
    "starfinder1": {},
    "starfinder2": {"n_iter": 2, "deblend": True, "deblost": True},
    "starfinder_bad": {"n_iter": 2, "x_bad": GOLD["starfinder_bad.in.xb"],
                       "y_bad": GOLD["starfinder_bad.in.yb"]},
}


@pytest.mark.parametrize("case", list(CASES))
def test_starfinder_finds_the_same_stars_in_the_same_order(case):
    r = _starfinder(**CASES[case])
    assert r.x.size == gold(case, "x").size
    np.testing.assert_allclose(r.x, gold(case, "x"), rtol=0, atol=1e-4)
    np.testing.assert_allclose(r.y, gold(case, "y"), rtol=0, atol=1e-4)
    np.testing.assert_allclose(r.f, gold(case, "f"), rtol=1e-5)
    np.testing.assert_allclose(r.c, gold(case, "c"), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(r.sigma_x, gold(case, "sx"), rtol=1e-3)
    np.testing.assert_allclose(r.sigma_y, gold(case, "sy"), rtol=1e-3)
    np.testing.assert_allclose(r.sigma_f, gold(case, "sf"), rtol=1e-3)


def test_deblending_splits_what_starfinders_code_means_to():
    """StarFinder 1.8.2b fits the brightest star where the new component of a blend should be
    (starfinder.DEBLEND_LAST_ENTRY_BUG); the gabarito ran with that fixed, and splits."""
    assert (gold("starfinder2", "c") == -1).sum() > 0
    assert gold("starfinder2", "x").size > gold("starfinder1", "x").size


def test_compare_lists_and_match_coord():
    x1, y1 = GOLD["lists.in.x1"], GOLD["lists.in.y1"]
    x2, y2 = GOLD["lists.in.x2"], GOLD["lists.in.y2"]
    c = lists.compare_lists(x1, y1, x2, y2, max_distance=2.0)
    assert np.array_equal(c.sub1c, gold("lists", "s1"))
    assert np.array_equal(c.sub2c, gold("lists", "s2"))
    x2rt, y2rt, origin, angle = lists.match_coord(x1, y1, x2, y2, GOLD["lists.in.xr"],
                                                  GOLD["lists.in.yr"])
    np.testing.assert_allclose(origin, gold("lists", "origin"), atol=1e-4)
    assert angle == pytest.approx(float(gold("lists", "angle")), abs=1e-6)
    np.testing.assert_allclose(x2rt, gold("lists", "x2rt"), atol=1e-3)
    np.testing.assert_allclose(y2rt, gold("lists", "y2rt"), atol=1e-3)


def test_replace_pix_is_the_same_to_the_bit():
    r = arrays.replace_pix(IMAGE, GOLD["replace_pix.in.bx"], GOLD["replace_pix.in.by"])
    assert np.array_equal(r, gold("replace_pix", "r"))


def test_field_saturates_where_the_psf_stars_are():
    assert (IMAGE >= UPPER).sum() > 0
