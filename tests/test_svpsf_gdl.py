"""A PSF that varies over the field: harwood's svpsf_extract and starfinder with SV_PAR beside
StarFinder's own (1.8.2b run in GDL 1.1.3, tests/data/gdl_starfinder/build_sv.py) on a field
whose PSF widens and leans across it."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from harwood.core.starfinder import arrays, model, psf, starfinder

HERE = Path(__file__).parent / "data" / "gdl_starfinder"
GOLD = np.load(HERE / "svpsf.npz")
sys.path.insert(0, str(HERE))
import svfield  # noqa: E402

IMAGE = GOLD["input.image"]
SKY = np.full(IMAGE.shape, svfield.SKY, np.float32)
STACK = GOLD["sv1.stack"]
IDL_BOUNDS = {k: GOLD[f"sv1.{k}"] for k in ("lx", "ux", "ly", "uy")}


def bounds(overlap):
    lx, ux = arrays.array_partition(svfield.SX, svfield.NX, overlap=overlap)
    ly, uy = arrays.array_partition(svfield.SY, svfield.NY, overlap=overlap)
    return {"lx": lx, "ux": ux, "ly": ly, "uy": uy}


def extract(threshold=1000, nx=3, ny=2, **kw):
    return psf.svpsf_extract(IMAGE, SKY, threshold, nx, ny, 33, **{"nstar": 5, **kw})


CASES = {
    "sv1": dict(searchbox=9, smoothbox=1),
    "sv_options": dict(satur_lev=15000, norm_rad=2, noise_level=np.float32(25),
                       ccthreshold=1e-4, smoothbox=1),
    "sv_defaults": dict(nx=1, ny=1),
}


@pytest.mark.parametrize("case", list(CASES))
def test_svpsf_extract_is_the_same_to_the_bit(case):
    e = extract(overlap=False, **CASES[case])
    # IDL drops the last dimension when it is 1.
    assert np.array_equal(e.stack, GOLD[f"{case}.stack"].reshape(e.stack.shape))
    for k, v in e.sv_par.items():
        assert np.array_equal(v, GOLD[f"{case}.{k}"])


def test_a_region_without_stars_is_named_as_idl_does():
    """The defaults on this field: IDL stops with the same words."""
    with pytest.raises(psf.NoStarInRegion, match="No star in sub-region 0, 1"):
        extract()


def run(sv, p=STACK, **kw):
    return starfinder.starfinder(IMAGE, p, [5.0, 5.0], 0.7, sv_par=sv, background=SKY,
                                 rel_threshold=True, pre_smooth=True,
                                 noise_std=svfield.noise_map(IMAGE), correl_mag=2, **kw)


@pytest.mark.parametrize("case", ["sf_idl", "sf_overlap", "sf_deblend"])
def test_starfinder_with_a_stack_finds_the_same_stars(case):
    kw = {"n_iter": 2, "deblend": True, "deblost": True} if case == "sf_deblend" else {}
    r = run(IDL_BOUNDS if case == "sf_idl" else bounds(True), **kw)
    assert r.x.size == GOLD[f"{case}.x"].size
    np.testing.assert_allclose(r.x, GOLD[f"{case}.x"], rtol=0, atol=1e-4)
    np.testing.assert_allclose(r.y, GOLD[f"{case}.y"], rtol=0, atol=1e-4)
    np.testing.assert_allclose(r.f, GOLD[f"{case}.f"], rtol=1e-5)
    np.testing.assert_allclose(r.c, GOLD[f"{case}.c"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(r.sigma_f, GOLD[f"{case}.sf"], rtol=1e-3)
    np.testing.assert_allclose(r.stars[::4, ::4], GOLD[f"{case}.stars"], atol=0.05)


@pytest.mark.parametrize("case, known, p, sv", [("sv_again", "sf_overlap", STACK, True),
                                                ("sv_from2d", "sf_2d", STACK[1], False)])
def test_the_stack_made_again_without_the_neighbours(case, known, p, sv):
    """From the stars IDL found, not found again: with one PSF for this field (sf_2d) the
    residuals of the bright stars sit at the threshold, and IDL itself finds one star more or
    fewer when the image changes in its last bit."""
    x, y, f = (GOLD[f"{known}.{k}"] for k in "xyf")
    sv_in = bounds(True) if sv else None
    stars = model.image_model(x, y, f, svfield.SX, svfield.SY, p, **(sv_in or {}))
    e = extract(x_stars=x, y_stars=y, fluxes=f, stars=stars, psf_stars=p, sv_par_in=sv_in)
    np.testing.assert_allclose(e.stack, GOLD[f"{case}.stack"], rtol=0, atol=1e-6)


def test_a_stack_needs_its_bounds():
    with pytest.raises(ValueError, match="bounds"):
        run(None)


@pytest.mark.parametrize("position", [65.0, 65.3, 131.9, 199.0])
def test_every_position_has_its_own_region(position):
    """IDL's SVPSF_EXTRACT returns bounds that leave the last pixel of each region out of
    all: PICK_REGION then gives another region's number. The /OVERLAP bounds do not."""
    b = bounds(True)
    expected = min(int(position // (svfield.SX // 3)), 2)
    assert arrays.pick_region(b["lx"], b["ux"], b["ly"], b["uy"], position, 20) == expected
    b = bounds(False)
    assert arrays.pick_region(b["lx"], b["ux"], b["ly"], b["uy"], position, 20) != expected
