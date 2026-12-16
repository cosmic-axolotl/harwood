"""ccdproc on a frame written as a cube one plane deep (NAXIS3 = 1, as SOAR's
Goodman writes them), with calibrations of either shape. IRAF 2.18's ccdproc,
run on a Goodman acquisition frame with a 2-D zero and flat, corrects the plane
and writes [nx,ny,1]; harwood's output matched it pixel for pixel (2026-12-06).
A real cube is refused with the way out.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

import harwood


def _write(path, data, kind):
    fits.PrimaryHDU(data, fits.Header({"IMAGETYP": kind})).writeto(path)


@pytest.mark.parametrize("cal_planes", [False, True])
def test_a_one_plane_cube_is_corrected_and_stays_one(tmp_path, cal_planes):
    y, x = np.indices((20, 30))
    obj = (1000 + 5 * x + 3 * y).astype(np.float32)
    zero = np.full_like(obj, 470.0)
    flat = (1 + 0.3 * np.sin(x / 3.0) * np.cos(y / 4.0)).astype(np.float32)
    shape = (lambda a: a[np.newaxis]) if cal_planes else (lambda a: a)
    _write(tmp_path / "cube.fits", obj[np.newaxis], "object")
    _write(tmp_path / "plane.fits", obj, "object")
    _write(tmp_path / "zero.fits", shape(zero), "zero")
    _write(tmp_path / "flat.fits", shape(flat), "flat")
    common = dict(overscan=False, trim=False, fixpix=False, zerocor=True, darkcor=False,
                  flatcor=True, zero=str(tmp_path / "zero.fits"),
                  flat=str(tmp_path / "flat.fits"))
    harwood.run("ccdproc", input=[str(tmp_path / "cube.fits")],
                output=str(tmp_path / "out_cube.fits"), **common)
    harwood.run("ccdproc", input=[str(tmp_path / "plane.fits")],
                output=str(tmp_path / "out_plane.fits"), **common)
    cube = fits.getdata(tmp_path / "out_cube.fits")
    plane = fits.getdata(tmp_path / "out_plane.fits")
    assert cube.shape == (1, 20, 30)
    assert np.array_equal(cube[0], plane)


def test_a_real_cube_is_refused_with_the_way_out(tmp_path):
    _write(tmp_path / "cube.fits", np.ones((3, 20, 30), np.float32), "object")
    _write(tmp_path / "zero.fits", np.zeros((20, 30), np.float32), "zero")
    with pytest.raises(ValueError, match="30x20x3; ccdproc corrects planes") as error:
        harwood.run("ccdproc", input=[str(tmp_path / "cube.fits")],
                    output=str(tmp_path / "out.fits"), overscan=False, trim=False,
                    zerocor=True, zero=str(tmp_path / "zero.fits"))
    assert "cube.fits[*,*,1]" in error.value.fix


def test_a_combined_flat_s_ccdmean_is_the_seven_digit_real_iraf_writes(tmp_path):
    """ic_scale sums the inputs' CCDMEAN in reals and imaddr writes seven digits;
    ccdproc divides by that card's text. Kept in double (15648.062051672752 for
    the KPNO 0.9m flats of 2004-10-23), it changed the last bit of 4.18 million of
    the 4.18 million pixels of each M15 frame against IRAF 2.18's."""
    rng = np.random.default_rng(3)
    names = []
    for k, (level, mean) in enumerate([(15604.0, 15626.12), (15730.0, 15650.37),
                                       (15720.0, 15677.81)]):
        data = (level + rng.normal(0, 50, (20, 30))).astype(np.float32)
        header = fits.Header({"IMAGETYP": "flat", "CCDMEAN": mean, "EXPTIME": 5.0})
        fits.PrimaryHDU(data, header).writeto(tmp_path / f"f{k}.fits")
        names.append(str(tmp_path / f"f{k}.fits"))
    harwood.run("flatcombine", input=names, output=str(tmp_path / "Flat.fits"),
                combine="average", reject="none", scale="mode", subsets=False)
    card = fits.getheader(tmp_path / "Flat.fits")["CCDMEAN"]
    assert card == float(f"{card:.7g}")
