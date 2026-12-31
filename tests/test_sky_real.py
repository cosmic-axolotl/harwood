"""What real images with a celestial WCS and a real cube found (M92 in the DSS and 2MASS, and
the MaNGA cube 8138-1901, 2026-12-31): the physical pixels of a frame whose axes changed
places, and a registration onto another piece of sky. The numbers are IRAF 2.18's."""

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import longslit, mwcs, pixels
from harwood.core.registry import get_task


def _header(**cards):
    header = fits.Header()
    for key, value in cards.items():
        header[key] = value
    return header


@pytest.mark.parametrize("cards, logical, physical", [
    # imtranspose of a frame, and of its [*,-*]: IRAF does not write the zeros
    (dict(LTM2_1=1.0, LTM1_2=1.0), (301, 101), (101, 301)),
    (dict(LTV1=715.0, LTM2_1=-1.0, LTM1_2=1.0), (301, 101), (101, 414)),
    # im3dtran 2 3 1 of a cube
    (dict(LTM2_1=1.0, LTM3_2=1.0, LTM1_3=1.0), (18, 2000, 12), (12, 18, 2000)),
    # one axis only: the other stays
    (dict(LTM1_1=0.5, LTV1=0.5), (10, 7), (19, 7)),
    ({}, (10, 7), (10, 7))])
def test_the_physical_pixel_of_a_turned_frame(cards, logical, physical):
    header, place = _header(**cards), np.array(logical, float)[:, None]
    np.testing.assert_allclose(mwcs.transform(header, "physical", place)[:, 0], physical)
    np.testing.assert_allclose(mwcs.logical_of_physical(header, np.array(physical, float)),
                               logical)


def test_a_section_of_a_transposed_frame_keeps_its_physical_pixels():
    header = _header(LTM2_1=1.0, LTM1_2=1.0)
    pixels.section_header(header, [(10, 2), (5, 3)])
    assert (header["LTM2_1"], header["LTM1_2"]) == (0.5, pytest.approx(1 / 3))
    assert "LTM1_1" not in header and "LTM2_2" not in header
    place = mwcs.transform(header, "physical", np.array([[8.0], [10.0]]))
    np.testing.assert_allclose(place[:, 0], (5 + 9 * 3, 10 + 7 * 2))


def test_the_dispersion_of_a_transposed_frame_is_on_the_other_axis():
    assert longslit.dispersion_axis(_header(DISPAXIS=1), None) == 1
    assert longslit.dispersion_axis(_header(DISPAXIS=1, LTM2_1=1.0, LTM1_2=1.0), None) == 2


def _sky(path, ra):
    header = _header(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=ra, CRVAL2=43.0,
                     CRPIX1=20.0, CRPIX2=20.0, CD1_1=-3e-4, CD2_2=3e-4, CD1_2=0.0, CD2_1=0.0,
                     EQUINOX=2000.0, RADECSYS="FK5")
    data = np.arange(1600, dtype=np.float32).reshape(40, 40)
    fits.PrimaryHDU(data, header).writeto(path)


def test_a_registration_onto_another_piece_of_sky_is_said(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, ra in (("a", 259.28), ("near", 259.283), ("far", 259.5)):
        _sky(f"{name}.fits", ra)
    said = {ref: get_task("sregister").run(dict(input=["a.fits"], reference=[f"{ref}.fits"],
                                                output=f"on_{ref}.fits")).warnings
            for ref in ("near", "far")}
    assert said["near"] == []
    assert len(said["far"]) == 1 and "no part of a.fits" in str(said["far"][0])
