"""What real images with a celestial WCS and a real cube found (M92 in the DSS and 2MASS, and
the MaNGA cube 8138-1901, 2026-12-31): the physical pixels of a frame whose axes changed
places, and a registration onto another piece of sky. The numbers are IRAF 2.18's."""

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import implot, longslit, mwcs, pixels, pixmask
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


def _turned(array, flip=False):
    """imtranspose of a frame, or of its [*,-*], with the cards IRAF gives it."""
    if flip:
        return array[::-1].T, _header(LTM2_1=-1.0, LTM1_2=1.0, LTV1=float(len(array) + 1))
    return array.T, _header(LTM2_1=1.0, LTM1_2=1.0)


def _mask():
    mask = np.zeros((30, 40), np.int32)
    mask[9:11, 19], mask[24, 4:7] = 1, 2
    return mask


def test_a_mask_turned_like_its_image_falls_on_the_same_pixels():
    mask, plain = _mask(), fits.Header()
    for flip in (False, True):
        image, header = _turned(mask, flip)
        turned, cards = _turned(mask)
        np.testing.assert_array_equal(pixmask.match(turned, cards, header, image.shape), image)
    # and a section of the turned frame, as IRAF 2.18's fixpix has it
    cut, header = _turned(mask[2:, 4:])
    header["LTV1"], header["LTV2"] = -2.0, -4.0
    np.testing.assert_array_equal(pixmask.match(turned, cards, header, cut.shape), cut)
    np.testing.assert_array_equal(pixmask.match(mask, plain, plain, mask.shape), mask)


def test_a_mask_that_was_not_turned_with_its_image_is_refused():
    mask = _mask()[:, :30]
    image, header = _turned(mask)
    for left, right in ((None, header), (header, None), (fits.Header(), header)):
        with pytest.raises(Exception, match="relative rotation"):
            pixmask.match(mask, left, right, image.shape)


@pytest.mark.parametrize("flip, window, there", [
    (False, (1, 30), "physical=[20,12]"), (True, (1, 30), "physical=[20,19]")])
def test_implot_draws_a_turned_frame_along_the_axis_that_moves(flip, window, there):
    """IRAF 2.18 prints the same pairs, in the order of the physical axes, but draws the
    line at one physical x."""
    data, header = _turned(np.arange(1200, dtype=np.float32).reshape(30, 40), flip)
    engine = implot.Implot(["turned"], line=20, wcs="physical",
                           reader=lambda name: (data, header))
    assert sorted(engine.plot.window[:2]) == list(window)
    engine.key(" ", 12 if not flip else 19, 0)
    assert "pixel=[12,20]" in engine.messages[-1] and there in engine.messages[-1]


def _with_bpm(folder, count, mask, cards=None):
    for n in range(count):
        header = _header(BPM=mask, **(cards or {}))
        fits.PrimaryHDU(np.ones((30, 30), np.float32), header).writeto(folder / f"i{n}.fits")
    return ",".join(f"i{n}.fits" for n in range(count))


@pytest.mark.parametrize("mask, cards, said", [
    ("nowhere.pl", {}, "'nowhere.pl', which was not found"),
    ("bad.fits", dict(LTM2_1=1.0, LTM1_2=1.0), "one was transposed or turned"),
    ("cube.fits", {}, "could not be used"),
    ("bad.fits", {}, None)])
def test_a_mask_the_header_names_and_that_is_not_used_is_said_once(
        tmp_path, monkeypatch, mask, cards, said):
    monkeypatch.chdir(tmp_path)
    fits.PrimaryHDU(np.eye(30, dtype=np.int16)).writeto("bad.fits")
    fits.PrimaryHDU(np.zeros((2, 30, 30), np.int16)).writeto("cube.fits")
    images = _with_bpm(tmp_path, 3, mask, cards)
    warnings = [str(w) for w in get_task("imtranspose").run(
        input=images, output="t0.fits,t1.fits,t2.fits").warnings]
    if said is None:
        assert warnings == []
    else:
        assert len(warnings) == 1 and said in warnings[0] and "i0.fits (+2)" in warnings[0]
