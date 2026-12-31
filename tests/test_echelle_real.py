"""What a real night found: the echelle of the CTIO 1.5 m, 2010 February 18, reduced in IRAF
2.18 and here. The frames are the observatory's; these are the same cases, drawn."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import apextract, dq, ecidentify, quadgeom, spectrum
from harwood.core.registry import get_task


def test_a_detector_section_of_another_size_is_said_with_the_keywords_of_the_image():
    header = fits.Header({
        "AMPLIST": "21 22", "NAMPSYX": "1 2",
        "ASEC21": "[1:120,1:50]", "BSEC21": "[111:120,1:50]", "CSEC21": "[1:110,1:50]",
        "DSEC21": "[1:110,1:50]", "TSEC21": "[11:110,1:50]",
        "ASEC22": "[121:240,1:50]", "BSEC22": "[121:130,1:50]", "CSEC22": "[111:210,1:50]",
        "DSEC22": "[131:240,1:50]", "TSEC22": "[131:230,1:50]"})
    geo = quadgeom.geometry(header, (50, 240))
    with pytest.raises(ValueError, match="DSEC22 is 110 by 50 pixels and CSEC22") as error:
        quadgeom.check_ccd(geo, "a.fits")
    assert "harwood hedit a.fits CSEC22 --value '[111:220,1:50]'" in error.value.fix
    header["CSEC22"] = "[111:220,1:50]"
    quadgeom.check_ccd(quadgeom.geometry(header, (50, 240)), "a.fits")


def _tilted(tmp_path, first=2.0, rise=20.0):
    """Three orders that climb, the first off the frame where it begins."""
    x, y = np.arange(400.0), np.arange(1.0, 101)
    centres = [first - rise / 2 + rise * x / 399 + d for d in (0, 35, 70)]
    data = sum(1000 * np.exp(-0.5 * ((y[:, None] - c) / 1.5) ** 2) for c in centres)
    header = fits.Header({"DISPAXIS": 1})
    fits.PrimaryHDU((data + 10).astype("f4"), header).writeto(tmp_path / "f.fits")


def _apertures(first, rise):
    fitted = np.polynomial.Polynomial([-rise / 2, rise / 399])
    return [apextract.Aperture(k + 1, first + d, -4.0, 4.0, 200.0, apextract.Trace(
        type("Fit", (), {"model": True, "__call__": staticmethod(fitted)})(), 1.0, 400.0))
        for k, d in enumerate((0, 35, 70))]


def test_an_order_at_the_edge_is_zero_where_there_is_no_frame(tmp_path):
    _tilted(tmp_path)
    frame = fits.getdata(tmp_path / "f.fits").T.astype("f4")
    quality = np.zeros(frame.shape, dtype="u2")
    aps = _apertures(2.0, 20.0)
    off = apextract.lines_off(aps[0], *frame.shape)
    assert 0 < off < 200 and apextract.lines_off(aps[1], *frame.shape) == 0
    first, second, _ = apextract.extract(frame, aps, quality=quality)
    assert not first.spec[:off].any() and (first.dq[:off] == dq.NO_DATA).all()
    assert (first.spec[200:] > 1000).all() and not first.dq[200:].any()
    assert (second.spec > 1000).all() and not second.dq.any()
    with pytest.raises(ValueError, match="off the frame on"):
        apextract.extract(frame, _apertures(-6.0, 20.0))


def test_apall_says_which_orders_leave_the_frame(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _tilted(tmp_path, first=6.0, rise=30.0)
    result = get_task("apall").run(
        input="f.fits", output="o.fits", nfind=3, minsep=10, width=6, lower=-3, upper=3,
        resize=False, background="none", t_function="spline3", t_order=1, format="echelle")
    said = [w for w in result.warnings if "off the frame" in w.message]
    # the trace keeps to what it could follow, or goes on past it: either is said right
    flux = [a.flux for a in spectrum.read("o.fits")]
    assert bool(said) == bool((flux[0] == 0).any())
    assert len(flux) == 3 and (flux[1] != 0).all()


def _image(tmp_path, first):
    header = fits.Header({
        "WCSDIM": 2, "CTYPE1": "PIXEL", "CTYPE2": "LINEAR", "CRVAL1": first, "CRPIX1": 1.0,
        "CDELT1": 1.0, "CDELT2": 1.0, "CD1_1": 1.0, "CD2_2": 1.0, "LTM1_1": 1.0,
        "LTM2_2": 1.0, "WAT0_001": "system=equispec",
        "WAT1_001": "wtype=linear label=Pixel", "WAT2_001": "wtype=linear",
        "APNUM1": "1 1 5. 15.", "APNUM2": "2 2 25. 35."})
    fits.PrimaryHDU(np.ones((2, 30), "f4"), header).writeto(tmp_path / f"s{first:.0f}.fits")
    return spectrum.read(tmp_path / f"s{first:.0f}.fits")


def test_a_spectrum_of_a_trimmed_frame_counts_the_frames_pixels(tmp_path):
    one, _ = _image(tmp_path, 21.0)
    assert one.wavelength is None and one.axis[0] == 21 and one.axis[-1] == 50
    assert _image(tmp_path, 1.0)[0].axis is None


def _arc(xorder, yorder, offset, bad=0.0):
    """35 orders, 119 to 85, twelve lines in each; some matched to the wrong entry."""
    noise = np.random.default_rng(3)
    echelle = ecidentify.Echelle([ecidentify.Line(k, None, np.zeros(2048, "f4"))
                                  for k in range(1, 36)])
    for ap in range(1, 36):
        for pix in noise.uniform(1, 2048, 12):
            u, order = (pix - 1024.5) / 1023.5, 120 - ap
            wave = (556390 + 6752 * u - 106 * u * u + 6 * (order - 102) / 17) / order
            wave += noise.normal(0, 0.004) + bad * noise.uniform(-1, 1)
            echelle.features.append(ecidentify.EcFeature(ap, order, float(pix), 0.0, wave))
    echelle.ecf = ecidentify.OrderFit(xorder=xorder, yorder=yorder, slope=-1, offset=offset,
                                      xmin=1.0, xmax=2048.0, ymin=1.0, ymax=35.0)
    return echelle


def test_a_surface_that_bends_does_not_settle_the_orders():
    other, value, here, simple = _arc(5, 4, 121, bad=0.03).rival()
    assert value < 1.1 * here and simple == 120
    other, value, here, simple = _arc(3, 3, 120).rival()
    assert value > 1.5 * here and simple == 120 and other in (119, 121)


def test_an_arc_left_out_by_its_type_says_so(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _tilted(tmp_path)
    for name, kind in (("arc", "Calibration"), ("star", "object")):
        fits.writeto(f"{name}.fits", fits.getdata("f.fits"),
                     fits.Header({"DISPAXIS": 1, "IMAGETYP": kind}))
    with pytest.raises(ValueError, match="arc.fits was left out, because its IMAGETYP is "
                                         "calibration and not comp") as error:
        get_task("dofoe").run(objects="star.fits", apref="f.fits", arcs="arc.fits", arcaps="",
                              norders=3)
    assert "harwood hedit arc.fits IMAGETYP --value comp" in error.value.fix


def test_the_lines_a_fit_rejected_do_not_move_the_spectrograph(monkeypatch):
    """HARPS, 2004 November 26: 24 rejected lines of 354 made 45 m/s of drift out of 1."""
    echelle = _arc(3, 3, 120)
    echelle.ecf.niterate, echelle.ecf.low, echelle.ecf.high = 5, 3.0, 3.0
    for feature in echelle.features[::20]:
        feature.user += 0.5
    echelle.dofit(fixed=True)
    out = [f.used for f in echelle.features].count(False)
    assert out >= len(echelle.features[::20])
    mean, scatter, count = echelle.doshift()
    assert abs(mean) < 0.03 and count == len(echelle.features) - out
    echelle.ecf.shift = 0.0
    monkeypatch.setattr(ecidentify, "_trusted", lambda feature: True)
    assert echelle.doshift()[0] > 1


def test_a_header_with_long_names_is_read_in_silence():
    """ESO's names do not fit in a FITS card; astropy says so for each, hundreds of times."""
    import subprocess
    import sys

    code = ("import harwood.core.task\nfrom astropy.io import fits\n"
            "h = fits.Header()\nh['ESO TEL TARG RADVEL'] = -16.7\nprint(len(h))")
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         encoding="utf-8", check=True)
    assert ran.stdout.strip() == "1" and "HIERARCH" not in ran.stderr


def test_a_kept_transformation_follows_its_numbers():
    from harwood.core import shdr

    ltm, ltv = np.eye(2), np.zeros(2)
    assert shdr._compile(ltm, ltv, None, None, None, 1, False)[0] == (1.0, 0.0)
    ltm[0, 0], ltv[0] = 0.5, 3.0            # the same arrays, changed in place
    assert shdr._compile(ltm, ltv, None, None, None, 1, False)[0] == (2.0, -6.0)
    assert shdr._compile(ltm, ltv, None, None, None, 2, False)[0] == (1.0, 0.0)
