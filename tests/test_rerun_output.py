"""A task run again into the output of an earlier run: no header of that run may stay.

IRAF's fit1d/background (f1d_immap) and response/illumination (ls_immap) open an
output that exists READ_WRITE and write into it, keeping its header. Without an image
section every pixel is written anyway, and all that survives is the old header --
in the course, a background run again after a new transform kept the old dispersion,
so the spectra extracted from it, and emsao's velocities, were wrong. harwood makes
such an output anew; with a section it still writes into it as IRAF does, and says
so when the coordinates disagree."""

from __future__ import annotations

import numpy as np
from astropy.io import fits

import harwood


def _frame(path, crval, cdelt):
    rng = np.random.default_rng(3)
    data = (100 + rng.normal(0, 1, (60, 40))).astype(np.float32)
    header = fits.Header({"DISPAXIS": 2, "CTYPE2": "LINEAR", "CRVAL2": crval,
                          "CRPIX2": 1.0, "CDELT2": cdelt, "CD2_2": cdelt,
                          "WAT2_001": "wtype=linear label=Wavelength units=angstroms"})
    fits.writeto(path, data, header, overwrite=True)


def _wcs(path):
    with fits.open(path) as hdul:
        header = next(h.header for h in hdul if h.data is not None)
    return header["CRVAL2"], header["CD2_2"]


def test_background_run_again_takes_the_new_inputs_coordinates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _frame(tmp_path / "t.fits", 6383.04, 0.817)
    harwood.run("background", input=["t.fits"], output=["b.fits"], order=2)
    _frame(tmp_path / "t.fits", 6320.12, 1.125)          # transformed again
    result = harwood.run("background", input=["t.fits"], output=["b.fits"], order=2)
    assert _wcs(tmp_path / "b.fits") == (6320.12, 1.125)
    assert not any("already existed" in w.message for w in result.warnings)


def test_written_into_a_section_as_iraf_and_said_when_coordinates_differ(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _frame(tmp_path / "t.fits", 6383.04, 0.817)
    harwood.run("background", input=["t.fits"], output=["b.fits"], order=2)
    _frame(tmp_path / "t.fits", 6320.12, 1.125)
    result = harwood.run("background", input=["t.fits[*,1:30]"], output=["b.fits"],
                         order=2)
    assert _wcs(tmp_path / "b.fits") == (6383.04, 0.817)   # IRAF's READ_WRITE
    said = [w for w in result.warnings if "already existed" in w.message]
    assert len(said) == 1 and said[0].level == "problem"
    assert "CRVAL2 6383.04 there, 6320.12 in the input" in said[0].message


def test_response_run_again_takes_the_new_header(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _frame(tmp_path / "f.fits", 6383.04, 0.817)
    harwood.run("response", calibration=["f.fits"], normalization=["f.fits"],
                response=["r.fits"], interactive=False)
    _frame(tmp_path / "f.fits", 6320.12, 1.125)
    harwood.run("response", calibration=["f.fits"], normalization=["f.fits"],
                response=["r.fits"], interactive=False)
    assert _wcs(tmp_path / "r.fits") == (6320.12, 1.125)
