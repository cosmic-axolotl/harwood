"""slist against IRAF 2.18's, line for line.

tests/data/iraf_slist holds the spectra (sl_inputs.py: apertures linear, logarithmic
and in pixels, a beam that is not its aperture's, titles of their own and not, the
header's times and place), the cases (sl_cases.py) and what IRAF printed (sl.json).
The first wavelength and the step are shdr's, in real. files.json is what it printed of
images as IRAF and others write them (sl_files.py): onedspec, multispec, long slits,
cubes, their sections and extensions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import spectrum
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_slist"
GOLD = json.loads((HERE / "sl.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE))
from sl_cases import CASES, FILES  # noqa: E402
from sl_files import write as write_files  # noqa: E402
from sl_inputs import APERTURES, HEADER, N, spectra  # noqa: E402


@pytest.fixture
def start(tmp_path, monkeypatch):
    header = fits.Header()
    for key, value in HEADER.items():
        header[key] = value
    pixel = np.arange(1.0, N + 1.0)
    for name in APERTURES:
        spectrum.write(tmp_path / f"{name}.fits",
                       [spectrum.Aperture(number=ap, centre=10.0 * ap, low=-3.0, high=3.0,
                                          pixel=pixel, flux=flux.astype(float),
                                          wavelength=wave, title=title, beam=beam)
                        for ap, beam, _, _, _, title, flux, wave in spectra(name)],
                       header=header)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("case", list(CASES))
def test_slist_says_what_iraf_s_says(start, case):
    result = get_task("slist").run(**CASES[case])
    assert result.data["text"] == GOLD[case]


IMAGES = json.loads((HERE / "files.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    where = tmp_path_factory.mktemp("slist")
    write_files(where)
    return where


@pytest.mark.parametrize("case", list(FILES))
def test_slist_reads_irafs_images_as_iraf_does(files, monkeypatch, case):
    monkeypatch.chdir(files)
    params = {k: v for k, v in FILES[case].items() if k != "nsum"}   # it changes no line
    result = get_task("slist").run(**params)
    assert result.data["text"] == IMAGES[case]


def test_an_image_that_cannot_be_read_says_why(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    old = fits.PrimaryHDU(np.ones((2, 5), np.float32))
    old.header["APFORMAT"] = "multispec"
    old.writeto("old.fits")
    fits.PrimaryHDU().writeto("empty.fits")
    result = get_task("slist").run(images="old.fits,empty.fits")
    assert result.data["text"] == ["Warning: Cannot open image (old.fits)",
                                   "Warning: Cannot open image (empty.fits)"]
    assert "APFORMAT" in str(result.warnings[0])
    assert len(result.warnings) == 2
