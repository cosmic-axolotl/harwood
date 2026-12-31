"""What an infrared night of OSIRIS (SOAR, 2011 November 21) found: the bad pixels of a
dithered sequence, which move with the frames. The frames here are drawn."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from harwood.core.registry import get_task


def _frames(folder, shifts):
    """A detector with one dead block and a sky of its own number in each frame."""
    bad = np.zeros((40, 50), "i2")
    bad[20:22, 30:32] = 1
    fits.writeto(folder / "bad.fits", bad)
    for k, (dx, dy) in enumerate(shifts, 1):
        data = np.full((40, 50), 10.0 * k, "f4")
        data[bad > 0] = 5000
        moved = np.roll(data, (dy, dx), (0, 1))
        fits.writeto(folder / f"a{k}.fits", moved,
                     fits.Header({"BPM": "bad.fits", "LTV1": float(dx), "LTV2": float(dy)}))


def test_the_bad_pixels_follow_the_frame_they_are_of(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shifts = ((0, 0), (5, 0), (0, 7))
    _frames(tmp_path, shifts)
    result = get_task("imcombine").run(input=["a1.fits,a2.fits,a3.fits"], output="s.fits",
                                       combine="average", reject="none")
    assert result.data["masked"] == 12
    data = np.squeeze(fits.getdata("s.fits"))
    assert data[5, 5] == 20 and data.max() < 5000
    for k, (dx, dy) in enumerate(shifts, 1):
        assert (data[20 + dy:22 + dy, 30 + dx:32 + dx] == (60 - 10 * k) / 2).all()
    plain = get_task("imcombine").run(input=["a1.fits,a2.fits,a3.fits"], output="p.fits",
                                      combine="average", reject="none", masktype="none")
    assert "masked" not in plain.data and np.squeeze(fits.getdata("p.fits")).max() > 1000


@pytest.mark.parametrize(("text", "said"), [
    ("x y\nx y\n10 12\n", "something other than numbers"),
    ("10 12\n20 30\n", "pixel origin is unknown"),
])
def test_a_list_that_cannot_be_read_says_what_to_write(tmp_path, monkeypatch, text, said):
    monkeypatch.chdir(tmp_path)
    fits.writeto("a.fits", np.zeros((40, 50), "f4"))
    (tmp_path / "stars.coo").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=said) as error:
        get_task("imcentroid").run(input=["a.fits"], coords="stars.coo")
    assert "line" in error.value.fix
