"""The images of tests/test_imfilter_iraf.py: python imf_inputs.py <folder> (harwood's venv).
fmedian's (../iraf_fmedian/fmd_inputs.py), one of noise and stars whose sums round, and the
lists of runmed: seven real images, five of integers, their masks and scales."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "iraf_fmedian"))
from fmd_inputs import write as write_fmedian  # noqa: E402

KERNELS = {"top.ker": "1. 2. 3.;\n4. 5. 6.;\n7. 8. 10.5;\n", "row.ker": ".2, .5, .3\n"}


def write(where: Path) -> None:
    write_fmedian(where)
    rng = np.random.default_rng(2)
    y, x = np.indices((40, 50))
    sky = 321.7 + rng.normal(0, 7.3, (40, 50))
    for cy, cx, peak in ((10, 12, 900.0), (30, 40, 5000.0), (22, 20, 300.0), (1, 48, 800.0)):
        sky += peak * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 4.0)
    fits.PrimaryHDU(sky.astype(np.float32)).writeto(where / "r.fits", overwrite=True)
    shape = (12, 14)
    for k in range(1, 8):
        data = (100.0 + 11.3 * k + rng.normal(0, 5, shape)).astype(np.float32)
        data[(np.arange(168).reshape(shape) + 5 * k) % 23 == 0] += 400
        data[0, :5] = 50 + k            # the lowest, and the median, tie further on
        data[1, :5] = 60
        hdu = fits.PrimaryHDU(data)
        hdu.header["OBJECT"] = f"real {k}"
        hdu.header["SCL"] = 1.0 / k
        if k != 3:
            hdu.header["MSK"] = f"k{k}.fits"
        hdu.writeto(where / f"i{k}.fits", overwrite=True)
        mask = (rng.random(shape) < 0.25).astype(np.int16)
        mask[5, 5:8] = 1
        fits.PrimaryHDU(mask).writeto(where / f"k{k}.fits", overwrite=True)
        if k < 6:
            fits.PrimaryHDU((data - 120).astype(np.int16)).writeto(where / f"j{k}.fits",
                                                                  overwrite=True)
    for name, text in KERNELS.items():
        (where / name).write_text(text)
    (where / "scales.txt").write_text("1.5\n1.4\n1.3\n1.1\n0.9\n0.8\n0.7\n")
    (where / "five.txt").write_text("1.5\n1.4\n1.3\n1.1\n0.9\n")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
