"""The files the FILES cases list, as IRAF and other programs write them (python
sl_files.py <folder>, harwood's venv): splot's one, slit and ms and bplot's cube, and

plain: a 2-D image that says nothing of its dispersion;
ndcube: a cube with a linear world system on its axes;
mef: ms in the first extension of a file whose primary holds no pixels;
list: a list of two names, one without its extension."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def _load(folder: str, name: str):
    path = Path(__file__).resolve().parent.parent / folder / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{folder}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(where: Path) -> None:
    _load("iraf_splot", "sp_inputs").write(where)
    with fits.open(where / "ms.fits", memmap=False) as hdul:
        data, header = hdul[0].data.copy(), hdul[0].header.copy()
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, header)]).writeto(
        where / "mef.fits", overwrite=True)
    header["WCSDIM"] = 3
    header["CTYPE3"], header["CD3_3"], header["LTM3_3"] = "LINEAR", 1.0, 1.0
    header["WAT3_001"] = "wtype=linear"
    fits.writeto(where / "cube.fits", np.array([data, data / 2]), header, overwrite=True)

    ramp = np.arange(12 * 7, dtype=np.float32).reshape(7, 12)
    fits.PrimaryHDU(ramp).writeto(where / "plain.fits", overwrite=True)
    cube = fits.PrimaryHDU(np.arange(5 * 4 * 6, dtype=np.float32).reshape(5, 4, 6))
    cube.header["OBJECT"] = "a cube"
    for axis, (start, step) in enumerate(((10.0, 1.0), (20.0, 2.0), (5000.0, 2.5)), 1):
        cube.header[f"CTYPE{axis}"] = "LINEAR"
        cube.header[f"CRVAL{axis}"], cube.header[f"CRPIX{axis}"] = start, 1.0
        cube.header[f"CD{axis}_{axis}"] = step
    (where / "list").write_text("ms\none.fits\n", encoding="utf-8")
    cube.writeto(where / "ndcube.fits", overwrite=True)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
