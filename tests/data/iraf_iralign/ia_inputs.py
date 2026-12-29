"""The frames of the iralign gabarito: python ia_inputs.py <folder> (harwood's venv).

A field of stars seen in frames of 24 x 22 (f<column><row>, 4 x 4 of them) that share about
nine columns and eight lines with their neighbours, each with a sky level of its own and the
telescope's errors in its place; b<column><row>, the same in 24 x 20; s<column><row>, f in
16 bits. For each grid of ia_cases.GRIDS, <grid>.crd: a pair of lines for every two
neighbours, the same point of the sky in the mosaic's pixels. The rest are the coordinate
files that ia_cases.py names."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from harwood.core import irmosaic

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("iralign_cases", HERE / "ia_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)

NX = 24
LINES = {"f": 22, "s": 22, "b": 20}


def _origins(lines: int) -> dict:
    """Where the first pixel of each frame is in the sky."""
    rng = np.random.default_rng(77 + lines)
    return {(i, j): (15 * i + round(rng.uniform(-1.4, 1.4), 2),
                     (lines - 8) * j + round(rng.uniform(-1.4, 1.4), 2))
            for j in range(1, 5) for i in range(1, 5)}


def _frames(where: Path) -> None:
    rng = np.random.default_rng(1229)
    stars = rng.uniform((0, 0, 300), (95, 90, 6000), (90, 3))
    for kind in "fb":
        lines = LINES[kind]
        y, x = np.indices((lines, NX)) + 1.0
        for (i, j), (x0, y0) in _origins(lines).items():
            data = 1000 + 37.0 * i - 21.0 * j + 5 * i * j + rng.normal(0, 3, x.shape)
            for sx, sy, peak in stars:
                data += peak * np.exp(-0.5 * ((x + x0 - sx) ** 2 + (y + y0 - sy) ** 2) / 1.2)
            put = [(kind, data.astype(np.float32))]
            if kind == "f":
                put.append(("s", np.round(data).astype(np.int16)))
            for name, pixels in put:
                fits.PrimaryHDU(pixels).writeto(where / f"{name}{i}{j}.fits", overwrite=True)


def _pairs(grid: dict) -> list[str]:
    lines = LINES[grid["frames"]]
    nx, ny = grid["nxsub"], grid["nysub"]
    over = grid.get("nxoverlap", -1), grid.get("nyoverlap", -1)
    origin = _origins(lines)
    out = []

    def point(i, j, sx, sy):
        x0, y0 = origin[i, j]
        return (f"{sx - x0 + (i - 1) * (NX - over[0]):.2f} "
                f"{sy - y0 + (j - 1) * (lines - over[1]):.2f}")

    for j in range(1, ny + 1):
        for i in range(1, nx + 1):
            for a, b in ((i + 1, j), (i, j + 1)):
                if a > nx or b > ny:
                    continue
                (x0, y0), (x1, y1) = origin[i, j], origin[a, b]
                # The middle of what the two share, and a second star a little off.
                sx = (max(x0, x1) + min(x0, x1) + NX) / 2
                sy = (max(y0, y1) + min(y0, y1) + lines) / 2
                for off, wrong in ((0, 0), (1.5, 0.2)):
                    out += [point(i, j, sx + off, sy - off),
                            point(a, b, sx + off + wrong, sy - off)]
    return out


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    _frames(where)
    for name, grid in cases.GRIDS.items():
        (where / f"{name}.crd").write_text("\n".join(_pairs(grid)) + "\n", encoding="utf-8")
    for name, text in cases.FILES.items():
        (where / name).write_text(text, encoding="utf-8")


def frames(grid: dict) -> str:
    """The frames of a grid in the order irmosaic takes them."""
    nx, ny = grid["nxsub"], grid["nysub"]
    return ",".join("{}{}{}".format(grid["frames"], *irmosaic.indices(
        n, nx, ny, grid.get("corner", "ll"), grid.get("direction") == "column",
        grid.get("raster", False))) for n in range(1, nx * ny + 1))


if __name__ == "__main__":
    import json

    write(Path(sys.argv[1]))
    # What run.py, which has no harwood, needs to know.
    (Path(sys.argv[1]) / "frames.json").write_text(
        json.dumps({name: frames(grid) for name, grid in cases.GRIDS.items()}))
