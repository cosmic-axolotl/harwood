"""The arcs of the echelle tests, from what IRAF's artdata made (mkechelle and mknoise, ten
orders of 512 pixels: see run.py --arcs):

    python ec_inputs.py <folder with arcs/arc1.fits, arcs/arc2.fits> <folder>/fresh

arc1 and arc2, six pixels apart, without wavelengths; arcr, arc1 with its apertures the
other way; arcw, arc1 with the wavelengths of the linear dispersion it was drawn with.
Writes also arcs.npz and lines.json, which the tests read."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent


def ms(path, data, world=None):
    """An echelle format image: one line an order, the aperture and the beam in its WCS."""
    hdu = fits.PrimaryHDU(np.asarray(data, np.float32))
    h = hdu.header
    h["OBJECT"], h["EXPTIME"], h["WCSDIM"] = "arc", 60.0, 2
    h["CTYPE1"] = h["CTYPE2"] = "MULTISPE"
    h["CDELT1"] = h["CDELT2"] = h["CD1_1"] = h["CD2_2"] = h["LTM1_1"] = h["LTM2_2"] = 1.0
    h["WAT0_001"] = "system=multispec"
    n = data.shape[1]
    label = "label=Wavelength units=Angstroms" if world else "label=Pixel"
    h["WAT1_001"] = f"wtype=multispec {label}"
    text = "wtype=multispec"
    for i in range(1, data.shape[0] + 1):
        kind, w1, dw = (0, *world[i - 1]) if world else (-1, 1.0, 1.0)
        text += f' spec{i} = "{i} {i} {kind} {w1} {dw} {n} 0. {i * 10}.00 {i * 10 + 5}.00"'
    for k in range(0, len(text), 68):
        h[f"WAT2_{k // 68 + 1:03d}"] = text[k:k + 68]
    hdu.writeto(path, overwrite=True)


def main(source: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    arcs = {}
    for name in ("arc1", "arc2"):
        arcs[name], header = fits.getdata(source / "arcs" / f"{name}.fits", header=True)
        if name == "arc1":
            text = "".join(f"{header[k]:<68}" for k in header if k.startswith("WAT2"))
            world = [tuple(map(float, m.split()[3:5]))
                     for m in re.findall(r'spec\d+ = "([^"]*)"', text)]
    arcs["arc2"] = np.roll(arcs["arc2"], 6, axis=1)     # the spectrograph has flexed
    arcs["arcr"] = arcs["arc1"][::-1]
    for name, data in arcs.items():
        ms(out / f"{name}.fits", data)
    ms(out / "arcw.fits", arcs["arc1"], world)
    np.savez_compressed(HERE / "arcs.npz", arc1=arcs["arc1"].astype("f4"),
                        arc2=arcs["arc2"].astype("f4"), world=np.array(world))
    listed = np.loadtxt(source / "thorium.dat")
    lines = {}
    for ap, (w1, dw) in enumerate(world, 1):
        pix = (listed[:, 0] - w1) / dw + 1
        near = [(p, v[0], v[1]) for p, v in zip(pix, listed, strict=True) if 0 < p < 513]
        good = [(p, wave, s) for p, wave, s in near if 20 < p < 490 and all(
            abs(p - q) > 12 or q == p for q, _, _ in near)]
        best = sorted(good, key=lambda g: -g[2])[:2]
        lines[ap] = [[round(p, 2), wave] for p, wave, _ in sorted(best)]
    (HERE / "lines.json").write_text(json.dumps(lines), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
