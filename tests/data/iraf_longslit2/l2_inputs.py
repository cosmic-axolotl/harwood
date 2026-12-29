"""The images, tables and fits of the gabarito of longslit's extinction, fluxcalib, fceval and
lscombine: python l2_inputs.py <folder> (harwood's venv, for astropy)."""

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
NW, NS = 60, 12
EXTINCTION = """# wavelength, magnitudes per airmass; not in order
5200 0.13
3200 0.90
3600 0.55
4000 0.36
one line that is not a point
4400 0.24
4800 0.18
6000 0.11
5600 0.12
6800 0.05
6400 0.08
"""


def _spectrum(wave, slit):
    lines = 400 * np.exp(-0.5 * ((wave - 4861.3) / 18) ** 2)
    return (300 + 0.05 * (wave - 4000) + lines) * (0.6 + 0.4 * np.cos((slit - 6) / 5.0))


def _write(where, name, data, cards):
    hdu = fits.PrimaryHDU(np.ascontiguousarray(data))
    hdu.header["OBJECT"] = name
    for key, value in cards.items():
        if value is not None:
            hdu.header[key] = value
    hdu.writeto(where / f"{name}.fits", overwrite=True)


def _axis(axis, start, step, ref=1.0, dcflag=0, cd=True):
    cards = {f"CTYPE{axis}": "LINEAR", f"CRVAL{axis}": start, f"CRPIX{axis}": ref,
             f"CDELT{axis}": step, "DC-FLAG": dcflag, "DISPAXIS": axis}
    if cd:
        cards[f"CD{axis}_{axis}"] = step
    return cards


def _spectra(where):
    rng = np.random.default_rng(20261229)
    pixel, slit = np.arange(NW), np.arange(NS)[:, None]
    seen = {"AIRMASS": 1.327, "EXPTIME": 300.0, "OTIME": 450.0}
    noise = rng.normal(0, 4, (NS, NW))
    x = (_spectrum(4000 + 20.0 * pixel, slit) + noise).astype(np.float32)
    first = _axis(1, 4000.0, 20.0) | seen
    _write(where, "spx", x, first)
    _write(where, "spy", x.T, _axis(2, 4040.0, 20.0, 3.0) | seen)
    _write(where, "spi", np.round(x).astype(np.int16), first)
    _write(where, "one", x[5], first)
    _write(where, "cube", np.array([x, 2 * x, 3 * x]), first)
    _write(where, "cubey", np.array([x.T, 2 * x.T]), _axis(2, 4000.0, 20.0) | seen)
    cd = dict(first)
    cd.pop("CDELT1")
    _write(where, "spcd", x, cd)
    step = np.log10(5200 / 4000) / (NW - 1)
    log = (_spectrum(10 ** (np.log10(4000) + step * pixel), slit) + noise).astype(np.float32)
    _write(where, "splog", log, _axis(1, float(np.log10(4000)), step, dcflag=1) | seen)
    _write(where, "spred", x[:, ::-1], _axis(1, 4000.0 + 20 * (NW - 1), -20.0) | seen)
    _write(where, "nodc", x, first | {"DC-FLAG": None})
    _write(where, "noaxis", x, first | {"DISPAXIS": None})
    _write(where, "notime", x, first | {"OTIME": None})
    _write(where, "zero", x, first | {"OTIME": 0.0})
    _write(where, "done", x, first | {"EXTCOR": True, "FLUXCOR": True})
    _write(where, "zd", x, first | {"AIRMASS": None, "ZD": 41.7})
    sky = {"AIRMASS": None, "DEC": "-29:15:12.0", "LATITUDE": "-30:10:06"}
    _write(where, "ha", x, first | sky | {"HA": "2:41:07.5"})
    _write(where, "st", x, first | sky | {"RA": "5:13:42.1", "ST": "3:02:55.7"})
    _write(where, "nosky", x, first | {"AIRMASS": None})
    turned = _axis(2, 4000.0, 20.0) | seen | {"DISPAXIS": 1}
    turned |= {"WCSDIM": 2, "LTM1_1": 0.0, "LTM2_2": 0.0, "LTM1_2": 1.0, "LTM2_1": 1.0,
               "CD1_1": 1.0}
    _write(where, "turned", x.T, turned)

    def sens(name, start, step, n, dcflag=0):
        w = start + step * np.arange(n)
        w = 10 ** w if dcflag else w
        _write(where, name, (-31.5 + 0.9 * np.cos((w - 4300) / 700)
                             + 0.02 * np.sin(w / 37)).astype(np.float32),
               {k: v for k, v in _axis(1, start, step, dcflag=dcflag).items()
                if k != "DISPAXIS"})

    sens("sens", 3900.0, 31.0, 50)
    sens("senssame", 4000.0, 20.0, NW)
    sens("senslog", float(np.log10(3900.0)), 0.0032, 50, 1)
    sens("sensshort", 4100.0, 20.0, 45)
    sens("sensedge", 4005.0, 20.0, NW - 1)
    (where / "ext.dat").write_text(EXTINCTION, encoding="utf-8")


def _slits(where):
    """The same slit seen three times, moved along it and in wavelength; h*: already on one
    grid; i*: in 16 bits; q*: a dozen."""
    rng = np.random.default_rng(29)
    nx, ny = 36, 50

    def slit(x1, dx, y1, dy, level=1.0, n=(ny, nx)):
        y, x = np.indices(n).astype(float)
        s, w = x1 + dx * x, y1 + dy * y
        out = 200 + 900 * np.exp(-0.5 * ((s - 17) / 3) ** 2) * (1 + (w - 5000) / 400)
        out += 700 * np.exp(-0.5 * ((w - 5057) / 4) ** 2)
        return (level * out * dy / 2 + rng.normal(0, 5, n)).astype(np.float32)

    def cards(x1, dx, y1, dy, time, **more):
        return {"DISPAXIS": 2, "WCSDIM": 2, "CTYPE1": "LINEAR", "CTYPE2": "LINEAR",
                "CRVAL1": x1, "CRVAL2": y1, "CRPIX1": 1.0, "CRPIX2": 1.0, "CDELT1": dx,
                "CDELT2": dy, "CD1_1": dx, "CD2_2": dy, "LTM1_1": 1.0, "LTM2_2": 1.0,
                "WAT0_001": "system=world", "WAT1_001": "wtype=linear",
                "WAT2_001": "wtype=linear label=Wavelength units=Angstroms",
                "DC-FLAG": 0, "EXPTIME": time, "RDN": 4.0 + time / 100, "GAIN": 1.5} | more

    for k, (x1, dx, y1, dy, time) in enumerate(((1.0, 1.0, 5000.0, 2.0, 300.0),
                                                (3.4, 1.0, 5003.1, 2.0, 600.0),
                                                (1.0, 0.98, 4995.0, 2.1, 450.0)), 1):
        data = slit(x1, dx, y1, dy, time / 300)
        data[10 + 5 * k, 7 + 3 * k] += 9000             # a cosmic ray in each
        head = cards(x1, dx, y1, dy, time)
        _write(where, f"s{k}", data, head)
        _write(where, f"i{k}", np.round(data).astype(np.int16), head)
        mask = np.zeros(data.shape, np.int16)
        mask[20:23, 4 * k:4 * k + 3] = 1
        mask[10 + 5 * k, 7 + 3 * k] = 2
        fits.PrimaryHDU(mask).writeto(where / f"bpm{k}.fits", overwrite=True)
        _write(where, f"m{k}", data, head | {"BPM": f"bpm{k}.fits"})
        same = slit(1.0, 1.0, 5000.0, 2.0, time / 300)
        same[10 + 5 * k, 7 + 3 * k] += 9000
        head = cards(1.0, 1.0, 5000.0, 2.0, time)
        _write(where, f"h{k}", same, head | ({"NCOMBINE": 3} if k == 2 else {}))
        _write(where, f"g{k}", same, head | {"BPM": f"bpm{k}.fits"})
    back = slit(1.0, 1.0, 5098.0, -2.0)
    _write(where, "back", back, cards(1.0, 1.0, 5098.0, -2.0, 300.0))
    for k in range(12):
        _write(where, f"q{k + 1:02d}", slit(1.0 + 0.25 * k, 1.0, 5000.0, 2.0, k + 1, (16, 20)),
               cards(1.0 + 0.25 * k, 1.0, 5000.0, 2.0, 100.0 * (k + 1)))
    (where / "scales.txt").write_text(
        "".join(f"{1 / (k + 1):.8f}\n" for k in range(12)), encoding="utf-8")


def _fits(where):
    """fitcoords' records, IRAF's own from the gabarito of transform: arc and legarc in
    wavelength; arct along the first axis, and arcu, the same a little further on."""
    gold = json.loads((HERE.parent / "iraf_transform" / "transform.json").read_text("utf-8"))
    (where / "database").mkdir(exist_ok=True)
    for case, names in (("two_fits", ("fcarc", "fclegarc")), ("axis1", ("fcarct",))):
        for name in names:
            text = "\n".join(gold[f"transform/{case}"]["fc"][name]) + "\n"
            (where / "database" / name).write_text(text, encoding="utf-8")
    lines = text.replace("arct", "arcu").splitlines()
    at = next(i for i, line in enumerate(lines) if line.split()[:1] == ["surface"]) + 9
    lines[at] = f"\t{float(lines[at]) + 10.0!r}"
    (where / "database" / "fcarcu").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (where / "coords.txt").write_text(
        "1 1\n30.5 150.25 and a word\nno numbers\n61 301\n 12\n17.3 222.2\n",
        encoding="utf-8")


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    _spectra(where)
    _slits(where)
    _fits(where)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
