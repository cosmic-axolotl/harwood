"""The frames of the skysub and msresp1d cases: python sp_inputs.py <folder> writes them as
IRAF's multispec, and spectra(folder) as harwood's tables.

`obj`, `obj2`: eight fibres, 2, 5 and 8 on the sky (beam 0), the 8 with a star in it; `own`:
the same with a dispersion of its own for each; `four`: three apertures with IRAF's four
bands. `flat`, `sky`: a lamp and the twilight through the same fibres, as 2-D frames, with
`flat.ms` and `sky.ms`, already extracted; `few.ms`, only the fibres 3 to 5 of
the sky; `thru.txt`: a throughput for each aperture."""

import sys
from pathlib import Path

import numpy as np

N, FIBRES = 200, 8
THROUGHPUT = np.array([1.0, 0.9, 1.1, 0.7, 1.05, 0.95, 1.2, 0.85])
SKY = (2, 5, 8)


def _rows(name):
    """(aperture, beam, w1, dw, title) of each line."""
    first, count = (3, 5) if name == "few.ms" else (1, 3 if name == "four" else FIBRES)
    own = name == "own"
    return [(i, 0 if i in SKY else 1, 4000.0 + (0.7 * i if own else 0.0),
             2.0 + (0.004 * i if own else 0.0), f"fibre {i}") for i in range(first, count + 1)]


def _lamp(x):
    return 2000.0 + 900.0 * np.sin(x / 60.0) + 3.0 * x


def bands(name):
    """[band][aperture] of pixels, in real."""
    rng = np.random.default_rng(sum(map(ord, name)))
    x = np.arange(N, dtype=float)
    out = []
    for ap, beam, w1, dw, _ in _rows(name):
        wave = w1 + dw * x
        if name == "flat.ms":
            values = _lamp(x) * THROUGHPUT[ap - 1] * (1 + 0.02 * np.sin(x / 7.0 + ap))
        elif name in ("sky.ms", "few.ms"):
            values = (700.0 + 0.5 * x) * THROUGHPUT[ap - 1] ** 1.1
        else:
            values = 300.0 + 0.2 * x + sum(h * np.exp(-0.5 * ((wave - c) / 3.5) ** 2)
                                           for c, h in ((4080.0, 900.0), (4260.0, 1500.0)))
            if beam or ap == 8:
                values = values + 40.0 * ap + 60.0 * np.sin(wave / 30.0)
        out.append((values + rng.normal(0.0, np.sqrt(values) / 2)).astype(np.float32))
    spectrum = np.array(out)
    if name != "four":
        return spectrum[None]
    return np.array([spectrum, spectrum * 1.01, spectrum * 0 + 50.0,
                     np.sqrt(spectrum)]).astype(np.float32)


def frame(name):
    """A 2-D frame, the dispersion along the columns."""
    rng = np.random.default_rng(sum(map(ord, name)))
    y, x = np.mgrid[0:N, 0:120].astype(float)
    level = _lamp(y) if name == "flat" else 700.0 + 0.5 * y
    out = np.zeros((N, 120))
    for i in range(FIBRES):
        centre = 10.0 + 14.0 * i + 0.006 * y + (0.6 if name == "sky" else 0.0)
        out += level * THROUGHPUT[i] * np.exp(-0.5 * ((x - centre) / 1.6) ** 2)
    return (out + rng.normal(0.0, 3.0, out.shape)).astype(np.float32)


SPECTRA = ("obj", "obj2", "own", "four", "flat.ms", "sky.ms", "few.ms")
THRU = "".join(f"{i} {v}\n" for i, v in enumerate(THROUGHPUT, 1))


def _frames(folder):
    from astropy.io import fits

    for name in ("flat", "sky"):
        fits.writeto(folder / f"{name}.fits", frame(name),
                     fits.Header({"DISPAXIS": 2, "OBJECT": name}), overwrite=True)
    (folder / "thru.txt").write_text(THRU, encoding="utf-8")
    (folder / "some.txt").write_text("1 2.\n3 0.5\n", encoding="utf-8")


def write(folder: Path) -> None:
    from astropy.io import fits

    folder.mkdir(parents=True, exist_ok=True)
    _frames(folder)
    for name in SPECTRA:
        data, header = bands(name), fits.Header()
        header["OBJECT"] = name
        header["WCSDIM"] = data.ndim if name == "four" else 2
        for axis in (1, 2, 3) if name == "four" else (1, 2):
            header[f"CTYPE{axis}"] = "MULTISPE" if axis < 3 else "LINEAR"
            header[f"CD{axis}_{axis}"] = 1.0
            header[f"LTM{axis}_{axis}"] = 1.0
        header["WAT0_001"] = "system=multispec"
        header["WAT1_001"] = "wtype=multispec label=Wavelength units=angstroms"
        text = "wtype=multispec " + " ".join(
            f'spec{i} = "{ap} {beam} 0 {w1!r} {dw!r} {N} 0. {ap * 10 - 3}. {ap * 10 + 3}."'
            for i, (ap, beam, w1, dw, _) in enumerate(_rows(name), 1))
        for i in range(0, len(text), 68):
            header[f"WAT2_{i // 68 + 1:03d}"] = text[i:i + 68]
        if name == "four":
            header["WAT3_001"] = "wtype=linear"
            for i, band in enumerate(("spectrum", "raw", "background", "sigma"), 1):
                header[f"BANDID{i}"] = band
        for i, (ap, beam, *_, title) in enumerate(_rows(name), 1):
            header[f"APNUM{i}"] = f"{ap} {beam} {ap * 10 - 3}. {ap * 10 + 3}."
            header[f"APID{i}"] = title
        fits.writeto(folder / f"{name}.fits", data if name == "four" else data[0], header,
                     overwrite=True)


def spectra(folder: Path) -> None:
    from astropy.io import fits

    from harwood.core import spectrum

    _frames(folder)
    pixel = np.arange(1.0, N + 1.0)
    for name in SPECTRA:
        data = bands(name).astype(float)
        columns = ("flux", "raw", "sky", "error")[:len(data)]
        spectrum.write(folder / f"{name}.fits", [spectrum.Aperture(
            number=ap, centre=10.0 * ap, low=-3.0, high=3.0, pixel=pixel, title=title,
            wavelength=w1 + dw * (pixel - 1), beam=beam,
            **{c: data[k, i] for k, c in enumerate(columns)})
            for i, (ap, beam, w1, dw, title) in enumerate(_rows(name))],
            header=fits.Header({"OBJECT": name}))


if __name__ == "__main__":
    write(Path(sys.argv[1]))
