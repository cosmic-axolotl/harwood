"""rvreidlines' gabarito inputs: python inputs.py <folder> (harwood's venv).

rvidlines' spectra (../iraf_rvidlines/rvid_inputs.py) plus the same galaxy at 900
km/s and at 2400 km/s, the G star at -100 km/s, the pair at 800 and 1550 km/s, and the
reference records rvidlines would have written: the galaxy's five emission
lines, the star's absorption lines, the pair's two apertures (and one with
aperture 1 only), the slit's middle line, and a galaxy record with the
[N II] 6548 line twice (to see minsep drop one)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "iraf_rvidlines"))
import rvid_inputs as R  # noqa: E402

C = R.C
NAMES = {6548.06: "[NII]", 6562.82: "H-alpha", 6583.57: "[NII]", 6716.44: "[SII]",
         6730.82: "[SII]", 4861.33: "H-beta", 5167.32: "Mg b1", 5172.68: "Mg b2",
         5183.60: "Mg b3", 5269.54: "Fe I"}


def record(name, section, w0, dw, v, rests, ftype, extra=""):
    rows = []
    for rest in rests:
        obs = rest * (1 + v / C)
        pix = (obs - w0) / dw + 1
        rows.append(f"\t    {pix:10.2f} {obs:10.8g} {rest:10.8g}   4.0 {ftype} 1 "
                    f"{NAMES.get(rest, '')}\n")
    return (f"# Mon 10:00:00 01-Jun-2026\nbegin\tidentify {name}{section}\n"
            f"\tid\t{name}\n\ttask\tidentify\n\timage\t{name}{section}\n{extra}"
            f"\tfeatures\t{len(rows)}\n" + "".join(rows) +
            f"\tredshift\t{v / C:.8g}\n\tredshift_rms\t1.0E-5\n\n")


def write(where: Path) -> None:
    R.write(where)
    rng = np.random.default_rng(11)
    w = 6300.0 + 1.1 * np.arange(800)
    R.linear(where, "galaxy2", 6300.0, 1.1, R.emit(w, 900.0 / C, 2.2)
             + rng.normal(0, 1.5, w.size), **R.HEAD)
    R.linear(where, "galaxy3", 6300.0, 1.1, R.emit(w, 2400.0 / C, 2.2)
             + rng.normal(0, 1.5, w.size), **R.HEAD)
    ws = 4800.0 + 0.8 * np.arange(700)
    R.linear(where, "star2", 4800.0, 0.8, R.absorb(ws, -100.0 / C, 1.4)
             + rng.normal(0, 2.0, ws.size), **R.HEAD)
    from astropy.io import fits

    with fits.open(where / "pair.fits") as hdul:
        h = hdul[0].header.copy()
    two = np.vstack([R.emit(w, v / C, 2.2) + rng.normal(0, 1.5, w.size)
                     for v in (800.0, 1550.0)]).astype(np.float32)
    h["OBJECT"] = "pair2"
    fits.writeto(where / "pair2.fits", two, h, overwrite=True)
    db = where / "database"
    db.mkdir(exist_ok=True)
    gal = [6548.06, 6562.82, 6583.57, 6716.44, 6730.82]
    aps = "\taperture\t{0}\n\taplow\t{1}\n\taphigh\t{2}\n"
    one = aps.format(1, 100., 110.)
    (db / "idgalaxy").write_text(record("galaxy", " - Ap 1", 6300.0, 1.1, 780.0, gal, 1, one))
    (db / "idstar").write_text(record("star", " - Ap 1", 4800.0, 0.8, -150.0,
                                      [4861.33, 5167.32, 5172.68, 5183.60, 5269.54], 2, one))
    (db / "idpair").write_text(
        record("pair", " - Ap 3", 6300.0, 1.1, 780.0, gal, 1, aps.format(3, 10., 20.))
        + record("pair", " - Ap 5", 6300.0, 1.1, 1500.0, gal, 1, aps.format(5, 30., 40.)))
    (db / "idpairone").write_text(
        record("pairone", " - Ap 3", 6300.0, 1.1, 780.0, gal, 1, aps.format(3, 10., 20.)))
    (db / "idslit").write_text(record("slit", "[*,8]", 6300.0, 1.1, 600.0 + 24.0 * 7,
                                      gal, 1))
    (db / "idgaltwin").write_text(record("galtwin", " - Ap 1", 6300.0, 1.1, 780.0,
                                         [6548.06, 6548.06, 6562.82, 6583.57, 6716.44], 1,
                                         one))
    import shutil

    shutil.copy(where / "pair.fits", where / "pairone.fits")
    shutil.copy(where / "galaxy.fits", where / "galtwin.fits")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
