"""The frames of the echelle reductions' gold: IRAF's own demonstration data.

    python el_inputs.py --make <mkdoecslit folder> <mkdofoe folder> <scratch>
                                           (frames.npz, lines.json)
    python el_inputs.py <folder>                                        (the frames, as FITS)

The demonstration has one arc and one time for everything. Here there are two, the second
drifted 0.6 pixels, and the times of a night."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
#: name: (kind, UT, exposure)
SLIT = {"arc1": ("comp", "05:00:00", 60.0), "obj1": ("object", "05:20:00", 1200.0),
        "obj2": ("object", "06:10:00", 1200.0), "std": ("object", "06:40:00", 600.0),
        "arc2": ("comp", "07:30:00", 60.0)}
FOE = {"farc1": ("comp", "05:00:00", 60.0), "flat": ("flat", "04:00:00", 30.0),
       "fobj1": ("object", "05:20:00", 1200.0), "fobj2": ("object", "06:10:00", 1200.0),
       "farc2": ("comp", "07:30:00", 60.0)}
FROM = {"arc1": "Bdemoarc", "obj1": "Bdemoobj1", "obj2": "Bdemoobj2", "std": "Bdemostd",
        "farc1": "demoarc", "flat": "demoflat", "fobj1": "demoobj"}


def write(folder) -> None:
    from astropy.io import fits

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(HERE / "frames.npz") as frames:
        for name, (kind, ut, exposure) in (SLIT | FOE).items():
            header = fits.Header({
                "OBJECT": name, "IMAGETYP": kind, "DATE-OBS": "1991-11-26", "UT": ut,
                "EXPTIME": exposure, "RA": "06:37:02.0", "DEC": "06:08:52.0",
                "EPOCH": 1991.9, "ST": f"{int(ut[:2]) - 3:02d}{ut[2:]}", "DISPAXIS": 2,
                "GAIN": 1.0, "RDNOISE": 10.0, "OBSERVAT": "kpno", "CCDPROC": "done"})
            fits.PrimaryHDU(frames[name].astype(np.float32), header).writeto(
                folder / f"{name}.fits", overwrite=True)
        header["DISPAXIS"] = 1
        fits.PrimaryHDU(frames["obj1"].T.astype(np.float32), header).writeto(
            folder / "turned.fits", overwrite=True)


def make(slit: Path, foe: Path) -> None:
    from astropy.io import fits
    from scipy.ndimage import shift

    frames = {name: fits.getdata((slit if source[0] == "B" else foe) / f"{source}.fits")
              for name, source in FROM.items()}
    rng = np.random.default_rng(7)
    for new, old, drift in (("arc2", "arc1", 0.6), ("farc2", "farc1", 0.6),
                            ("fobj2", "fobj1", 0.3)):
        frames[new] = shift(frames[old].astype(float), (drift, 0), order=3, mode="nearest") \
            + rng.normal(0, 3, frames[old].shape)
    np.savez_compressed(HERE / "frames.npz",
                        **{k: np.rint(v).astype(np.int16) for k, v in frames.items()})
    # The lines to mark: where the demonstration's solution puts the bright ones.
    from harwood.core import ecidentify

    folder = Path(sys.argv[4])
    (folder / "database").mkdir(parents=True, exist_ok=True)
    demos = Path("/usr/lib/iraf/noao")
    (folder / "database" / "ecdemoarc.ec").write_text(
        (demos / "imred/echelle/demos/ecdofoe.dat").read_text(encoding="utf-8"),
        encoding="utf-8")
    text = (demos / "artdata/mkexamples/ecthorium.dat").read_text(encoding="utf-8")
    known = [tuple(map(float, row.split()[:2])) for row in text.splitlines()
             if row.strip() and row[0] != "#"]
    fit = ecidentify.read_record("demoarc.ec", folder).ecf
    pixels = np.arange(1.0, 257.0)
    lines = {}
    # The slit's frames were drawn 77.4 pixels further along than the fibres'.
    for kind, further in (("slit", 77.4), ("foe", 0.0)):
        for ap in (1, 2, 3):
            waves = np.array([fit.eval(ap, p - further) for p in pixels])
            inside = [(strength, wave, float(np.interp(wave, waves, pixels)))
                      for wave, strength in known if waves[12] < wave < waves[-12]]
            inside.sort(reverse=True)
            lines[f"{kind}{ap}"] = [[round(p, 2), w] for _, w, p in inside[:4]]
    (HERE / "lines.json").write_text(json.dumps(lines, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--make":
        make(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        write(sys.argv[1])
