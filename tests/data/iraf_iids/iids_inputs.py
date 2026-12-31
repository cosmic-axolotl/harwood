"""The spectra tests/data/iraf_iids/run.py gave IRAF, one to a file as the IIDS and the IRS
wrote them. Made here and in the test alike: nothing random but the seeds."""

import numpy as np
from astropy.io import fits

NPIX = 96
W0, WPC = 4000.0, 20.0


def spectrum(folder, name, seed, level, npix=NPIX, tilt=0.0, kind="f4", lines=1, **cards):
    noise = np.random.default_rng(seed)
    x = np.linspace(-1, 1, npix)
    shape = level * (1 + tilt * x - 0.3 * x * x)
    data = noise.poisson(np.maximum(shape, 0), (lines, npix)).astype(kind)
    hdu = fits.PrimaryHDU(data if lines > 1 else data[0])
    for key, value in cards.items():
        hdu.header[key.replace("_", "-")] = value
    hdu.writeto(folder / f"{name}.fits")


WAVES = {"CTYPE1": "LAMBDA", "CRPIX1": 1.0, "CRVAL1": W0, "CDELT1": WPC, "CD1_1": WPC,
         "DC_FLAG": 0}
PLACE = {"UT": "05:10:20.0", "ST": "12:30:00.0", "RA": "12:00:00.0", "DEC": "20:15:30.0",
         "HA": "00:30:00.0"}


def write(folder) -> None:
    # n: two apertures, the telescope moved between them: O0 S1, S0 O1, S0 O1, O0 S1
    order = [(0, 1), (1, 0), (0, 0), (1, 1), (0, 0), (1, 1), (0, 1), (1, 0)]
    for k, (beam, oflag) in enumerate(order, 1):
        spectrum(folder, f"n.{k:04d}", 10 + k, 900.0 + 700 * oflag + 60 * k, tilt=0.2,
                 kind="i2" if k > 6 else "f4", OBJECT=f"star {(k + 1) // 2}",
                 BEAM_NUM=beam, OFLAG=oflag, EXPOSURE=60.0, ITIME=60.0,
                 AIRMASS=1.1 + 0.05 * k, **WAVES, **PLACE)
    # m: no airmass, each its own exposure
    for k, (beam, oflag) in enumerate(order[:4], 1):
        place = dict(PLACE)
        if k > 2:
            del place["HA"]
        spectrum(folder, f"m.{k:04d}", 30 + k, 500.0 + 900 * oflag, OBJECT=f"field {k}",
                 BEAM_NUM=beam, OFLAG=oflag, EXPTIME=30.0 * (1 + k // 3),
                 OBSERVAT="ctio", **WAVES, **place)
    # c: flux calibrated, exposures that differ
    for k, itime in enumerate((30.0, 90.0, 60.0, 45.0), 1):
        spectrum(folder, f"c.{k:04d}", 40 + k, 2000.0, OBJECT=f"cal {k}", BEAM_NUM=(k + 1) % 2,
                 EXPOSURE=itime, CA_FLAG=0, EX_FLAG=0, AIRMASS=1.2, **WAVES)
    # f: flats of two apertures, not in wavelength; a bad pixel, and an empty one
    for k in range(1, 5):
        spectrum(folder, f"f.{k:04d}", 50 + k, 20000.0, tilt=0.4, OBJECT=f"quartz {k}",
                 BEAM_NUM=(k + 1) % 2, OFLAG=1, EXPOSURE=100.0)
        with fits.open(folder / f"f.{k:04d}.fits", mode="update", memmap=False) as hdus:
            hdus[0].data[40] *= 1.5
            hdus[0].data[70] *= 0.6
    # g: what is made to be divided by
    for beam in (0, 1):
        spectrum(folder, f"g.{beam:04d}", 60 + beam, 400.0, npix=NPIX - 6 * beam,
                 OBJECT=f"flat {beam}", BEAM_NUM=beam)
        with fits.open(folder / f"g.{beam:04d}.fits", mode="update", memmap=False) as hdus:
            hdus[0].data = (hdus[0].data / 400).astype("f4")
            hdus[0].data[5] = 0
    # d: some done already, each flag
    spectrum(folder, "d.0001", 71, 800.0, OBJECT="divided", QD_FLAG=0, EXPOSURE=20.0)
    spectrum(folder, "d.0002", 72, 800.0, OBJECT="power law too", CO_FLAG=1, EXPOSURE=20.0)
    spectrum(folder, "d.0003", 73, 800.0, OBJECT="dead time only", CO_FLAG=0, EXPOSURE=20.0)
    spectrum(folder, "d.0004", 74, 16000.0, OBJECT="saturated", EXPOSURE=20.0)
    # w: the dispersion as the mountain's reduction left it, and one with none
    for k, terms in enumerate(((5200.1234, 900.56789, -3.25, 0.12349), (6100.5, 1200.25)), 1):
        spectrum(folder, f"w.{k:04d}", 80 + k, 300.0, OBJECT=f"arc {k}", DF_FLAG=len(terms),
                 **{f"DF{i}": t for i, t in enumerate(terms, 1)})
    spectrum(folder, "w.0003", 83, 300.0, OBJECT="no terms")
    # t: two lines to an image
    spectrum(folder, "t.0001", 90, 700.0, lines=2, OBJECT="two lines", EXPOSURE=12.5)
    # b: cannot be switched: two objects first, one in pixels, one switched already
    spectrum(folder, "b.0001", 91, 700.0, OBJECT="o", OFLAG=1, EXPOSURE=10.0, AIRMASS=1.0,
             **WAVES)
    spectrum(folder, "b.0002", 92, 700.0, OBJECT="o", OFLAG=1, EXPOSURE=10.0, AIRMASS=1.0,
             **WAVES)
    spectrum(folder, "b.0003", 93, 700.0, OBJECT="pixels", OFLAG=1, EXPOSURE=10.0)
    spectrum(folder, "b.0004", 94, 700.0, OBJECT="done", OFLAG=1, EXPOSURE=10.0, BS_FLAG=1,
             AIRMASS=1.0, **WAVES)
    (folder / "keys").write_text(
        "20 1 1 e\n20 1 1 /\n20 1 1 f\n20 1 1 o\n20 1 1 i\n20 1 1 s\n20 1 1 l\n20 1 1 u\n"
        "20 1 1 n\n20 1 1 r\n20 1 1 q\n")
    (folder / "keys2").write_text("20 1 1 i\n20 1 1 e\n20 1 1 i\n20 1 1 q\n")
