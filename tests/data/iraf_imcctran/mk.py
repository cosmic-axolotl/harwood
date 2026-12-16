"""Images in projections the CD matrix cannot follow (CAR, AIT) and an
FK4 image with a SIN projection and CDELT/CROTA2."""
import numpy as np
from astropy.io import fits

def img(name, shape, cards):
    h = fits.Header()
    h["OBJECT"] = name
    for k, v in cards:
        h[k] = v
    fits.PrimaryHDU(np.zeros(shape, dtype=np.float32), h).writeto(f"{name}.fits", overwrite=True)

img("rcar", (30, 60), [("CTYPE1", "RA---CAR"), ("CTYPE2", "DEC--CAR"), ("CRVAL1", 180.0),
    ("CRVAL2", 0.0), ("CRPIX1", 30.5), ("CRPIX2", 15.5), ("CD1_1", -2.0), ("CD2_2", 2.0),
    ("RADECSYS", "FK5"), ("EQUINOX", 2000.0)])
img("rsin", (40, 40), [("CTYPE1", "RA---SIN"), ("CTYPE2", "DEC--SIN"), ("CRVAL1", 266.4),
    ("CRVAL2", -28.94), ("CRPIX1", 20.0), ("CRPIX2", 21.0), ("CDELT1", -0.001),
    ("CDELT2", 0.001), ("CROTA2", 15.0), ("EQUINOX", 1950.0), ("EPOCH", 1950.0)])
