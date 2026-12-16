"""ccsetwcs's test data: the solutions IRAF's ccmap wrote (gathered by
tests/data/iraf_cctran/mk.py into sol.db) and images to write them into."""

import shutil
from pathlib import Path

import numpy as np
from astropy.io import fits

here = Path(__file__).parent
shutil.copy(here.parent / "iraf_cctran" / "sol.db", "sol.db")


def image(name, shape=(400, 500), **cards):
    h = fits.PrimaryHDU(np.zeros(shape, dtype=np.float32))
    h.header["OBJECT"] = "ccsetwcs test"
    for k, v in cards.items():
        h.header[k] = v
    h.writeto(f"{name}.fits", overwrite=True)


image("im")
image("imphys", LTV1=-10.0, LTV2=-20.0, LTM1_1=1.0, LTM2_2=1.0)
image("imwcs", RADECSYS="FK4", EQUINOX=1950.0, CTYPE1="RA---SIN", CTYPE2="DEC--SIN",
      CRVAL1=33.0, CRVAL2=-20.0, CRPIX1=100.0, CRPIX2=80.0, CDELT1=-0.001,
      CDELT2=0.001, CROTA2=10.0, EPOCH=1950.0)
image("cube", shape=(3, 40, 50))
with open("sinproj", "w") as f:
    f.write("sin\n")
