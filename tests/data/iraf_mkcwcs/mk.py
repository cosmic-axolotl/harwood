"""A plain 2-D image, a cube, and the TAN image of iraf_wcscopy."""
import numpy as np
from astropy.io import fits
fits.PrimaryHDU(np.zeros((40, 30), dtype=np.float32), fits.Header([("OBJECT", "plain")])).writeto("plain.fits", overwrite=True)
fits.PrimaryHDU(np.zeros((5, 20, 10), dtype=np.float32), fits.Header([("OBJECT", "cube")])).writeto("cube.fits", overwrite=True)
