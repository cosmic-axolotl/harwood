"""starfind's test data: a 300 x 260 frame of gaussian stars (HWHM ~1.5 px)
on a noisy sky -- some close pairs, some on the edges, a few saturated at
30000, an elongated one and two hot pixels -- with a TAN WCS written as
CDi_j, and a small 1-D-ish strip."""

import numpy as np
from astropy.io import fits

rng = np.random.default_rng(73)
nx, ny = 300, 260
yy, xx = np.mgrid[1:ny + 1, 1:nx + 1]
img = 200.0 + rng.normal(0, 5.0, (ny, nx))
sig = 1.5 / 1.1774
stars = [(rng.uniform(3, nx - 3), rng.uniform(3, ny - 3), rng.uniform(800, 40000))
         for _ in range(60)]
stars += [(100.0, 100.0, 20000.0), (104.5, 101.0, 15000.0),        # a close pair
          (1.4, 50.2, 9000.0), (299.6, 120.3, 9000.0), (150.2, 1.1, 9000.0),
          (77.7, 259.8, 9000.0)]                                      # on the edges
for x0, y0, f in stars:
    img += f / (2 * np.pi * sig ** 2) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2)
                                               / (2 * sig ** 2))
img += 6000.0 * np.exp(-((xx - 220.3) ** 2 / (2 * 3.5 ** 2) + (yy - 60.6) ** 2 / (2 * 1.1 ** 2)))
img[30, 40] += 5000.0
img[200, 250] += 8000.0
img = np.minimum(img, 30000.0).astype(np.float32)
h = fits.PrimaryHDU(img)
h.header["OBJECT"] = "starfind test"
s = 0.4 / 3600.0
t = np.radians(10.0)
for k, v in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 210.5),
             ("CRVAL2", -30.25), ("CRPIX1", 150.5), ("CRPIX2", 130.5),
             ("CD1_1", -s * np.cos(t)), ("CD1_2", s * np.sin(t)),
             ("CD2_1", s * np.sin(t)), ("CD2_2", s * np.cos(t)),
             ("RADESYS", "FK5"), ("EQUINOX", 2000.0), ("LTV1", -10.0), ("LTV2", 5.0)):
    h.header[k] = v
h.writeto("im.fits", overwrite=True)
fits.PrimaryHDU(img[100:140, :]).writeto("strip.fits", overwrite=True)
