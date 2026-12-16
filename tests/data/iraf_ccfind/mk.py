"""ccfind's test data: a 500 x 400 frame of gaussian stars on a noisy sky,
with and without a TAN WCS (0.5"/px, rotated 3 degrees, 10:00:30 +2:20 at
250.5, 200.5) and RA / DEC / EQUINOX keywords; a catalogue of the stars'
ra and dec from that WCS, with some off the frame, some on empty sky that
cannot be centred, and lines it cannot read."""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

rng = np.random.default_rng(41)
nx, ny = 500, 400
w = WCS(naxis=2)
w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
w.wcs.crval = [150.125, 2.3333]
w.wcs.crpix = [250.5, 200.5]
t = np.radians(3.0)
s = 0.5 / 3600.0
w.wcs.cd = [[-s * np.cos(t), s * np.sin(t)], [s * np.sin(t), s * np.cos(t)]]
w.wcs.radesys = "FK5"
w.wcs.equinox = 2000.0

n = 30
x = rng.uniform(15, nx - 15, n)
y = rng.uniform(15, ny - 15, n)
flux = rng.uniform(2000, 20000, n)
yy, xx = np.mgrid[1:ny + 1, 1:nx + 1]
img = 100.0 + rng.normal(0, 3.0, (ny, nx))
for xi, yi, f in zip(x, y, flux):
    img += f / (2 * np.pi * 1.8 ** 2) * np.exp(-((xx - xi) ** 2 + (yy - yi) ** 2) / (2 * 1.8 ** 2))
img = img.astype(np.float32)

h = fits.PrimaryHDU(img)
h.header["OBJECT"] = "ccfind test"
h.header["RA"] = "10:00:30.00"
h.header["DEC"] = "2:19:59.9"
h.header["EQUINOX"] = 2000.0
h.header["RASYS"] = "fk5"
h.writeto("im.fits", overwrite=True)
hw = fits.PrimaryHDU(img)
hw.header["OBJECT"] = "ccfind test"
# CDi_j written out: IRAF 2.18 reads astropy's PCi_j + CDELT as a unit CD
for k, v in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.125),
             ("CRVAL2", 2.3333), ("CRPIX1", 250.5), ("CRPIX2", 200.5),
             ("CD1_1", w.wcs.cd[0][0]), ("CD1_2", w.wcs.cd[0][1]),
             ("CD2_1", w.wcs.cd[1][0]), ("CD2_2", w.wcs.cd[1][1]),
             ("RADESYS", "FK5"), ("EQUINOX", 2000.0)):
    hw.header[k] = v
hw.writeto("imwcs.fits", overwrite=True)
fits.PrimaryHDU(np.zeros((2, 40, 50), dtype=np.float32)).writeto("cube.fits",
                                                                  overwrite=True)

ra, dec = w.all_pix2world(x, y, 1)
# empty sky and off the frame
ex, ey = np.array([30.0, 470.0, -40.0, 560.0]), np.array([385.0, 20.0, 200.0, 100.0])
era, edec = w.all_pix2world(ex, ey, 1)
with open("cat.txt", "w") as f:
    f.write("# ra dec name\n\n")
    for i in range(n):
        f.write(f"{ra[i] / 15:.8f} {dec[i]:.7f} s{i}\n" if i % 4 else
                f"  {ra[i] / 15:.8f}\t{dec[i]:.7f}\n")
    for i in range(4):
        f.write(f"{era[i] / 15:.8f} {edec[i]:.7f} e{i}\n")
    f.write("10.0\n")
    f.write("abc 2.3\n")
    f.write("10.0 xyz\n")
with open("cat_deg.txt", "w") as f:
    for i in range(n):
        f.write(f"{ra[i]:.7f} {dec[i]:.7f}\n")
with open("cat_cols.txt", "w") as f:
    for i in range(n):
        f.write(f"s{i} 15.0 {ra[i] / 15:.8f} {dec[i]:.7f}\n")
# the same stars in galactic coordinates and in B1950
from astropy.coordinates import SkyCoord, FK4
import astropy.units as u
c = SkyCoord(ra * u.deg, dec * u.deg, frame="fk5")
g = c.galactic
with open("cat_gal.txt", "w") as f:
    for a, b in zip(g.l.deg, g.b.deg):
        f.write(f"{a:.7f} {b:.7f}\n")
b = c.transform_to(FK4(equinox="B1950"))
with open("cat_b1950.txt", "w") as f:
    for a, d in zip(b.ra.deg / 15, b.dec.deg):
        f.write(f"{a:.8f} {d:.7f}\n")
