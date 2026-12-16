"""The ccmap test data: images and coordinate lists made from a known
distorted gnomonic mapping, so every fit has something to find."""

import math

import numpy as np
from astropy.io import fits

RA0, DEC0 = 150.1234, 2.3456
S = 0.5 / 3600


def sky(x, y, xc=250.0, yc=200.0, rot=0.0):
    dx, dy = x - xc, y - yc
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    u, v = c * dx - s * dy, s * dx + c * dy
    xi = u * S + 3e-9 * u ** 2 + 2e-11 * u ** 3
    eta = v * S * 1.004 + 4e-9 * u * v
    xr, er = np.radians(xi), np.radians(eta)
    d0 = np.radians(DEC0)
    den = np.cos(d0) - er * np.sin(d0)
    ra = RA0 + np.degrees(np.arctan2(xr, den))
    dec = np.degrees(np.arctan2(np.sin(d0) + er * np.cos(d0), np.hypot(xr, den)))
    return ra, dec


def image(name, **cards):
    h = fits.PrimaryHDU(np.zeros((400, 500), dtype=np.float32))
    h.header["OBJECT"] = "ccmap test"
    for k, v in cards.items():
        h.header[k] = v
    h.writeto(f"{name}.fits", overwrite=True)


def write(name, rows, fmt):
    with open(name, "w") as f:
        f.write("# x y ra dec\n")
        for r in rows:
            f.write(fmt.format(*r))


rng = np.random.default_rng(7)
x = rng.uniform(5, 495, 40)
y = rng.uniform(5, 395, 40)
ra, dec = sky(x, y)
write("c_tan.txt", zip(x, y, ra / 15, dec), "{:.3f} {:.3f} {:.8f} {:.7f}\n")
write("c_deg.txt", zip(x, y, ra, dec), "{:.3f}\t{:.3f}\t{:.7f}\t{:.7f}\n")
write("c_rad.txt", zip(x, y, np.radians(ra), np.radians(dec)), "{:.3f} {:.3f} {:.10f} {:.10f}\n")
write("c_cols.txt", zip(ra / 15, dec, x, y, range(40)), "{:.8f} {:.7f} {:.3f} {:.3f} star{}\n")
write("c_a.txt", zip(x[:20], y[:20], ra[:20] / 15, dec[:20]), "{:.3f} {:.3f} {:.8f} {:.7f}\n")
write("c_b.txt", zip(x[20:], y[20:], ra[20:] / 15, dec[20:]), "{:.3f} {:.3f} {:.8f} {:.7f}\n")
write("c_short.txt", zip(x[:2], y[:2], ra[:2] / 15, dec[:2]), "{:.3f} {:.3f} {:.8f} {:.7f}\n")
with open("c_empty.txt", "w") as f:
    f.write("# nothing here\n\n   # nor here\n")
with open("c_mixed.txt", "w") as f:
    f.write("# mixed\n")
    for i in range(30):
        if i % 7 == 3:
            f.write(f"{x[i]:.3f} {y[i]:.3f} junk {dec[i]:.7f}\n")
        elif i % 7 == 5:
            f.write(f"{x[i]:.3f} {y[i]:.3f}\n")
        else:
            f.write(f"  {x[i]:.3f}\t{y[i]:.3f}  {ra[i] / 15:.8f} {dec[i]:.7f}  extra\n")
# outliers for rejection
ro, do = ra.copy(), dec.copy()
ro[[4, 17]] += 3.0 / 3600
do[29] -= 2.5 / 3600
write("c_out.txt", zip(x, y, ro / 15, do), "{:.3f} {:.3f} {:.8f} {:.7f}\n")
# galactic positions of the same stars
from astropy.coordinates import SkyCoord
import astropy.units as u
g = SkyCoord(ra * u.deg, dec * u.deg, frame="fk5").galactic
write("c_gal.txt", zip(x, y, g.l.deg, g.b.deg), "{:.3f} {:.3f} {:.8f} {:.8f}\n")
# a rotated field
ra2, dec2 = sky(x, y, rot=33.0)
write("c_rot.txt", zip(x, y, ra2 / 15, dec2), "{:.3f} {:.3f} {:.8f} {:.7f}\n")

image("im")
image("imkey", RA="10:00:29.15", DEC="2:20:49.2", EPOCH=1950.0, XPIX=235.5, YPIX=210.25)
image("imphys", LTV1=-10.0, LTV2=-20.0, LTM1_1=1.0, LTM2_2=1.0)
# an image with a TAN WCS a little off, for the tweak
image("imwcs", RADECSYS="FK5", EQUINOX=2000.0, CTYPE1="RA---TAN", CTYPE2="DEC--TAN",
      CRVAL1=150.1240, CRVAL2=2.3450, CRPIX1=250.0, CRPIX2=200.0,
      CD1_1=-S * 0 + S, CD1_2=0.0, CD2_1=0.0, CD2_2=S)
with open("tanproj", "w") as f:
    f.write("tan\nlongpole 180\n")
