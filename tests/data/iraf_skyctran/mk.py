"""A galactic image, an FK4 image, and the coordinate lists."""
import numpy as np
from astropy.io import fits

def img(name, shape, cards):
    h = fits.Header()
    h["OBJECT"] = name
    for k, v in cards:
        h[k] = v
    fits.PrimaryHDU(np.zeros(shape, dtype=np.float32), h).writeto(f"{name}.fits", overwrite=True)

img("rgal", (40, 50), [("CTYPE1", "GLON-TAN"), ("CTYPE2", "GLAT-TAN"), ("CRVAL1", 121.17),
    ("CRVAL2", -21.57), ("CRPIX1", 25.5), ("CRPIX2", 20.5), ("CD1_1", -0.0005),
    ("CD2_2", 0.0005), ("CD1_2", 0.00004), ("CD2_1", -0.00003)])
img("rfk4", (60, 40), [("CTYPE1", "DEC--TAN"), ("CTYPE2", "RA---TAN"), ("CRVAL1", 40.9),
    ("CRVAL2", 10.0), ("CRPIX1", 20.0), ("CRPIX2", 30.0), ("CD1_2", 0.0003),
    ("CD2_1", -0.0003), ("EQUINOX", 1950.0), ("RADECSYS", "FK4"), ("DATE-OBS", "1987-03-14")])

open("radec.txt", "w").write(
    "# ra dec name\n"
    "10:00:24.0  2:12:00 a\n"
    "\n"
    "10:00:25.2\t2:11:52.8 b 1.5\n"
    "  0:40:00   41:16:09   c\n"
    "15.0 -45.5\n"
    "  23:59:59.99  -89:59:59.9 pole\n"
    "  5:30\n"
    "  xx  10:00 bad\n")
open("deg.txt", "w").write(
    "150.1   2.2\n"
    "10.1675 41.2691\n"
    "266.405 -28.936\n"
    "0.0 0.0\n")
open("pm.txt", "w").write(
    "# ra dec pmra pmdec px rv\n"
    "14:39:36.5 -60:50:02 -0.4979 0.692 0.742 -21.6\n"
    "18:36:56.3 38:47:01 0.0172 0.287 0.129 -13.9\n"
    "6:45:08.9 -16:42:58 -0.0379 -1.211 INDEF 0\n"
    "1:00:00 10:00:00 INDEF 0.1\n")
open("xy.txt", "w").write(
    "  1.0   1.0  a\n"
    "10.25  20.5  b\n"
    "30 25\n"
    "15.123456789 33.9 c\n"
    "50 40\n")
open("gal.txt", "w").write(
    "121.17 -21.57\n"
    "0.0 0.0\n"
    "359.9 89.5\n")
