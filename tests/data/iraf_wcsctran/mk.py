"""A cube with a celestial and a wavelength axis, an image whose WCS carries
format attributes, and the coordinate lists."""
import numpy as np
from astropy.io import fits

h = fits.Header()
for k, v in [("OBJECT", "cube"), ("WCSDIM", 3), ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"),
             ("CTYPE3", "LINEAR"), ("CRVAL1", 83.6), ("CRVAL2", 22.01), ("CRVAL3", 6500.0),
             ("CRPIX1", 10.5), ("CRPIX2", 15.5), ("CRPIX3", 2.0),
             ("CD1_1", -0.0002), ("CD1_2", 0.00003), ("CD2_1", 0.00002), ("CD2_2", 0.0002),
             ("CD3_3", 1.5), ("LTM1_1", 1.0), ("LTM2_2", 1.0), ("LTM3_3", 1.0),
             ("WAT0_001", "system=image"), ("WAT1_001", "wtype=tan axtype=ra"),
             ("WAT2_001", "wtype=tan axtype=dec"),
             ("WAT3_001", "wtype=linear label=Wavelength units=Angstroms")]:
    h[k] = v
fits.PrimaryHDU(np.zeros((6, 30, 20), dtype=np.float32), h).writeto("cube.fits", overwrite=True)

h = fits.Header()
for k, v in [("OBJECT", "fmt"), ("WCSDIM", 2), ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"),
             ("CRVAL1", 201.365), ("CRVAL2", -43.019), ("CRPIX1", 25.0), ("CRPIX2", 20.0),
             ("CD1_1", -0.00025), ("CD2_2", 0.00025), ("LTV1", -4.0), ("LTV2", 3.0),
             ("LTM1_1", 0.5), ("LTM2_2", 0.5),
             ("WAT0_001", "system=image"),
             ("WAT1_001", "wtype=tan axtype=ra format=%12.3H"),
             ("WAT2_001", "wtype=tan axtype=dec format=%11.2h")]:
    h[k] = v
fits.PrimaryHDU(np.zeros((40, 50), dtype=np.float32), h).writeto("fmt.fits", overwrite=True)

open("xy.txt", "w").write(
    "# x y mag\n"
    "  1.0   1.0   12.5\n"
    "\n"
    "10.25\t20.5  13.1 star\n"
    " 30   25 14\n"
    "  15.123456789  33.9  9.99\n"
    "   5.5\n"
    "  abc  4 1\n"
    "  INDEF 4 1\n"
    "    # indented comment\n"
    "  50 40 1.\n")
open("radec.txt", "w").write(
    "150.1 2.2 a\n"
    "150.105   2.198 b\n"
    "10.0067 2.2005 c\n"
    "149.98 2.21\n")
open("xyz.txt", "w").write(
    "1 1 1\n"
    "10.5 15.5 2\n"
    "20 30 6\n"
    "3.25 7.75 4.5 extra\n")
open("w1.txt", "w").write(
    "5000.0\n"
    "5012.25  flux\n"
    "4999\n")
