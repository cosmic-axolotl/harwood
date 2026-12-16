"""Images for wcsreset and wcsedit beyond those of iraf_wcscopy."""
import numpy as np
from astropy.io import fits

def wr(name, shape, cards):
    h = fits.Header()
    h["OBJECT"] = name
    for k, v in cards:
        h[k] = v
    fits.PrimaryHDU(np.zeros(shape, dtype=np.float32), h).writeto(f"{name}.fits", overwrite=True)

W2 = ('wtype=multispec spec1 = "1 1 0 4000. 2. 50 0. 10.5 20.5" spec2 = "2 2 0 '
      '4010. 2. 50 0. 30.5 40.5" spec3 = "3 3 0 4020. 2. 50 0. 50.5 60.5"')
wr("ms", (3, 50), [
    ("WCSDIM", 2), ("CTYPE1", "MULTISPE"), ("CTYPE2", "MULTISPE"),
    ("CD1_1", 1.0), ("CD2_2", 1.0), ("LTM1_1", 1.0), ("LTM2_2", 1.0),
    ("WAT0_001", "system=multispec"),
    ("WAT1_001", "wtype=multispec label=Wavelength units=angstroms"),
] + [(f"WAT2_{i + 1:03d}", W2[i * 68:(i + 1) * 68]) for i in range((len(W2) + 67) // 68)])
wr("sp1d", (60,), [
    ("WCSDIM", 1), ("CTYPE1", "LINEAR"), ("CRVAL1", 5000.0), ("CRPIX1", 1.0),
    ("CDELT1", 1.5), ("CD1_1", 1.5), ("LTV1", -10.0), ("LTM1_1", 1.0), ("DC-FLAG", 0),
    ("WAT0_001", "system=equispec"),
    ("WAT1_001", "wtype=linear label=Wavelength units=angstroms"),
])
wr("lrot", (30, 40), [
    ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"),
    ("CRVAL1", 83.6), ("CRVAL2", 22.0), ("CRPIX1", 15.0), ("CRPIX2", 18.0),
    ("CD1_1", -0.0005), ("CD1_2", 0.0001), ("CD2_1", 0.0001), ("CD2_2", 0.0005),
    ("LTV1", 4.0), ("LTV2", -2.0),
    ("LTM1_1", 0.8660254037844386), ("LTM1_2", 0.5), ("LTM2_1", -0.5),
    ("LTM2_2", 0.8660254037844386),
])
