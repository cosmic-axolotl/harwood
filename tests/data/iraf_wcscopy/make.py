import numpy as np
from astropy.io import fits
d = np.arange(60*50, dtype=np.float32).reshape(50, 60)
def w(name, cards):
    h = fits.Header()
    for k, v in cards: h[k] = v
    fits.PrimaryHDU(d, h).writeto(name, overwrite=True)
# reference with TAN WCS + CD + RADECSYS/EQUINOX/MJD-WCS
w("rtan.fits", [("OBJECT", "rtan"), ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.1),
    ("CRVAL2", 2.2), ("CRPIX1", 30.5), ("CRPIX2", 25.5), ("CD1_1", -2.8e-4), ("CD1_2", 1.0e-5),
    ("CD2_1", 1.2e-5), ("CD2_2", 2.8e-4), ("RADECSYS", "FK5"), ("EQUINOX", 2000.0), ("MJD-WCS", 51544.5)])
# reference with CDELT, EPOCH, no RADECSYS, LTV/LTM
w("rdelt.fits", [("OBJECT", "rdelt"), ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 10.0),
    ("CRVAL2", -30.0), ("CRPIX1", 12.0), ("CRPIX2", 14.0), ("CDELT1", -1e-3), ("CDELT2", 1e-3),
    ("EPOCH", 1950.0), ("LTV1", -5.0), ("LTV2", -3.0), ("LTM1_1", 1.0), ("LTM2_2", 1.0)])
# linear reference (spectrum-like)
w("rlin.fits", [("OBJECT", "rlin"), ("CTYPE1", "LINEAR"), ("CRVAL1", 4000.0), ("CRPIX1", 1.0),
    ("CDELT1", 2.5), ("CD1_1", 2.5), ("CD2_2", 1.0), ("WCSDIM", 2), ("WAT0_001", "system=world"),
    ("WAT1_001", "wtype=linear label=Wavelength units=Angstroms"), ("WAT2_001", "wtype=linear")])
# reference with no WCS at all
w("rnone.fits", [("OBJECT", "rnone")])
# targets: one with its own WCS + EPOCH/RADECSYS/MJD-WCS, one plain
w("ttan.fits", [("OBJECT", "ttan"), ("CTYPE1", "RA---SIN"), ("CTYPE2", "DEC--SIN"), ("CRVAL1", 1.0),
    ("CRVAL2", 1.0), ("CRPIX1", 1.0), ("CRPIX2", 1.0), ("CDELT1", 1.0), ("CDELT2", 1.0),
    ("PC1_2", 0.1), ("RADECSYS", "ICRS"), ("EPOCH", 1980.0), ("MJD-WCS", 40000.0), ("FILTER", "V")])
w("tplain.fits", [("OBJECT", "tplain"), ("FILTER", "R")])
w("rrot.fits", [("OBJECT", "rrot"), ("CTYPE1", "RA---SIN"), ("CTYPE2", "DEC--SIN"), ("CRVAL1", 200.0),
    ("CRVAL2", 45.0), ("CRPIX1", 20.0), ("CRPIX2", 22.0), ("CDELT1", -2e-4), ("CDELT2", 2e-4),
    ("CROTA2", 30.0), ("LTV1", 3.0), ("LTV2", -4.5), ("LTM1_1", 0.5), ("LTM2_2", 0.5), ("RADECSYS", "FK4")])
w("rwave.fits", [("OBJECT", "rwave"), ("CTYPE1", "WAVE"), ("CRVAL1", 5000.0), ("CRPIX1", 3.0), ("CD1_1", 1.25),
    ("CD2_2", 2.0), ("CRVAL2", 7.0)])
w("rlong.fits", [("OBJECT", "rlong"), ("CTYPE1", "LINEAR"), ("CRVAL1", 1.0), ("CD1_1", 1.0), ("CD2_2", 1.0),
    ("WAT0_001", "system=world"), ("WAT1_001", "wtype=linear label=\"A rather long axis label that wi"),
    ("WAT1_002", "ll not fit in one card at all\" units=meters")])
w("rglon.fits", [("OBJECT", "rglon"), ("CTYPE1", "GLON-CAR"), ("CTYPE2", "GLAT-CAR"), ("CRVAL1", 120.0),
    ("CRVAL2", -5.0), ("CRPIX1", 1.0), ("CRPIX2", 1.0), ("CD1_1", -0.01), ("CD2_2", 0.01), ("EQUINOX", 1950.5)])
w("tmany.fits", [("OBJECT", "tmany"), ("WCSDIM", 3), ("CTYPE1", "LINEAR"), ("CTYPE3", "LINEAR"), ("CRVAL1", 9.0),
    ("CROTA2", 12.0), ("LTV1", 1.0), ("LTM1_2", 0.25), ("WAT0_001", "system=physical"), ("WAT1_001", "wtype=linear"),
    ("WAT1_002", "junk"), ("WAT3_001", "wtype=linear"), ("WAXMAP01", "1 0 2 0"), ("HISTORY", "last card")])
