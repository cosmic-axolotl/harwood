import math, numpy as np
from astropy.io import fits
from harwood.core import slalib as S
d2r = math.pi / 180
def img(name, cards, shape=(50, 60)):
    h = fits.Header()
    for k, v in cards:
        h[k] = v
    data = (np.arange(shape[0] * shape[1]) % 251).astype(np.uint8).reshape(shape)
    fits.PrimaryHDU(data, h).writeto(name + ".fits", overwrite=True)
def tan(ra, dec, ct=("RA---TAN", "DEC--TAN"), rot=0.0, scale=2.8e-4, crpix=(30.5, 25.0), extra=()):
    c, s = math.cos(rot * d2r), math.sin(rot * d2r)
    return [("CTYPE1", ct[0]), ("CTYPE2", ct[1]), ("CRPIX1", crpix[0]), ("CRPIX2", crpix[1]),
            ("CRVAL1", ra), ("CRVAL2", dec), ("CD1_1", -scale * c), ("CD1_2", scale * s),
            ("CD2_1", scale * s), ("CD2_2", scale * c)] + list(extra)
ra0, de0 = 150.0, 20.0
r, d = S.fk54z(ra0 * d2r, de0 * d2r, 1950.0)[:2]
r4, d4 = r / d2r, d / d2r
l, b = [x / d2r for x in S.eqgal(ra0 * d2r, de0 * d2r)]
el, eb = [x / d2r for x in S.eqecl(ra0 * d2r, de0 * d2r, 48800.5)]
sl_, sb = [x / d2r for x in S.galsup(l * d2r, b * d2r)]
img("rfk5", tan(ra0, de0, extra=[("EQUINOX", 2000.0), ("RADECSYS", "FK5")]))
img("ifk4", tan(r4 + 0.002, d4 - 0.001, rot=7.0, extra=[("EQUINOX", 1950.0)]))
img("ifk4r", tan(r4, d4, rot=-3.0, extra=[("EQUINOX", 1950.0), ("RADECSYS", "FK4"),
                                          ("DATE-OBS", "1987-06-15T03:20:00")]))
img("ifk4noe", tan(r4, d4, extra=[("EQUINOX", 1950.0), ("RADECSYS", "FK4-NO-E")]))
img("iicrs", tan(ra0 + 0.001, de0, rot=2.0, extra=[("EQUINOX", 2000.0), ("RADECSYS", "ICRS")]))
img("igal", tan(l, b, ct=("GLON-TAN", "GLAT-TAN"), rot=30.0))
img("iecl", tan(el, eb, ct=("ELON-TAN", "ELAT-TAN"), rot=-10.0, extra=[("MJD-OBS", 48800.5)]))
img("ieclx", tan(el, eb, ct=("ELON-TAN", "ELAT-TAN")))
img("iappt", tan(ra0 - 0.1, de0 - 0.03, extra=[("RADECSYS", "GAPPT"), ("DATE-OBS", "1992-03-14")]))
img("iapptx", tan(ra0, de0, extra=[("RADECSYS", "GAPPT")]))
img("isup", tan(sl_, sb, ct=("SLON-TAN", "SLAT-TAN"), rot=12.0))
img("iswap", [("CTYPE1", "DEC--TAN"), ("CTYPE2", "RA---TAN"), ("CRPIX1", 25.0), ("CRPIX2", 30.0),
              ("CRVAL1", de0), ("CRVAL2", ra0), ("CD1_1", 0.0), ("CD1_2", 2.8e-4),
              ("CD2_1", -2.8e-4), ("CD2_2", 0.0), ("EQUINOX", 2000.0)])
img("isin", tan(ra0, de0, ct=("RA---SIN", "DEC--SIN"), rot=5.0, extra=[("EQUINOX", 2000.0)]))
img("iarc", tan(ra0, de0, ct=("RA---ARC", "DEC--ARC"), scale=3.1e-4, extra=[("EQUINOX", 2000.0)]))
img("ieq1990", tan(ra0, de0, extra=[("EQUINOX", 1990.0), ("MJD-WCS", 48000.25)]))
img("iepoch", tan(r4, d4, extra=[("EPOCH", 1950.0), ("MJD-OBS", 47000.0)]))
img("inone", [])
img("rgal", tan(l, b, ct=("GLON-TAN", "GLAT-TAN")))
img("recl", tan(el, eb, ct=("ELON-TAN", "ELAT-TAN"), extra=[("MJD-OBS", 49100.0)]))
img("rswap", [("CTYPE1", "DEC--TAN"), ("CTYPE2", "RA---TAN"), ("CRPIX1", 25.0), ("CRPIX2", 30.0),
              ("CRVAL1", de0), ("CRVAL2", ra0), ("CD1_1", 0.0), ("CD1_2", 2.8e-4),
              ("CD2_1", -2.8e-4), ("CD2_2", 0.0), ("EQUINOX", 2000.0)])
img("rfmt", tan(ra0, de0, extra=[("EQUINOX", 2000.0), ("WAT1_001", "wtype=tan axtype=ra format=%14.4H"),
                                 ("WAT2_001", "wtype=tan axtype=dec format=%13.3h")]))
with open("radec.txt", "w") as f:
    f.write("# ra dec\n10:00:00.5 20:00:10\n9:59:58 19:59:40\n 10:00:01.2  20:00:00.0 extra\nbad line\n")
