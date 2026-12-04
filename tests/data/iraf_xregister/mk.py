import numpy as np
from astropy.io import fits
rng = np.random.default_rng(42)
N = 128
stars = rng.uniform(5, N - 5, (40, 2))
flux = rng.uniform(500, 5000, 40)
def field(dx, dy, plane=False, seed=0):
    y, x = np.mgrid[1:N + 1, 1:N + 1].astype(float)
    img = np.full((N, N), 100.0)
    if plane:
        img += 0.3 * x + 0.15 * y
    for (sx, sy), f in zip(stars, flux):
        img += f * np.exp(-((x - sx - dx) ** 2 + (y - sy - dy) ** 2) / (2 * 1.8 ** 2))
    r = np.random.default_rng(seed)
    return img + r.normal(0, 5, img.shape)
def wr(name, data, dtype=np.float32, hdr=None):
    h = fits.Header() if hdr is None else hdr
    fits.PrimaryHDU(data.astype(dtype), h).writeto(name, overwrite=True)
wr("ref.fits", field(0, 0, seed=1))
w = fits.Header()
w["CTYPE1"] = "RA---TAN"; w["CTYPE2"] = "DEC--TAN"; w["CRPIX1"] = 64.5; w["CRPIX2"] = 60.0
w["CRVAL1"] = 150.0; w["CRVAL2"] = 2.0; w["CD1_1"] = -1e-4; w["CD2_2"] = 1e-4
w["CD1_2"] = 0.0; w["CD2_1"] = 0.0
wr("in1.fits", field(2.3, -1.6, seed=2), hdr=w)
wr("in2.fits", field(-3.7, 4.2, seed=3))
wr("in3.fits", field(5.4, 2.6, seed=4))
wr("ins.fits", field(2.3, -1.6, seed=2), dtype=np.int16)
wr("inp.fits", field(1.4, 3.3, plane=True, seed=5))
wr("refp.fits", field(0, 0, plane=True, seed=6))
x = np.arange(1, 301, dtype=float)
lines = [40.3, 77.1, 120.6, 160.2, 211.9, 250.5]
def spec(dx, seed):
    s = np.full(300, 50.0) + 0.05 * x
    for c in lines:
        s += 400 * np.exp(-(x - c - dx) ** 2 / (2 * 2.2 ** 2))
    return s + np.random.default_rng(seed).normal(0, 2, 300)
wr("r1d.fits", spec(0, 7))
wr("i1d.fits", spec(3.4, 8))
wr("j1d.fits", spec(-2.2, 9))
open("regs.txt", "w").write("[20:60,20:60] [70:110,20:60]\n[30:100,70:110]\n")
open("regs2.txt", "w").write("[10:40,10:40]\n")
open("c1.txt", "w").write("50.0 50.0\n52.3 48.4\n")
open("c2.txt", "w").write("30 30 90 95\n32.3 28.4 92.3 93.4\n-3.7 34.2 86.3 99.2\n")
open("c3.txt", "w").write("30 30 90 95 40 100\n32.3 28.4 92.3 93.4 42.3 98.4\n")
