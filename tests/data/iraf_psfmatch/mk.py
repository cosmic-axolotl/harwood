import numpy as np
from astropy.io import fits
rng = np.random.default_rng(7)
N = 128
stars = np.array([[30.2, 31.7], [92.6, 28.4], [61.3, 64.8], [28.9, 97.1], [97.4, 95.2],
                  [60.1, 22.3], [20.4, 62.0]])
flux = np.array([9000, 7000, 12000, 8000, 6500, 3000, 4000.0])
faint = rng.uniform(8, N - 8, (25, 2))
ffl = rng.uniform(200, 900, 25)
def gauss(x, y, cx, cy, sx, sy, th):
    c, s = np.cos(th), np.sin(th)
    u = (x - cx) * c + (y - cy) * s
    v = -(x - cx) * s + (y - cy) * c
    return np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2)) / (2 * np.pi * sx * sy)
def field(sx, sy, th, scale=1.0, sky=100.0, dx=0.0, dy=0.0, seed=0, plane=False):
    y, x = np.mgrid[1:N + 1, 1:N + 1].astype(float)
    img = np.full((N, N), sky)
    if plane:
        img += 0.2 * x - 0.1 * y
    for (cx, cy), f in list(zip(stars, flux)) + list(zip(faint, ffl)):
        img += scale * f * gauss(x, y, cx + dx, cy + dy, sx, sy, th)
    return img + np.random.default_rng(seed).normal(0, 1.5, img.shape)
def wr(name, data, dtype=np.float32, hdr=None):
    fits.PrimaryHDU(data.astype(dtype), fits.Header() if hdr is None else hdr).writeto(
        name, overwrite=True)
wr("ref.fits", field(1.4, 1.4, 0.0, seed=1))
wr("in1.fits", field(2.2, 2.2, 0.0, scale=1.3, sky=140.0, seed=2))
wr("in2.fits", field(2.6, 1.9, 0.5, scale=0.8, sky=80.0, dx=0.3, dy=-0.2, seed=3))
wr("ins.fits", field(2.2, 2.2, 0.0, scale=1.3, sky=140.0, seed=2) * 3, dtype=np.int16)
wr("inp.fits", field(2.2, 2.2, 0.0, scale=1.3, sky=140.0, seed=4, plane=True))
y, x = np.mgrid[1:32, 1:32].astype(float)
wr("psfr.fits", 1000 * gauss(x, y, 16, 16, 1.4, 1.4, 0))
wr("psf1.fits", 1300 * gauss(x, y, 16.2, 15.9, 2.2, 2.2, 0))
wr("psf2.fits", 800 * gauss(x, y, 16, 16, 2.6, 1.9, 0.5))
xs = np.arange(1, 301, dtype=float)
lines = [40.3, 77.1, 120.6, 160.2, 211.9, 250.5]
def spec(sig, scale, seed):
    s = np.full(300, 50.0) + 0.05 * xs
    for c in lines:
        s += scale * 2000 * np.exp(-(xs - c) ** 2 / (2 * sig ** 2)) / sig
    return s + np.random.default_rng(seed).normal(0, 1.0, 300)
wr("r1d.fits", spec(1.6, 1.0, 7))
wr("i1d.fits", spec(2.8, 1.2, 8))
open("objs.txt", "w").write("30 32\n93 28\n61 65\n29 97\n97 95\n")
open("objs2.txt", "w").write("# bright stars\n61.5 64.5\n\n120 120\n3 3\n97 95\n")
open("objs1d.txt", "w").write("77\n160\n212\n")
