import numpy as np
from astropy.io import fits
rng = np.random.default_rng(11)
N = 120
y, x = np.mgrid[1:N + 1, 1:N + 1].astype(float)
base = 200 + 0.4 * x + 0.2 * y
for cx, cy, f in zip(rng.uniform(5, N - 5, 60), rng.uniform(5, N - 5, 60),
                     rng.uniform(500, 20000, 60)):
    base += f * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 2.0 ** 2)) / (2 * np.pi * 4)
def wr(name, data, dtype=np.float32, **cards):
    h = fits.Header()
    for k, v in cards.items():
        h[k] = v
    fits.PrimaryHDU(np.asarray(data).astype(dtype), h).writeto(name, overwrite=True)
def noisy(d, seed, s=3.0):
    return d + np.random.default_rng(seed).normal(0, s, d.shape)
wr("ref.fits", noisy(base, 1), GAIN=2.5, RDNOISE=6.0)
wr("in1.fits", noisy(base * 0.8 + 35, 2), GAIN=2.0, RDNOISE=5.0)
wr("in2.fits", noisy(base * 1.3 - 20, 3), GAIN=3.0)
wr("ins.fits", noisy(base * 0.8 + 35, 2), dtype=np.int16)
sh = np.roll(np.roll(base, 4, axis=1), -3, axis=0)
wr("insh.fits", noisy(sh * 1.1 + 12, 4))
sat = noisy(base * 0.9 + 5, 5)
sat[sat > 900] = 900
wr("insat.fits", sat)
xs = np.arange(1, 401, dtype=float)
sp = 100 + 0.1 * xs
for c in (50, 120, 200, 260, 330):
    sp += 800 * np.exp(-(xs - c) ** 2 / 18)
wr("r1d.fits", noisy(sp, 6, 1.0))
wr("i1d.fits", noisy(sp * 0.7 + 15, 7, 1.0))
open("secs.txt", "w").write("[10:40,10:40] [50:80,10:40]\n[90:115,10:40]\n[10:40,60:100] [60:110,60:110]\n")
open("cen.txt", "w").write("# centres\n30 30\n90 30\n60 60\n30 90\n90 90\n5 5\n")
open("shifts.txt", "w").write("# shifts\n4.6 -3.2\n")
open("sec1d.txt", "w").write("[20:80] [100:150] [180:240] [300:380]\n")
r = np.random.default_rng(8)
mags = r.uniform(14, 18, 12)
with open("rphot.txt", "w") as f:
    for m in mags:
        f.write(f"{200 + r.normal(0, 2):.3f} {r.uniform(0.5, 2):.3f} {m:.3f} {r.uniform(0.005, 0.05):.4f}\n")
with open("iphot.txt", "w") as f:
    f.write("# sky skyerr mag magerr\n")
    for m in mags:
        f.write(f"{150 + r.normal(0, 2):.3f} {r.uniform(0.5, 2):.3f} {m + 0.32 + r.normal(0, 0.02):.3f} {r.uniform(0.005, 0.05):.4f}\n")
with open("iphot2.txt", "w") as f:
    for m in mags[:5]:
        f.write(f"150 1 {m + 0.3:.3f} 0.01\n")
