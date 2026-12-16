"""ccstd's test data: the solutions IRAF's ccmap wrote (sol.db, gathered by
tests/data/iraf_cctran/mk.py), lines of x y ra dec to take to standard
coordinates, and standard coordinates to take back."""

import shutil
from pathlib import Path

import numpy as np

here = Path(__file__).parent
shutil.copy(here.parent / "iraf_cctran" / "sol.db", "sol.db")
rng = np.random.default_rng(23)
x = rng.uniform(-10, 510, 20)
y = rng.uniform(-10, 410, 20)
ra = 150.1234 + rng.uniform(-0.04, 0.04, 20)
dec = 2.3456 + rng.uniform(-0.03, 0.03, 20)
with open("xyrd.txt", "w") as f:
    f.write("# x y ra dec\n\n")
    for i in range(20):
        f.write(f"{x[i]:.3f}\t{y[i]:.3f} {ra[i] / 15:.7f} {dec[i]:.6f}  s{i}\n"
                if i % 5 else f"  {x[i]:.2f} {y[i]:.2f}  {ra[i] / 15:.6f}  {dec[i]:.5f}\n")
    f.write("12.5 13.0 10.0\n")
    f.write("12.5 13.0 abc 2.3\n")
    f.write("12.5 13.0 10.0 abc\n")
    f.write("xyz 13.0 10.0 2.3\n")
    f.write("12.5 xyz 10.0 2.3\n")
with open("xyrd_deg.txt", "w") as f:
    for i in range(20):
        f.write(f"{x[i]:.3f} {y[i]:.3f} {ra[i]:.6f} {dec[i]:.6f}\n")
with open("xyrd_rad.txt", "w") as f:
    for i in range(20):
        f.write(f"{x[i]:.3f} {y[i]:.3f} {np.radians(ra[i]):.9f} {np.radians(dec[i]):.9f}\n")
# standard coordinates, arcsec: x, y from the plate, xi, eta on the sky
sx = rng.uniform(-130, 130, 20)
sy = rng.uniform(-110, 110, 20)
xi = rng.uniform(-140, 140, 20)
eta = rng.uniform(-100, 100, 20)
with open("std.txt", "w") as f:
    f.write("# x y xi eta\n")
    for i in range(20):
        f.write(f"{sx[i]:.3f} {sy[i]:.3f} {xi[i]:.3f} {eta[i]:.3f} n{i}\n")
with open("stdpol.txt", "w") as f:
    for i in range(20):
        r, t = np.hypot(sx[i], sy[i]), np.degrees(np.arctan2(sy[i], sx[i])) % 360
        rs, ts = np.hypot(xi[i], eta[i]), np.degrees(np.arctan2(eta[i], xi[i])) % 360
        f.write(f"{r:.3f} {t:.3f} {rs:.3f} {ts:.3f}\n")
with open("cols.txt", "w") as f:
    for i in range(20):
        f.write(f"s{i} {ra[i] / 15:.7f} {dec[i]:.6f} 1.0 {x[i]:.3f} {y[i]:.3f}\n")
