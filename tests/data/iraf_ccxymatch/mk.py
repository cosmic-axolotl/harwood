"""ccxymatch's test data: a catalogue of ra / dec about 10:00:30 +2:20 and
the pixel list of the same field (0.5"/px, rotated 3 degrees, centred on
256, 200), with noise, stars missing from each list and some only in one."""

import numpy as np

rng = np.random.default_rng(31)
ra0, dec0 = 150.125, 2.3333
n = 45
xi = rng.uniform(-120, 120, n)          # arcsec
eta = rng.uniform(-100, 100, n)
dec = dec0 + eta / 3600.0
ra = ra0 + xi / 3600.0 / np.cos(np.radians(dec0))
t = np.radians(3.0)
scale = 0.5
x = 256.0 + (np.cos(t) * xi + np.sin(t) * eta) / scale + rng.normal(0, 0.05, n)
y = 200.0 + (-np.sin(t) * xi + np.cos(t) * eta) / scale + rng.normal(0, 0.05, n)
with open("cat.txt", "w") as f:
    f.write("# ra dec mag\n")
    for i in range(n):
        if i % 11 == 3:
            continue
        f.write(f"{ra[i] / 15:.8f} {dec[i]:.7f} {15 + i * 0.05:.2f}\n")
with open("cat_deg.txt", "w") as f:
    for i in range(n):
        f.write(f"{ra[i]:.7f} {dec[i]:.7f}\n")
with open("cat_small.txt", "w") as f:
    for i in range(12):
        f.write(f"{ra[i] / 15:.8f} {dec[i]:.7f}\n")
with open("xy.txt", "w") as f:
    f.write("# x y\n")
    for i in range(n):
        if i % 13 == 5:
            continue
        f.write(f"{x[i]:.3f} {y[i]:.3f} s{i}\n")
    for _ in range(4):
        f.write(f"{rng.uniform(0, 512):.3f} {rng.uniform(0, 400):.3f} extra\n")
with open("xy_small.txt", "w") as f:
    for i in range(12):
        f.write(f"{x[i]:.3f} {y[i]:.3f}\n")
with open("xy_two.txt", "w") as f:
    for i in range(2):
        f.write(f"{x[i]:.3f} {y[i]:.3f}\n")
with open("cols.txt", "w") as f:
    for i in range(n):
        f.write(f"s{i} 9.9 {x[i]:.3f} {y[i]:.3f}\n")
with open("empty.txt", "w") as f:
    f.write("# nothing\n")
with open("ties", "w") as f:
    f.write(f"{ra[0] / 15:.8f} {dec[0]:.7f} {ra[1] / 15:.8f} {dec[1]:.7f} "
            f"{ra[2] / 15:.8f} {dec[2]:.7f}\n")
    f.write(f"{x[0]:.3f} {y[0]:.3f} {x[1]:.3f} {y[1]:.3f} {x[2]:.3f} {y[2]:.3f}\n")
with open("ties2", "w") as f:
    f.write(f"{ra[0] / 15:.8f} {dec[0]:.7f} {ra[1] / 15:.8f} {dec[1]:.7f}\n")
    f.write(f"{x[0]:.3f} {y[0]:.3f} {x[1]:.3f} {y[1]:.3f}\n")
