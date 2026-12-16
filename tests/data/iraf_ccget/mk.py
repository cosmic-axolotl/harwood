"""ccget's test data: text catalogues (id, ra in hours, dec, mag, b-v, name)
about 10h +2, across 0h, and near the pole, and one in degrees."""

import numpy as np

rng = np.random.default_rng(53)


def cat(name, ra0, dec0, n, spread_ra, spread_dec, hours=True):
    ra = (ra0 + rng.uniform(-spread_ra, spread_ra, n)) % 360.0
    dec = np.clip(dec0 + rng.uniform(-spread_dec, spread_dec, n), -89.99, 89.99)
    with open(name, "w") as f:
        f.write("# id ra dec mag bv name\n\n")
        for i in range(n):
            a = ra[i] / 15 if hours else ra[i]
            sep = "\t" if i % 7 == 3 else " "
            f.write(f"{1000 + i}{sep}{a:.7f} {dec[i]:+.6f}  {12 + 6 * rng.random():.2f} "
                    f"{rng.uniform(-0.2, 1.6):.3f} star{i}\n")
        f.write("bad 10.0\n")
        f.write("1999 xyz 2.0 14.0 0.5 badra\n")


cat("cat.txt", 150.125, 2.3333, 60, 1.2, 1.0)
cat("cat_zero.txt", 0.5, -10.0, 40, 1.5, 1.0)
cat("cat_pole.txt", 60.0, 89.4, 40, 180.0, 0.6)
cat("cat_deg.txt", 150.125, 2.3333, 40, 1.2, 1.0, hours=False)
