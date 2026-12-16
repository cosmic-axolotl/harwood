"""hpctran's cases: (direction, nside, maptype, cunits, value(s)) -- random
positions, the poles, the seams at 0 / 360 and at the polar caps' edge
(|z| = 2/3), and rows from first to last."""

import math
import random

rnd = random.Random(61)
CASES = []
edge = math.degrees(math.asin(2.0 / 3.0))
special = [(0.0, 90.0), (0.0, -90.0), (0.0, 0.0), (359.9999, 0.0), (360.0, 10.0),
           (45.0, edge), (45.0, -edge), (100.0, edge + 1e-7), (100.0, edge - 1e-7),
           (270.0, 89.99), (12.3, -89.999)]
for nside in (1, 2, 16, 512, 8192):
    for mtype in ("nest", "ring"):
        pts = special + [(rnd.uniform(0, 360), math.degrees(math.asin(rnd.uniform(-1, 1))))
                         for _ in range(12)]
        for lng, lat in pts:
            CASES.append(("ang2row", nside, mtype, "degrees", (lng, lat)))
        npix = 12 * nside * nside
        rows = sorted({1, 2, npix, npix - 1, max(1, npix // 2), max(1, npix // 12 + 1)}
                      | {rnd.randint(1, npix) for _ in range(12)})
        for row in rows:
            CASES.append(("row2ang", nside, mtype, "degrees", row))
for cunits in ("hourdegree", "radians"):
    for mtype in ("nest", "ring"):
        CASES.append(("ang2row", 64, mtype, cunits,
                      (10.0, 0.5) if cunits == "hourdegree" else (2.6, 0.04)))
        CASES.append(("row2ang", 64, mtype, cunits, 12345))
