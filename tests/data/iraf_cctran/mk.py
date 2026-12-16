"""cctran's test data: the solutions ccmap wrote in IRAF (tests/data/
iraf_ccmap/iraf/*.db) gathered in one database under their case names, and
coordinate files in pixels and on the sky."""

from pathlib import Path

import numpy as np

SRC = Path(__file__).parent.parent / "iraf_ccmap" / "iraf"
TAGS = ["tan", "tnx", "tnx_cheb", "tnx_leg", "tnx_half3", "deg", "rad", "gal", "b1950",
        "sin", "arc", "car", "lin", "projfile", "shift", "xyscale", "rotate", "rot_gen",
        "user_xy", "phys_px"]
out = []
for tag in TAGS:
    lines = (SRC / f"{tag}.db").read_text().splitlines(keepends=True)
    for line in lines:
        if line.startswith("begin\t"):
            line = f"begin\t{tag}\n"
        out.append(line)
Path("sol.db").write_text("".join(out))

rng = np.random.default_rng(11)
x = rng.uniform(-10, 510, 25)
y = rng.uniform(-10, 410, 25)
with open("xy.txt", "w") as f:
    f.write("# x y name\n\n")
    for i, (a, b) in enumerate(zip(x, y)):
        f.write(f"{a:.3f}\t{b:.3f}  s{i}\n" if i % 4 else f"  {a:.2f} {b:.2f}\n")
    f.write("12.5\n")
    f.write("abc 14.0 s99\n")
    f.write("13.0 xyz s98\n")
# sky positions about the field (hours, degrees)
ra = 150.1234 + rng.uniform(-0.04, 0.04, 25)
dec = 2.3456 + rng.uniform(-0.03, 0.03, 25)
with open("radec.txt", "w") as f:
    f.write("# ra dec\n")
    for a, b in zip(ra / 15, dec):
        f.write(f"{a:.7f} {b:.6f} extra\n")
with open("radec_deg.txt", "w") as f:
    for a, b in zip(ra, dec):
        f.write(f"{a:.6f} {b:.6f}\n")
with open("radec_rad.txt", "w") as f:
    for a, b in zip(np.radians(ra), np.radians(dec)):
        f.write(f"{a:.9f} {b:.9f}\n")
with open("cols.txt", "w") as f:
    for i, (a, b) in enumerate(zip(x, y)):
        f.write(f"s{i} 1.0 {a:.3f} {b:.3f}\n")
