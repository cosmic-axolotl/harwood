import os, sys
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.imcoords(_doprint=0)
os.makedirs("iraf", exist_ok=True)
only = sys.argv[1:]
for tag, (inp, insys, outsys, kw) in CASES.items():
    if only and tag not in only:
        continue
    kw = dict(kw)
    out = kw.pop("output", f"iraf/{tag}.out")
    for f in (f"iraf/{tag}.out", f"iraf/{tag}.err", f"iraf/{tag}.exc", f"iraf/{tag}.stdout"):
        if os.path.exists(f):
            os.remove(f)
    try:
        iraf.skyctran(inp, out, insys, outsys, Stdout=f"iraf/{tag}.stdout",
                      Stderr=f"iraf/{tag}.err", **kw)
    except Exception as e:
        open(f"iraf/{tag}.exc", "w").write(str(e).strip().splitlines()[-1] + "\n")
