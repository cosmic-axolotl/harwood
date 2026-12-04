import os, sys
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
for tag, (inp, db, rec, kw) in CASES.items():
    out = f"iraf/{tag}.out"
    if os.path.exists(out): os.remove(out)
    iraf.geoxytran.unlearn()
    iraf.geoxytran(inp, out, db, rec, Stderr=f"iraf/{tag}.err", **kw)
