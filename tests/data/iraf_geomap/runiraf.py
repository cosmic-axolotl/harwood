import os, sys
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
for tag, (inp, kw) in CASES.items():
    for f in (f"iraf/{tag}.db", f"iraf/{tag}.res", f"iraf/{tag}.out"):
        if os.path.exists(f): os.remove(f)
    iraf.geomap.unlearn()
    kw = dict(dict(xmin="INDEF", xmax="INDEF", ymin="INDEF", ymax="INDEF"), **kw)
    iraf.geomap(inp, f"iraf/{tag}.db", results=f"iraf/{tag}.res", interactive="no", Stdout=f"iraf/{tag}.out", **kw)
