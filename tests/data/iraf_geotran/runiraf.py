import os, sys
sys.path.insert(0, ".")
from cases import MAPS, CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
for tag, (inp, kw) in MAPS.items():
    db = f"iraf/{tag}.db"
    if os.path.exists(db): os.remove(db)
    iraf.geomap.unlearn()
    kw = dict(dict(xmin="INDEF", xmax="INDEF", ymin="INDEF", ymax="INDEF"), **kw)
    iraf.geomap(inp, db, results="", interactive="no", verbose="no", **kw)
only = sys.argv[1:]
for tag, (img, db, kw) in CASES.items():
    if only and tag not in only: continue
    out = f"iraf/{tag}.fits"
    if os.path.exists(out): os.remove(out)
    iraf.geotran.unlearn()
    rec = MAPS[db][0] if db else ""
    iraf.geotran(img + ".fits", out, f"iraf/{db}.db" if db else "", rec,
                 Stdout=f"iraf/{tag}.out", **kw)
