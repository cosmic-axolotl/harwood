import os, sys, shutil, glob
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
only = sys.argv[1:]
for tag, (ins, refs, regions, kw, seed) in CASES.items():
    if only and tag not in only:
        continue
    db = f"iraf/{tag}.db"
    if os.path.exists(db): os.remove(db)
    if seed:
        shutil.copy(f"iraf/{seed}.db", db)
    kw = dict(kw)
    if kw.get("output") == "OUT":
        outs = [f"iraf/{tag}_{i}.fits" for i in range(len(ins))]
        for o in outs:
            if os.path.exists(o): os.remove(o)
        kw["output"] = ",".join(outs)
    iraf.xregister.unlearn()
    try:
        iraf.xregister(",".join(i + ".fits" for i in ins), ",".join(r + ".fits" for r in refs),
                       regions, db, Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err", **kw)
    except Exception as e:
        open(f"iraf/{tag}.exc", "w").write(str(e).strip().splitlines()[-1] + "\n")
