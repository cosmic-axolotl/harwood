import os, sys, glob, shutil
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
only = sys.argv[1:]
for tag, case in CASES.items():
    if only and tag not in only:
        continue
    ins, refs, regions, kw = case[:4]
    seed = case[4] if len(case) > 4 else None
    kw = dict(kw)
    db = f"iraf/{tag}.db"
    if os.path.exists(db): os.remove(db)
    if seed:
        shutil.copy(f"iraf/{seed}.db", db)
    if kw.get("output") == "OUT":
        kw["output"] = ",".join(f"iraf/{tag}_{i}.fits" for i in range(len(ins)))
    for f in glob.glob(f"iraf/{tag}_*.fits"):
        os.remove(f)
    iraf.linmatch.unlearn()
    def nm(r):
        return r if (not r or r.endswith(".txt")) else r + ".fits"
    try:
        iraf.linmatch(",".join(i + ".fits" for i in ins), ",".join(nm(r) for r in refs),
                      regions, db, Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err", **kw)
    except Exception as e:
        open(f"iraf/{tag}.exc", "w").write(
            str(e).strip().splitlines()[-1].replace("\x07", "") + "\n")
