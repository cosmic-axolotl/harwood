import os, sys, shutil
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.imcoords(_doprint=0)
os.makedirs("iraf", exist_ok=True)
only = sys.argv[1:]
for tag, (imgs, kw) in CASES.items():
    if only and tag not in only:
        continue
    kw = dict(kw)
    names = []
    for i, im in enumerate(imgs):
        out = f"iraf/{tag}.fits" if len(imgs) == 1 else f"iraf/{tag}_{i}.fits"
        shutil.copy(f"{im}.fits", out)
        names.append(out)
    db = kw.pop("database", "")
    sol = kw.pop("solutions", "")
    for f in (f"iraf/{tag}.out", f"iraf/{tag}.err", f"iraf/{tag}.exc"):
        if os.path.exists(f):
            os.remove(f)
    try:
        iraf.ccsetwcs(",".join(names), db, sol, Stdout=f"iraf/{tag}.out",
                      Stderr=f"iraf/{tag}.err", **kw)
    except Exception as e:
        open(f"iraf/{tag}.exc", "w").write(str(e).strip().splitlines()[-1] + "\n")
