import os, sys, shutil, glob
sys.path.insert(0, ".")
from cases import MAP, REG
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
for tag, (ins, refs, db, kw) in MAP.items():
    for f in glob.glob(f"{tag}.*"): os.remove(f)
    iraf.wcsmap.unlearn()
    iraf.wcsmap(",".join(i + ".fits" for i in ins), ",".join(r + ".fits" for r in refs), db,
                Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err", **kw)
    for f in glob.glob(f"{tag}.*"): shutil.move(f, "iraf/" + f)
for tag, (ins, refs, kw) in REG.items():
    outs = [f"iraf/{tag}_{i}.fits" for i in range(len(ins))]
    for o in outs:
        if os.path.exists(o): os.remove(o)
    iraf.wregister.unlearn()
    iraf.wregister(",".join(i + ".fits" for i in ins), ",".join(r + ".fits" for r in refs), ",".join(outs),
                   Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err", **kw)
