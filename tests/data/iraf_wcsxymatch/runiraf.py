import os, sys
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
for tag, (ins, refs, kw) in CASES.items():
    outs = [f"iraf/{tag}.txt"] if len(ins) == 1 else [f"iraf/{tag}_{i}.txt" for i in range(len(ins))]
    for o in outs:
        if os.path.exists(o): os.remove(o)
    out = ",".join(outs)
    iraf.wcsxymatch.unlearn()
    iraf.wcsxymatch(",".join(i + ".fits" for i in ins), ",".join(r + ".fits" for r in refs), out,
                    Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err", **kw)
iraf.wcsxymatch.unlearn()
iraf.wcsxymatch("rrot.fits", "rtan.fits", "", nx=2, ny=2, Stdout="iraf/x_stdout.out")
