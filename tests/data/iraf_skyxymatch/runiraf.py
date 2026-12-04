import os, sys
sys.path.insert(0, ".")
from cases import CASES, ONEOUT
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
def run(tag, ins, refs, kw, outs):
    for o in outs:
        if os.path.exists(o): os.remove(o)
    iraf.skyxymatch.unlearn()
    iraf.skyxymatch(",".join(i + ".fits" for i in ins), ",".join(r + ".fits" for r in refs),
                    ",".join(outs), Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err", **kw)
for tag, (ins, refs, kw) in CASES.items():
    outs = [f"iraf/{tag}.txt"] if len(ins) == 1 else [f"iraf/{tag}_{i}.txt" for i in range(len(ins))]
    run(tag, ins, refs, kw, outs)
for tag, (ins, refs, kw) in ONEOUT.items():
    run(tag, ins, refs, kw, [f"iraf/{tag}.txt"])
iraf.skyxymatch.unlearn()
iraf.skyxymatch("ifk4.fits", "rfk5.fits", "", nx=2, ny=2, Stdout="iraf/s_stdout.out")
