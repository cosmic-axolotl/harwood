import os, sys
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.imcoords(_doprint=0)
os.makedirs("iraf", exist_ok=True)
only = sys.argv[1:]
for tag, (ins, kw) in CASES.items():
    if only and tag not in only:
        continue
    kw = dict(kw)
    out = kw.pop("output", None)
    outs = ([out] if out else [f"iraf/{tag}.out"] if len(ins) == 1
            else [f"iraf/{tag}_{i}.out" for i in range(len(ins))])
    kw.setdefault("lngwidth", 1.0)
    kw.setdefault("latwidth", 1.0)
    for f in outs + [f"iraf/{tag}.txt", f"iraf/{tag}.err", f"iraf/{tag}.exc"]:
        if os.path.exists(f):
            os.remove(f)
    try:
        iraf.ccget(",".join(ins), ",".join(outs), Stdout=f"iraf/{tag}.txt",
                   Stderr=f"iraf/{tag}.err", **kw)
    except Exception as e:
        open(f"iraf/{tag}.exc", "w").write(str(e).strip().splitlines()[-1] + "\n")
