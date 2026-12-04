import os, sys, glob
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
only = sys.argv[1:]
for tag, (ins, refs, psfdata, kw) in CASES.items():
    if only and tag not in only:
        continue
    kw = dict(kw)
    kernel = kw.pop("kernel", "")
    if kernel == "KER":
        kernel = ",".join(f"iraf/{tag}_k{i}.fits" for i in range(len(ins)))
    if kw.get("output") == "OUT":
        kw["output"] = ",".join(f"iraf/{tag}_{i}.fits" for i in range(len(ins)))
    for f in glob.glob(f"iraf/{tag}_*.fits") + glob.glob("ker*.fits"):
        os.remove(f)
    iraf.psfmatch.unlearn()
    try:
        iraf.psfmatch(",".join(i + ".fits" for i in ins),
                      ",".join(r + ".fits" if r else "" for r in refs), psfdata, kernel,
                      Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err", **kw)
    except Exception as e:
        open(f"iraf/{tag}.exc", "w").write(str(e).strip().splitlines()[-1].replace("\x07", "") + "\n")
    for f in glob.glob("ker*.fits"):
        os.rename(f, f"iraf/{tag}_{f}")
