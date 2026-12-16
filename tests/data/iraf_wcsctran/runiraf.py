import os, sys
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.imcoords(_doprint=0)
os.makedirs("iraf", exist_ok=True)
only = sys.argv[1:]
for tag, (image, inp, kw) in CASES.items():
    if only and tag not in only:
        continue
    out = f"iraf/{tag}.out"
    for f in (out, f"iraf/{tag}.err", f"iraf/{tag}.exc"):
        if os.path.exists(f):
            os.remove(f)
    parts = image.split(",") if "[" not in image else [image]
    imgs = ",".join(i + ".fits" if "[" not in i else i.replace("[", ".fits[", 1)
                    for i in parts)
    kw = dict(dict(inwcs="logical", outwcs="world"), **kw)
    try:
        iraf.wcsctran(inp, out, imgs, Stderr=f"iraf/{tag}.err", **kw)
    except Exception as e:
        open(f"iraf/{tag}.exc", "w").write(str(e).strip().splitlines()[-1] + "\n")
