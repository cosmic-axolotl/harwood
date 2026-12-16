import os, sys, glob
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.imcoords(_doprint=0)
os.makedirs("iraf", exist_ok=True)
only = sys.argv[1:]
for tag, (img, kw) in CASES.items():
    if only and tag not in only:
        continue
    for f in [f"iraf/{tag}.out", f"iraf/{tag}.txt", f"iraf/{tag}.err", f"iraf/{tag}.exc"]:
        if os.path.exists(f):
            os.remove(f)
    try:
        iraf.starfind(img + ".fits", f"iraf/{tag}.out", Stdout=f"iraf/{tag}.txt",
                      Stderr=f"iraf/{tag}.err", **kw)
    except Exception as e:
        open(f"iraf/{tag}.exc", "w").write(str(e).strip().splitlines()[-1] + "\n")
# the default name: twice, so the second is .obj.2
for f in glob.glob("im.fits.obj.*"):
    os.remove(f)
iraf.starfind("im.fits", "default", hwhmpsf=1.5, threshold=60.0)
iraf.starfind("im.fits", "default", hwhmpsf=1.5, threshold=60.0)
open("iraf/defname.txt", "w").write("\n".join(sorted(glob.glob("im.fits.obj.*"))) + "\n")
for f in glob.glob("im.fits.obj.*"):
    os.remove(f)
