import os, sys, shutil
sys.path.insert(0, ".")
from cases import RESET, EDIT, CMDS
from pyraf import iraf
iraf.images(_doprint=0); iraf.imcoords(_doprint=0)
os.makedirs("iraf", exist_ok=True)
only = sys.argv[1:]
def run(tag, image, fn):
    if only and tag not in only:
        return
    out = f"iraf/{tag}.fits"
    shutil.copy(f"{image}.fits", out)
    try:
        fn(out)
    except Exception as e:
        open(f"iraf/{tag}.exc", "w").write(str(e).strip().splitlines()[-1].replace("\x07", "") + "\n")
for tag, (image, wcs) in RESET.items():
    run(tag, image, lambda out: iraf.wcsreset(out, wcs, verbose=True,
        Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err"))
for tag, (image, par, value, a1, a2, kw) in EDIT.items():
    run(tag, image, lambda out: iraf.wcsedit(out, par, value, a1, a2,
        Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err", **kw))
for tag, (image, cmds) in CMDS.items():
    cf = f"iraf/{tag}.cmd"
    open(cf, "w").write(cmds)
    run(tag, image, lambda out: iraf.wcsedit(out, "", "", interactive=True, commands=cf,
        Stdout=f"iraf/{tag}.out", Stderr=f"iraf/{tag}.err"))
# a new image
if not only or "e_new" in only:
    for f in ("iraf/e_new.fits",):
        if os.path.exists(f): os.remove(f)
    try:
        iraf.wcsedit("iraf/e_new.fits", "crval", "10", "1", "", wcsdim=2,
                     Stdout="iraf/e_new.out", Stderr="iraf/e_new.err")
    except Exception as e:
        open("iraf/e_new.exc", "w").write(str(e).strip().splitlines()[-1] + "\n")
