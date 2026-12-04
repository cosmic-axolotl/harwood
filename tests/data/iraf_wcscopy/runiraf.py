import os, sys, shutil
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.immatch(_doprint=0)
os.makedirs("iraf", exist_ok=True)
for tag, (t, r) in CASES.items():
    out = f"iraf/{tag}.fits"
    shutil.copy(f"{t}.fits", out)
    iraf.wcscopy(out, f"{r}.fits", verbose=True, Stdout=f"iraf/{tag}.out")
# a new image (does not exist)
iraf.wcscopy("iraf/c_new.fits", "rtan.fits", verbose=True, Stdout="iraf/c_new.out")
