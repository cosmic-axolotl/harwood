"""outputs.json: a digest of each image IRAF wrote (pixels as >f8, type)."""
import glob, hashlib, json, os
import numpy as np
from astropy.io import fits
out = {}
for f in sorted(glob.glob("iraf/*.fits")):
    d = fits.open(f)[0].data
    if d is None:
        out[os.path.basename(f)] = None
        continue
    out[os.path.basename(f)] = dict(
        kind=d.dtype.kind, itemsize=d.dtype.itemsize, shape=list(d.shape),
        sha256=hashlib.sha256(np.asarray(d, dtype=">f8").tobytes()).hexdigest())
json.dump(out, open("iraf/outputs.json", "w"), indent=1, sort_keys=True)
