import sys
sys.path.insert(0, ".")
from cases import CASES
from pyraf import iraf
iraf.images(_doprint=0); iraf.imcoords(_doprint=0)
import io
out = []
for d, nside, mt, cu, v in CASES:
    buf = io.StringIO()
    if d == "ang2row":
        iraf.hpctran(lng=v[0], lat=v[1], nside=nside, maptype=mt, cunits=cu,
                     direction=d, Stdout=buf)
    else:
        iraf.hpctran(row=v, nside=nside, maptype=mt, cunits=cu, direction=d, Stdout=buf)
    out.append(buf.getvalue().strip())
open("iraf.out", "w").write("\n".join(out) + "\n")
