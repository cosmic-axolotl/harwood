"""IRAF 2.18's slist, for tests/test_slist_iraf.py: what it prints, in sl.json
and, of the files as IRAF writes them, in files.json.

    python sl_inputs.py <folder>                                    (harwood's)
    python sl_files.py <folder>                                     (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> <here>  (with PyRAF)
"""

import io
import json
import sys
from pathlib import Path

from pyraf import iraf
from sl_cases import CASES, FILES

if __name__ == "__main__":
    iraf.noao(_doprint=0)
    iraf.onedspec(_doprint=0)
    iraf.chdir(str(Path(sys.argv[1]).resolve()))
    for cases, target in ((CASES, "sl.json"), (FILES, "files.json")):
        out = {}
        for name, params in cases.items():
            params = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                      for k, v in params.items()}
            iraf.onedspec.dispaxis = params.pop("dispaxis", 1)
            iraf.onedspec.nsum = params.pop("nsum", "1")
            text = io.StringIO()
            iraf.slist(Stdout=text, Stderr=text, **params)
            out[name] = text.getvalue().splitlines()
        (Path(sys.argv[2]) / target).write_text(json.dumps(out, indent=1), encoding="utf-8")
