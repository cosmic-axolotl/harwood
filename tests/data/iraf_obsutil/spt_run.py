"""IRAF 2.18's sptime and cgiparse, for tests/test_sptime_iraf.py:

    python spt_inputs.py <folder>/spt
    HOME=<scratch with .iraf/uparm> python3 spt_run.py <folder>   (PyRAF)

It writes spt.json.gz: what each case printed, its list, and of each graph the texts and the
lines, each with its type and points, as ../iraf_photcal/decode_gki.py reads them; and what
cgiparse left the parameters with."""

import gzip
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "iraf_photcal"))
from spt_cases import CASES, CGI, WRONG  # noqa: E402


def run(folder: Path) -> None:
    from decode_gki import everything  # noqa: I001
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.obsutil(_doprint=0)
    work = folder / "spt"
    iraf.chdir(str(work))
    # Debian's IRAF comes without the task's own tables, and it stops for lack of them.
    library = HERE.parents[2] / "src" / "harwood" / "data" / "iraf" / "sptime"
    iraf.set(sptimelib=f"{library}/")
    (work / "irregular.dat").write_text("3000 0 1\n3000 1 1\n4000 0 1\n")
    # All of them in every run: PyRAF keeps those of the pset from one to the next.
    every = {}
    for param in iraf.specpars.getParList():
        if param.name not in ("mode", "$nargs", "xbin", "ybin"):
            every[param.name] = "" if param.type.startswith("s") else "INDEF"
    out = {}
    for name, given in {**CASES, **WRONG}.items():
        iraf.unlearn("sptime")
        iraf.unlearn("specpars")
        given = {**every, **given}
        for file in ("list.txt", "out.txt", "err.txt", "g.mc"):
            (work / file).unlink(missing_ok=True)
        entry = {}
        given.setdefault("search", "")
        try:
            iraf.sptime(list="list.txt", interactive="no", mode="h", Stdout="out.txt",
                        Stderr="err.txt", StdoutG="g.mc", **given)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            entry["error"] = str(error).splitlines()
        for key, file in (("said", "out.txt"), ("list", "list.txt"), ("err", "err.txt")):
            if (work / file).exists():
                entry[key] = (work / file).read_text().splitlines()
        if (work / "g.mc").exists():
            entry["graphs"] = [
                {"text": f["text"], "lines": [line for line in f["lines"]
                                              if len(line[1]) > 2]}
                for f in everything(work / "g.mc")]
        out[name] = entry
    for name, query in CGI.items():
        for task in ("imheader", "sptime"):
            iraf.unlearn(task)
        os.environ["QUERY_STRING"] = query
        iraf.set(QUERY_STRING=query)
        iraf.cgiparse()
        out[f"cgi-{name}"] = {
            k: str(iraf.getTask(k.split(".")[0]).getParam(k.split(".")[1]))
            for k in ("imheader.longheader", "imheader.userfields", "sptime.spectitle",
                      "sptime.nw", "sptime.airmass")}
    with gzip.GzipFile(HERE / "spt.json.gz", "wb", mtime=0) as handle:
        handle.write(json.dumps(out).encode())


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
