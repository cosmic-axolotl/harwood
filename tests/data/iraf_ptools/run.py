"""IRAF 2.18's side of cases.py, through PyRAF: python3 run.py folder part parts, then
python run.py --collect folder, which writes ptools.json: what each session printed, and the
files it left (a table, as tdump prints it)."""

import contextlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def main(folder, part, parts):
    import cases
    import inputs
    from pyraf import iraf

    for package in ("nttools", "noao", "digiphot", "ptools"):
        getattr(iraf, package)(_doprint=0)
    iraf.set(clobber="yes")
    folder = Path(folder)
    for k, (tag, (task, args, kw, keep)) in enumerate(cases.CASES.items()):
        if k % parts != part:
            continue
        here = folder / "results" / tag
        shutil.rmtree(here, ignore_errors=True)
        here.mkdir(parents=True)
        os.chdir(here)
        iraf.chdir(str(here))
        inputs.write(here)
        for name in ("t1", "t2", "als", "arr", "mag"):
            for table in (f"{name}.tab", f"{name}.fits"):
                if any(table in str(a) for a in args):
                    iraf.pconvert(name, table, "*", expr="yes", append="no", mode="h")
        for name in (task, "tdump", "tcalc", "tselect", "tsort", "tmerge", "tbdump"):
            getattr(iraf, name).unlearn()
        error = ""
        try:
            getattr(iraf, task)(*args, **kw, mode="h", Stdout="stdout_", Stderr="stderr_")
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        got = {"error": error[:500], "files": {}}
        for name in ("stdout_", "stderr_"):
            path = Path(name)
            got[name[:-1]] = path.read_text(errors="replace") if path.exists() else ""
        for name in keep:
            if not Path(name).exists():
                got["files"][name] = None
            elif name.endswith((".tab", ".fits")):
                iraf.tdump.unlearn()
                with contextlib.suppress(Exception):           # no table in the file
                    iraf.tdump(name, cdfile="cd_", pfile="pp_", datafile="dd_", pwidth=-1,
                               mode="h", Stderr="/dev/null")
                got["files"][name] = [Path(f).read_text() if Path(f).exists() else ""
                                      for f in ("cd_", "pp_", "dd_")]
                for f in ("cd_", "pp_", "dd_"):
                    Path(f).unlink(missing_ok=True)
            else:
                got["files"][name] = Path(name).read_text(errors="replace")
        (folder / "results" / f"{tag}.json").write_text(json.dumps(got))


def collect(folder):
    import cases

    out = {t: json.loads((Path(folder) / "results" / f"{t}.json").read_text())
           for t in cases.CASES}
    (HERE / "ptools.json").write_text(json.dumps(out, indent=0) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(sys.argv[2])
    else:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
