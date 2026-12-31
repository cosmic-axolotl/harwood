"""IRAF 2.18's specfocus, for tests/test_specfocus_iraf.py:

    python foc_inputs.py <folder>/focus                           (harwood's)
    HOME=<scratch with .iraf/uparm> python3 foc_run.py <folder>   (PyRAF)

It writes foc.json: what each case logged, but for the first line (the user, the machine and
the date), and for each session what it said and the graphs it drew, as
../iraf_photcal/decode_gki.py reads them: the texts, and in foc.npz the points of the lines
and the marks: plus, cross..., where and how big (size and marks say how many each graph
has)."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "iraf_photcal"))
from foc_cases import CASES, SESSIONS  # noqa: E402


def run(folder: Path) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.obsutil(_doprint=0)
    work = folder / "focus"
    iraf.chdir(str(work))
    index, points, marks = {}, [], []
    todo = [(name, (*case, "0.5 0.5 0 q\n")) for name, case in CASES.items()]
    todo += [(f"keys-{name}", case) for name, case in SESSIONS.items()]
    for name, (images, params, keys) in todo:
        iraf.unlearn("specfocus")
        (work / f"{name}.cur").write_text(keys)
        iraf.cl.gcur = f"{name}.cur"
        log, graph, out = (work / n for n in ("log.txt", "g.mc", "out.txt"))
        for file in (log, graph, out):
            file.unlink(missing_ok=True)
        entry = {}
        try:
            iraf.specfocus(images, logfile="log.txt", StdoutG="g.mc", Stdout="out.txt",
                           Stderr="err.txt", mode="h", **params)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            entry["error"] = str(error).splitlines()
        if log.exists():
            entry["log"] = log.read_text().splitlines()[1:]
        if name.startswith("keys-"):
            said = out.read_text().split("SPECFOCUS:")[0] if out.exists() else ""
            entry["said"] = said
            entry["frames"] = []
            for text, lines, drawn in frames(graph):
                entry["frames"].append({"text": text, "size": len(lines),
                                        "marks": [m[0] for m in drawn]})
                points += lines
                marks += [m[1:] for m in drawn]
        index[name] = entry
    (HERE / "foc.json").write_text(json.dumps(index, indent=0) + "\n")
    import numpy as np

    np.savez_compressed(HERE / "foc.npz", points=np.array(points, np.int16),
                        marks=np.array(marks, np.int16))


def frames(path):
    from decode_gki import everything

    for frame in everything(path):
        # decode_gki leaves sysid's out: the user, the machine and the date.
        yield (frame["text"],
               [p for _, line in frame["lines"] for p in line], frame["marks"])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
