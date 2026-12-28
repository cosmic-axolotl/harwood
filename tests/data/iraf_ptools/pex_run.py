"""IRAF 2.18's side of pex_cases.py, through PyRAF: python pex_run.py --make folder (with
harwood's python), python3 pex_run.py folder part parts, then python pex_run.py --collect
folder, which writes pexamine.json: what was printed, the catalogues written, and every frame
of the metacode -- its window, viewport and scales, its texts and its polylines."""

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def make(folder):
    import inputs
    import pex_inputs
    from pex_cases import CASES

    fresh = Path(folder) / "pex_fresh"
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    inputs.write(fresh)
    pex_inputs.write(fresh)
    for tag, (_, _, _, graph, image) in CASES.items():
        (fresh / f"{tag}.g").write_text("".join(f"{_full(x)}\n" for x in graph))
        (fresh / f"{tag}.i").write_text("".join(
            f"{_full(x)}\n" for x in pex_inputs.cursor(fresh, image)))


def _full(line):
    """A cursor's line with its position: IRAF's lines are 'x y wcs key'."""
    return line if line[0].isdigit() else f"0 0 1 {line}"


def main(folder, part, parts):
    from pex_cases import CASES
    from pyraf import iraf

    for package in ("nttools", "noao", "digiphot", "ptools"):
        getattr(iraf, package)(_doprint=0)
    vdm = Path(iraf.osfn("uparm$")) / "vdm"
    for k, (tag, (name, image, params, _, icursor)) in enumerate(CASES.items()):
        if k % parts != part:
            continue
        here = Path(folder) / "pex" / tag
        shutil.rmtree(here, ignore_errors=True)
        shutil.copytree(Path(folder) / "pex_fresh", here)
        os.chdir(here)
        iraf.chdir(str(here))
        vdm.unlink(missing_ok=True)
        if name.endswith(".fits"):
            iraf.pconvert(name[:-5], name, "*", expr="yes", append="no", mode="h")
        for task in ("pexamine", "xyplot", "histplot", "radplot", "surfplot", "cntrplot"):
            getattr(iraf, task).unlearn()
        own = {}
        for key, value in params.items():
            pset, dot, par = key.partition(".")
            if dot:
                setattr(getattr(iraf, pset), par, value)
            elif key not in ("output",):
                own[key] = value
        error = ""
        try:
            iraf.pexamine(name, params.get("output", ""), image, graphics="stdvdm",
                          gcommands=f"{tag}.g", icommands=f"{tag}.i" if icursor else "",
                          use_display="no", mode="h", Stdout="stdout_", Stderr="stderr_",
                          **own)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        iraf.flpr()
        got = {"error": error[:500], "files": {}}
        for stream in ("stdout_", "stderr_"):
            path = Path(stream)
            got[stream[:-1]] = path.read_text(errors="replace") if path.exists() else ""
        for out in (params.get("output"), params.get("deletions")):
            if not out:
                continue
            if name.endswith(".fits"):
                found = sorted(Path().glob(out + "*"))
                if found:
                    iraf.tdump.unlearn()
                    iraf.tdump(str(found[0]), cdfile="", pfile="", datafile="dd_",
                               columns="ID", pwidth=-1, mode="h")
                    got["files"][out] = Path("dd_").read_text()
                    Path("dd_").unlink()
            else:
                got["files"][out] = (Path(out).read_text() if Path(out).exists() else None)
        if vdm.exists():
            shutil.copy(vdm, "vdm")
        Path("got.json").write_text(json.dumps(got))


CLEAR, LINE, MARKER, TEXT, PLSET, WCS = 6, 9, 10, 11, 15, 26


def frames(path):
    import numpy as np

    words, i, out, width = np.fromfile(path, dtype="<i2"), 0, [], 100
    while i < len(words):
        opcode, length = int(words[i + 1]), int(words[i + 2])
        data = words[i + 3:i + length]
        i += length
        if opcode == CLEAR:
            out.append({"wcs": [], "texts": [], "lines": []})
        elif not out:
            continue
        elif opcode == WCS:
            values = np.frombuffer(data[1:].tobytes(), dtype="<f4")[::2]
            ints = np.frombuffer(data[1:].tobytes(), dtype="<i4")[::2]
            wcs = [*(float(v) for v in values[:8]), *(int(t) for t in ints[8:10])]
            if not out[-1]["wcs"] or out[-1]["wcs"][-1] != wcs:
                out[-1]["wcs"].append(wcs)
        elif opcode == PLSET:
            width = int(data[1])
            out[-1]["type"] = int(data[0])
        elif opcode == TEXT:
            text = "".join(chr(c) for c in data[3:3 + int(data[2])])
            if not text.startswith("Community"):
                out[-1]["texts"].append(text)
        elif opcode in (LINE, MARKER):
            points = (data[1:1 + 2 * int(data[0])].astype(int) & 0xffff).tolist()
            out[-1]["lines"].append([len(out[-1]["texts"]), width, out[-1].get("type", 1),
                                     points])
    for frame in out:
        frame.pop("type", None)
    return out


def collect(folder):
    from pex_cases import CASES

    gold = {}
    for tag in CASES:
        here = Path(folder) / "pex" / tag
        gold[tag] = json.loads((here / "got.json").read_text())
        gold[tag]["frames"] = frames(here / "vdm") if (here / "vdm").exists() else []
    (HERE / "pexamine.json").write_text(json.dumps(gold, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--make":
        make(sys.argv[2])
    elif sys.argv[1] == "--collect":
        collect(sys.argv[2])
    else:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
