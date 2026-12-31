"""IRAF 2.18's starfocus and psfmeasure, for tests/test_starfocus_iraf.py:

    python star_inputs.py <folder>/star                            (harwood's)
    HOME=<scratch with .iraf/uparm> python3 star_run.py <folder>   (PyRAF)

It writes star.json and star.npz, as foc_run.py does its own."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "iraf_photcal"))
from foc_run import frames  # noqa: E402
from star_cases import CASES  # noqa: E402


def run(folder: Path) -> None:
    import numpy as np  # noqa: I001
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.obsutil(_doprint=0)
    work = folder / "star"
    iraf.chdir(str(work))
    index, points, marks = {}, [], []
    for name, (task, images, params, image, graph) in CASES.items():
        iraf.unlearn(task)
        (work / f"{name}.imc").write_text(image)
        (work / f"{name}.grc").write_text(graph)
        log, drawn, out, err = (work / n for n in ("log.txt", "g.mc", "out.txt", "err.txt"))
        for file in (log, drawn, out, err):
            file.unlink(missing_ok=True)
        entry = {}
        try:
            getattr(iraf, task)(images, logfile="log.txt", display="no",
                                imagecur=f"{name}.imc", graphcur=f"{name}.grc",
                                StdoutG="g.mc", Stdout="out.txt", Stderr="err.txt", mode="h",
                                **params)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            entry["error"] = str(error).splitlines()
        if log.exists():
            entry["log"] = log.read_text().splitlines()[1:]
        if err.exists() and err.read_text():
            entry["warned"] = err.read_text().splitlines()
        if name.startswith("keys-"):
            entry["said"] = [line for line in out.read_text().split("Community IRAF")[0]
                             .splitlines() if line.strip()] if out.exists() else []
            entry["frames"] = []
            for text, lines, found in frames(drawn):
                entry["frames"].append({"text": text, "size": len(lines),
                                        "marks": [m[0] for m in found]})
                points += lines
                marks += [m[1:] for m in found]
        index[name] = entry
    (HERE / "star.json").write_text(json.dumps(index, indent=0) + "\n")
    np.savez_compressed(HERE / "star.npz", points=np.array(points, np.int16),
                        marks=np.array(marks, np.int16))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
