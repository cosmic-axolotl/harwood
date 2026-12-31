"""IRAF 2.18's small tasks of obsutil, for tests/test_obsutil_iraf.py:

    python obs_inputs.py <folder>/fresh                              (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [start]  (PyRAF)

It writes index.json: what each case printed and what it stopped on."""

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from obs_cases import CASES  # noqa: E402


def run(folder: Path, start: str) -> None:
    from pyraf import iraf

    iraf.images(_doprint=0)
    iraf.proto(_doprint=0)
    iraf.noao(_doprint=0)
    iraf.obsutil(_doprint=0)
    work = folder / "results"
    if not work.exists():
        shutil.copytree(folder / "fresh", work)
    iraf.chdir(str(work))
    file = HERE / "index.json"
    index = json.loads(file.read_text()) if start and file.exists() else {}
    for name, (task, args, params) in CASES.items():
        if not name.startswith(start):
            continue
        iraf.unlearn(task)
        failed = ""
        try:
            getattr(iraf, task)(*args, Stdout="out.txt", Stderr="err.txt", mode="h", **params)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            failed = f"ERROR: {error}"
        entry = {}
        for key, path in (("said", work / "out.txt"), ("error", work / "err.txt")):
            text = path.read_text(errors="replace") if path.exists() else ""
            path.unlink(missing_ok=True)
            if text.strip():
                entry[key] = text.splitlines()
        if failed:
            entry["error"] = [*entry.get("error", []), *failed.splitlines()]
        index[name] = entry
    file.write_text(json.dumps({k: index[k] for k in CASES if k in index}, indent=0))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "")
