"""IRAF 2.18's utilities package, for tests/test_utilities_iraf.py, in IRAF's own cl:

    HOME=<scratch with .iraf> python3 run.py <folder>

writes utilities.json: what each case printed, on both streams, and the files it made. A
session for each case, with a limit of time and of size. Any python with astropy."""

import json
import resource
import subprocess
import sys
from pathlib import Path

from ut_cases import BINARY, CASES, FILES


def limit() -> None:
    resource.setrlimit(resource.RLIMIT_FSIZE, (2_000_000, 2_000_000))


def session(folder: Path, name: str) -> None:
    task, args = CASES[name]
    said = ["utilities", f"{task} {args.replace('@', name)} >& {name}.out", "logout", ""]
    try:
        subprocess.run(["irafcl"], cwd=folder, input="\n".join(said), capture_output=True,
                       text=True, errors="replace", timeout=5, preexec_fn=limit)
    except subprocess.TimeoutExpired:
        print("no end:", name)


def main(folder: Path) -> None:
    from astropy.io import fits

    folder.mkdir(parents=True)
    for name, text in FILES.items():
        (folder / name).write_text(text)
    for name, data in BINARY.items():
        (folder / name).write_bytes(data)
    out = {}
    for name in CASES:
        session(folder, name)
        file = folder / f"{name}.out"
        said = file.read_text(errors="replace")[:60000] if file.exists() else None
        out[name] = {"out": said}
        made = {f.suffix[1:]: f for f in sorted(folder.glob(f"{name}.*")) if f != file}
        if "fits" in made:
            with fits.open(made.pop("fits"), memmap=False) as hdus:
                out[name]["pixels"] = [float(v) for v in hdus[0].data.ravel()]
                out[name]["header"] = {k: hdus[0].header[k] for k in hdus[0].header
                                       if k[:2] in ("CR", "CD", "LT", "WC", "NA", "BI")}
        if made:
            out[name]["files"] = {k: f.read_bytes().decode("latin-1") for k, f in made.items()}
    here = Path(__file__).resolve().parent
    (here / "utilities.json").write_text(json.dumps(out, indent=0) + "\n")


main(Path(sys.argv[1]).resolve())
