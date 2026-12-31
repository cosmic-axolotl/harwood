"""IRAF 2.18's lists package, for tests/test_lists_iraf.py, in IRAF's own cl (PyRAF prints the
numbers of a script its own way):

    HOME=<scratch with .iraf> python3 run.py <folder>

writes lists.json: what each case printed, on both streams, and the files it made. A session
for each case, with a limit of time and of size: average and tokens may never end."""

import json
import re
import resource
import subprocess
import sys
from pathlib import Path

from li_cases import CASES, FILES


def limit() -> None:
    resource.setrlimit(resource.RLIMIT_FSIZE, (2_000_000, 2_000_000))


def session(folder: Path, names: list[str]) -> None:
    said = ["lists"]
    for name in names:
        task, args, stdin = CASES[name]
        if stdin and stdin.startswith("cursor="):
            said.append(f'cl.gcur.p_filename = "{stdin[7:]}"')
            stdin = None
        args = args.replace("outroot=@", f"outroot={name}.")
        said.append(f"{task} {args}" + (f" < {stdin}" if stdin else "") + f" >& {name}.out")
    try:
        subprocess.run(["irafcl"], cwd=folder, input="\n".join([*said, "logout", ""]),
                       capture_output=True, text=True, timeout=5, preexec_fn=limit)
    except subprocess.TimeoutExpired:
        print("no end:", *names)


def main(folder: Path) -> None:
    folder.mkdir(parents=True)
    for name, text in FILES.items():
        (folder / name).write_text(text)
    joined = [n for n in CASES if re.match(r"av_[a-e]_", n)]
    session(folder, joined)
    for name in CASES:
        if name not in joined:
            session(folder, [name])
    out = {}
    for name in CASES:
        file = folder / f"{name}.out"
        said = file.read_text(errors="replace")[:20000] if file.exists() else None
        out[name] = {"out": said}
        files = sorted((f for f in folder.glob(f"{name}.*") if f.suffix[1:].isdigit()),
                       key=lambda f: int(f.suffix[1:]))
        if files:
            out[name]["files"] = [f.read_text() for f in files]
    here = Path(__file__).resolve().parent
    (here / "lists.json").write_text(json.dumps(out, indent=0) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
