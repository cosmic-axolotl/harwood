"""IRAF 2.18's nhedit, chpixtype, imdivide, imfunction, imslice, imstack and imtile, for
tests/test_imutil2_iraf.py:

    python iu_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [case ...]  (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own; the last step writes imutil2.json.gz: what it printed, and
each image it wrote. axes.json, what wcsctran says of the slices, is written by PyRAF."""

import contextlib
import gzip
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from iu_cases import AXES, CASES, COORDS  # noqa: E402

WCS = re.compile(r"^(OBJECT|WCSDIM|CTYPE\d|CRVAL\d|CRPIX\d|CDELT\d|CD\d_\d|LTV\d|LTM\d_\d|"
                 r"WAT\d_\d+|WAXMAP\d+)$")
FILES = re.compile(r"^(SIMPLE|BITPIX|NAXIS\d*|EXTEND|ORIGIN|DATE    |IRAF-TLM|DATAM|BSCALE|"
                   r"BZERO)")


def cards(path) -> list:
    """The header's cards as written, but for those that describe the file."""
    raw, found = Path(path).read_bytes(), []
    for i in range(0, len(raw), 80):
        card = raw[i:i + 80].decode("latin1").rstrip()
        if card == "END":
            break
        if not FILES.match(card):
            found.append(card)
    while found and not found[-1]:                  # IRAF leaves room at the end
        found.pop()
    return found


def stored(path) -> dict:
    """An image as IRAF or harwood wrote it."""
    from astropy.io import fits

    with fits.open(path, do_not_scale_image_data=True, memmap=False) as hdul:
        raw, header = hdul[0].data, hdul[0].header
        return {"bitpix": header["BITPIX"], "bzero": header.get("BZERO"),
                "shape": list(raw.shape), "data": raw.ravel().tolist(),
                "header": {k: v for k, v in header.items() if WCS.match(k)}}


def run(folder: Path, wanted) -> None:
    from pyraf import iraf

    iraf.images(_doprint=0)
    for name in wanted or CASES:
        task, params, typed = CASES[name]
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        iraf.unlearn(task)
        params = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                  for k, v in params.items()}
        (work / "typed").write_text(typed)
        try:
            getattr(iraf, task)(Stdin="typed", Stdout="out.txt", Stderr="err.txt", mode="h",
                                **params)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")
    if not wanted:
        axes(folder)


def axes(folder: Path) -> None:
    """What wcsctran says of the slices, to axes.json."""
    from pyraf import iraf

    iraf.imcoords(_doprint=0)
    out = []
    for name, text in COORDS.items():
        (folder / name).write_text(text)
    for case, image, coords in AXES:
        for system in ("physical", "world"):
            out.append(iraf.wcsctran(str(folder / coords), "STDOUT",
                                     str(folder / "results" / case / image), "logical", system,
                                     columns="1 2 3", verbose="no", Stdout=1, mode="h"))
    (HERE / "axes.json").write_text(json.dumps(out, indent=0))


def collect(folder: Path) -> None:
    out = {}
    fresh = {p.name: hashlib.md5(p.read_bytes()).digest() for p in
             (folder / "fresh").iterdir()}
    for name, (task, _, _) in CASES.items():
        work = folder / "results" / name
        said = [(work / f).read_text(encoding="utf-8").splitlines()
                if (work / f).exists() else [] for f in ("out.txt", "err.txt")]
        images = {}
        for path in sorted(work.glob("*.fits")):
            if fresh.get(path.name) == hashlib.md5(path.read_bytes()).digest():
                continue
            with contextlib.suppress(OSError, AttributeError):  # the stub of one that stopped
                images[path.stem] = cards(path) if task == "nhedit" else stored(path)
        out[name] = {"out": said[0], "err": said[1], "images": images}
    text = json.dumps(out, indent=0, sort_keys=True)
    with gzip.GzipFile(HERE / "imutil2.json.gz", "wb", mtime=0) as file:
        file.write(text.encode())


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        run(Path(sys.argv[1]).resolve(), sys.argv[2:])
