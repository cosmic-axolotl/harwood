"""IRAF 2.18's small tasks of proto, for tests/test_proto_iraf.py:

    python pro_inputs.py <folder>/fresh                              (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [start]  (PyRAF)
    python run.py --collect <folder>                                 (harwood's)

The last step writes proto.npz, all the pixels written, and index.json: what each case printed,
what it stopped on, the type and shape of its image, its header or the file it wrote.

ringavg calls its parameters label and vebar where they are labels and vebars, which IRAF's own
cl takes as abbreviations and PyRAF does not: run is of a copy with the names in full. columns
of mskregions marks what was in memory, as L_PV of peregfuncs.h is defined twice and takes the
place of L_NRANGES: MSKREGIONS names a program of the same source, as task mrfix, without the
line of pe_cols that sets it."""

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pro_cases import CASES  # noqa: E402

FIRST = {"epix": "image_name", "hfix": "images"}


def run(folder: Path, start: str) -> None:
    from pyraf import iraf

    iraf.images(_doprint=0)
    iraf.plot(_doprint=0)
    iraf.proto(_doprint=0)
    work = folder / "results"
    if not work.exists():
        shutil.copytree(folder / "fresh", work)
    script = Path(os.environ.get("IRAF", "/usr/lib/iraf/")) / "pkg/proto/ringavg.cl"
    text = script.read_text()
    for old, new in (("if (label)", "if (labels)"), ("if (vebar)", "if (vebars)"),
                     ("procedure ringavg", "procedure ringfix"),
                     ("\treal\tn, r,", "\tint\ti\n\treal\tn, r,")):
        assert old in text, old
        text = text.replace(old, new)
    (work / "ringfix.cl").write_text(text)
    iraf.chdir(str(work))
    iraf.task(ringfix=str(work / "ringfix.cl"))
    iraf.task(mrfix=os.environ["MSKREGIONS"])
    for number, (name, (task, params)) in enumerate(CASES.items(), start=1):
        if not name.startswith(start):
            continue
        for old in [*work.glob(f"out{number:03d}*"), *work.glob(f"cp{number:03d}*")]:
            old.unlink()
        params = dict(params)
        out = f"out{number:03d}"
        if task in FIRST:
            shutil.copy(work / f"{params[FIRST[task]]}.fits", work / f"cp{number:03d}.fits")
            params[FIRST[task]] = f"cp{number:03d}"
        elif task in ("imscale", "mkglbhdr"):
            params["output"] = out
        elif task == "mskregions":
            params["masks"] = f"{out}.pl"
        said = f"{out}.txt"
        call = {"ringavg": "ringfix", "mskregions": "mrfix"}.get(task, task)
        iraf.unlearn(call)
        pos = [params.pop("list1"), *([params.pop("list2")] if "list2" in params else [])] \
            if task == "joinlines" else []
        try:
            getattr(iraf, call)(*pos, Stdout=said, Stderr=said + "e", mode="h", **params)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open(said + "e", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    from harwood.core import plio

    pixels, index, work = [np.zeros(0, "f4")], {}, folder / "results"
    for number, (name, (task, _)) in enumerate(CASES.items(), start=1):
        entry = {}
        for key, end in (("said", "txt"), ("error", "txte")):
            file = work / f"out{number:03d}.{end}"
            lines = file.read_text(errors="replace").splitlines() if file.exists() else []
            if lines:
                entry[key] = lines
        for path in (work / f"out{number:03d}.fits", work / f"cp{number:03d}.fits",
                     work / f"out{number:03d}.pl"):
            if not path.exists():
                continue
            if path.suffix == ".pl":
                data, kind = plio.read(path)[0], 16
            else:
                with fits.open(path, do_not_scale_image_data=True) as hdul:
                    data, kind = hdul[0].data, hdul[0].header["BITPIX"]
                    if task in ("hfix", "mkglbhdr"):
                        entry["cards"] = [c.image.rstrip() for c in hdul[0].header.cards]
            if data is not None:
                entry["image"] = [kind, list(data.shape)]
                pixels.append(np.asarray(data, np.float32).ravel())
        index[name] = entry
    np.savez_compressed(HERE / "proto.npz", pixels=np.concatenate(pixels))
    (HERE / "index.json").write_text(json.dumps(index, indent=0))


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        run(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "")
