"""IRAF 2.18's convolve, gauss, gradient, laplace, mode, fmode, the ring filters and runmed,
for tests/test_imfilter_iraf.py:

    python imf_inputs.py <folder>/fresh                              (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [start]  (PyRAF; a case or more)
    python run.py --collect <folder>                                 (harwood's)

runmed of IRAF 2.18 stops with a segmentation violation on any list in a 64-bit machine:
lib/pkg/rmsorted.h turns the pointers of its two lists into short ones, which rms_open had done
already. RUNMED names a runmed.e of the same source, as task rmfix, with IN and OUT defined as
Mems[RMS_IN($1)+$2] and Mems[RMS_OUT($1)+$2], and Memr[sample] as Memr[P2R(sample)], which
stops scale=mode.

Every case in one copy of the images, its output o<number>.fits (runmed's o<number>_<k>, and
its masks p<number>_<k>) in the order of imf_cases.CASES. The last step writes imfilter.npz,
all the pixels one after another as they are in single precision, and index.json: for each
case, the type, the shape and what was printed, or what IRAF stopped on."""

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from imf_cases import CASES  # noqa: E402

ASKED = {"convolve": {"kernel": "", "xkernel": "", "ykernel": ""}}


def outputs(number: int, params: dict) -> tuple[list[str], list[str]]:
    count = len(params["input"].split(","))
    return ([f"o{number:03d}_{k}" for k in range(1, count + 1)],
            [f"p{number:03d}_{k}" for k in range(1, count + 1)])


def run(folder: Path, start: str) -> None:
    from pyraf import iraf

    iraf.images(_doprint=0)
    iraf.imfilter(_doprint=0)
    if "RUNMED" in os.environ:
        iraf.task(rmfix=os.environ["RUNMED"])
    work = folder / "results"
    if not work.exists():
        shutil.copytree(folder / "fresh", work)
    iraf.chdir(str(work))
    for number, (name, (task, params)) in enumerate(CASES.items(), start=1):
        if not name.startswith(start):
            continue
        for old in work.glob(f"[op]{number:03d}*"):
            old.unlink()
        images, masks = outputs(number, params)
        more = {"output": f"o{number:03d}"}
        if task == "runmed":
            more = {"output": ",".join(images), "masks": ",".join(f"{m}.pl" for m in masks)}
        said = f"o{number:03d}.txt"
        call = "rmfix" if task == "runmed" and "RUNMED" in os.environ else task
        iraf.unlearn(call)
        try:
            getattr(iraf, call)(Stdout=said, Stderr=said + "e", mode="h",
                                **{**ASKED.get(task, {}), **params, **more})
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open(said + "e", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    from harwood.core import plio

    pixels, index = [], {}
    for number, (name, (task, params)) in enumerate(CASES.items(), start=1):
        work = folder / "results"
        said = work / f"o{number:03d}.txt"
        entry = {"said": said.read_text().splitlines() if said.exists() else [], "images": []}
        images, masks = outputs(number, params)
        names = [*images, *masks] if task == "runmed" else [f"o{number:03d}"]
        for image in names:
            path = work / f"{image}.fits"
            if image[0] == "p" and "error" not in entry:
                data, kind = plio.read(work / f"{image}.pl")[0], 16
            elif path.exists():
                with fits.open(path) as hdul:
                    data, kind = np.array(hdul[0].data), hdul[0].header["BITPIX"]
            else:
                errors = work / f"o{number:03d}.txte"
                entry["error"] = errors.read_text().splitlines()[:1]
                continue
            entry["images"].append([kind, list(data.shape)])
            pixels.append(data.astype(np.float32).ravel())
        index[name] = entry
    np.savez_compressed(HERE / "imfilter.npz", pixels=np.concatenate(pixels))
    (HERE / "index.json").write_text(json.dumps(index, indent=0))


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        run(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "")
