"""IRAF 2.18's crmedian, craverage, crnebula, crgrow, crfix, credit and crcombine, for
tests/test_crclean_iraf.py:

    python cr_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [case ...]  (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own; the last step writes crclean.npz, the images and masks as
case.name, and hashes.json, the hash of the images that are not kept whole."""

import contextlib
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cr_cases import CASES, KEYS, WHOLE  # noqa: E402

ASKED = {"crmedian": {"median": "", "sigma": "", "residual": "", "crmask": ""},
         "craverage": {"average": "", "sigma": "", "crmask": ""}}
MASKS = {"grow": "grow.pl", "flat": "flat.pl", "line": "line.pl"}
FRESH = ("a", "b", "s", "d", "sq", "small", "e1", "e2", "e3", "e4", "oldmask", "grow", "flat",
         "line", "big")


def run(folder: Path, wanted) -> None:
    from pyraf import iraf

    iraf.images(_doprint=0)
    iraf.tv(_doprint=0)
    iraf.proto(_doprint=0)
    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.crutil(_doprint=0)
    for name in wanted or CASES:
        task, params = CASES[name]
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        iraf.set(imtype="fits")             # crnebula leaves it at pl
        (work / "keys.cur").write_text(KEYS)
        for mask, copy in MASKS.items():
            iraf.imcopy(mask, copy, verbose="no")
        if name.startswith("old"):          # a mask extension, with other values put in it
            iraf.crmedian("a", "", crmask="old", mode="h", **{
                k: "" for k in ("median", "sigma", "residual")})
            iraf.imcopy("oldmask", "old[pl][*,*]", verbose="no")
        more = {}
        if task == "credit":        # its script does not compile in PyRAF, and only calls this
            task, more = "imedit", {"display": "no", "autodisplay": "no"}
        iraf.unlearn(task)
        try:
            getattr(iraf, task)(Stdout="out.txt", Stderr="err.txt", mode="h",
                                **{**ASKED.get(task, {}), **params}, **more)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")
        for mask in ("m", "old"):           # a compressed extension, made a plain image
            if (work / f"{mask}.fits").exists():
                iraf.imcopy(f"{mask}.fits[pl]", f"{mask}1.fits", verbose="no")


def digest(data) -> str:
    """The hash of an image in single precision."""
    return hashlib.sha1(data.astype("<f4").tobytes()).hexdigest()


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    from harwood.core import plio

    arrays, hashes = {}, {}
    for name in CASES:
        work = folder / "results" / name
        for path in sorted([*work.glob("*.fits"), *work.glob("*.pl")]):
            if path.stem in ("m", "old"):
                continue
            if path.stem in FRESH and (name, path.name) != ("grow_inplace", "grow.pl"):
                continue
            if path.suffix == ".pl":
                arrays[f"{name}.{path.stem}"] = plio.read(path)[0].astype(np.int16)
                continue
            with contextlib.suppress(OSError), fits.open(path) as hdul:
                data = next((h.data for h in hdul if h.data is not None), None)
                if data is None:
                    continue
                key = f"{name}.{path.stem}"
                if path.stem in ("m1", "old1"):
                    arrays[key] = data.astype(np.int8)
                elif name in WHOLE:
                    arrays[key] = data.astype(data.dtype.newbyteorder("="))
                else:
                    hashes[key] = digest(data)
    np.savez_compressed(HERE / "crclean.npz", **arrays)
    (HERE / "hashes.json").write_text(json.dumps(hashes, indent=0, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        run(Path(sys.argv[1]).resolve(), sys.argv[2:])
