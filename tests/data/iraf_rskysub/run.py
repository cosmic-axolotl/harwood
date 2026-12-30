"""IRAF 2.18's rskysub, for tests/test_rskysub_iraf.py:

    python rsk_inputs.py <folder>/fresh                              (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [start]  (PyRAF)
    python run.py --collect <folder>                                 (harwood's)

Each case is run in a folder of its own, as the task writes in the headers of its input. The
last step writes rskysub.npz, the pixels of the outputs and of the masks, and index.json: the
scale of each image, what its keywords say, what was printed and which masks there are.

With masks IRAF errs in three places, and RSKYSUB names a program of the same source, as task
rsfix, with them mended. In rs_pmnorm and rs_prmnorm of rsmmean.x the last line of the count of
exposures is not in its image yet when it is first read (an imflush of tmpim and tmpmsk). In
rs_pmaddsub, when two exposures enter at once the first is lost (the sum starts from ibuf and
mibuf, and not from obuf and mobuf). And in t_rskysub.x the ^ of imasks turns over the omasks
too, which the task itself wrote (msk_invert false for them)."""

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rsk_cases import CASES  # noqa: E402


def names(images: str, prefix: str) -> str:
    return ",".join(f"{prefix}{k}" for k in range(1, images.count(",") + 2))


def run(folder: Path, start: str) -> None:
    from pyraf import iraf

    iraf.proto(_doprint=0)
    iraf.task(rsfix=os.environ["RSKYSUB"])
    for name, (images, params) in CASES.items():
        if not name.startswith(start):
            continue
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        given = {k: v.format(o=names(images, "k"), h=names(images, "h"))
                 if isinstance(v, str) else v for k, v in params.items()}
        iraf.unlearn("rsfix")
        try:
            iraf.rsfix(images, names(images, "o"), Stdout="said.txt", Stderr="error.txt",
                         mode="h", **given)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("error.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    from harwood.core import plio

    pixels, masks, index = [], [], {}
    for name, (images, params) in CASES.items():
        work = folder / "results" / name
        entry = {key: (work / f"{key}.txt").read_text().splitlines()
                 for key in ("said", "error") if (work / f"{key}.txt").exists()}
        entry = {k: v for k, v in entry.items() if v}
        entry.update(scales=[], subs=[], outputs=[], omasks=[], holes=[])
        for k, image in enumerate(images.split(","), start=1):
            header = fits.getheader(work / f"{image}.fits")
            entry["scales"].append(header.get(params.get("skyscale", "SKYSCALE")))
            if (work / f"o{k}.fits").exists():
                with fits.open(work / f"o{k}.fits") as hdul:
                    entry["outputs"].append(k)
                    entry["subs"].append(hdul[0].header.get(params.get("skysub", "SKYSUB")))
                    pixels.append(np.asarray(hdul[0].data, np.float32).ravel())
            for key, prefix in (("omasks", "k"), ("holes", "h")):
                if (work / f"{prefix}{k}.pl").exists():
                    entry[key].append(k)
                    masks.append(np.asarray(plio.read(work / f"{prefix}{k}.pl")[0],
                                            np.int8).ravel())
        index[name] = entry
    np.savez_compressed(HERE / "rskysub.npz", pixels=np.concatenate(pixels),
                        masks=np.concatenate(masks))
    (HERE / "index.json").write_text(json.dumps(index, indent=0))


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        run(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "")
