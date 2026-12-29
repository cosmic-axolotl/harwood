"""IRAF 2.18's ecidentify, ecreidentify and dispcor on echelle arcs, for
tests/test_ecidentify_iraf.py:

    HOME=<scratch with .iraf/uparm> python3 run.py --arcs <folder>      (PyRAF)
    python ec_inputs.py <folder> <folder>/fresh                         (harwood's)
    HOME=<the same> python3 run.py <folder> [K N]                       (PyRAF)
    HOME=<the same> python3 run.py --after <folder>                     (after those)
    python run.py --collect <folder>                                    (harwood's)

<folder>/thorium.dat is artdata$mkexamples/ecthorium.dat."""

import base64
import importlib.util
import json
import os
import re
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ec_cases", HERE / "ec_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def said(value):
    return ("yes" if value else "no") if isinstance(value, bool) else value


def package():
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.echelle(_doprint=0)
    iraf.echelle.logfile = "log.txt"
    return iraf


def arcs(folder: Path) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.artdata(_doprint=0)
    (folder / "arcs").mkdir(exist_ok=True)
    iraf.chdir(str(folder / "arcs"))
    for name, seed, xc in (("arc1", 1, 235.5), ("arc2", 2, 236.8)):
        iraf.mkechelle(
            name, clobber="yes", ncols=512, nlines=512, norders=10,
            title="Artificial Echelle Spectrum", header="artdata$mkexamples/archdr.dat",
            list="no", make="yes", comments="no", xc=xc, yc="INDEF", pixsize=0.027,
            profile="extracted", width=20.0, scattered=0.0, f=590.0, gmm="INDEF",
            blaze="INDEF", theta="INDEF", order=112, wavelength=5007.49, dispersion=2.61,
            cf=590.0, cgmm=226.0, cblaze=4.53, ctheta=-11.97, corder=1, cwavelength=6700.0,
            cdispersion=70.0, rv=0.0, z="no", continuum=20.0, temperature=0.0,
            lines="artdata$mkexamples/ecthorium.dat", nrandom=0, peak=-0.5, sigma=0.05,
            seed=1)
        iraf.mknoise(name, output="", background=0.0, gain=1.0, rdnoise=10.0, poisson="yes",
                     seed=seed, cosrays="", ncosrays=0, comments="no")


def run(folder: Path, first: int, every: int) -> None:
    iraf = package()
    for name, (images, options, (cursor, answers)) in \
            list(cases.cases().items())[first::every]:
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        shutil.copy(folder / "thorium.dat", work / "thorium.dat")
        iraf.chdir(str(work))
        (work / "cur").write_text(cursor, encoding="utf-8")
        (work / "ans").write_text(answers, encoding="utf-8")
        iraf.ecidentify.unlearn()
        try:
            iraf.ecidentify(images, database="database", coordlist="thorium.dat",
                            graphics="stdvdm", cursor="cur", Stdin="ans", Stdout="out.txt",
                            Stderr="err.txt", mode="h",
                            **{key: said(value) for key, value in options.items()})
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")
        print(name, flush=True)


def after(folder: Path) -> None:
    os.chdir(folder)
    iraf = package()

    def start(name):
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        shutil.copytree(folder / "results" / "good" / "database", work / "database")
        iraf.chdir(str(work))

    for name, options in cases.REID.items():
        start(f"re-{name}")
        given = dict(options)
        iraf.ecreidentify.unlearn()
        iraf.ecreidentify(given.pop("images"), "arc1", database="database",
                          logfiles="STDOUT", Stdout="out.txt", Stderr="err.txt", mode="h",
                          **{key: said(value) for key, value in given.items()})
        print(name, flush=True)
    for name, (refs, options) in cases.DISP.items():
        start(f"dc-{name}")
        shutil.copy(folder / "results" / "re-given" / "database" / "ecarc2",
                    "database/ecarc2")
        for i, ref in enumerate(refs.split(";"), 1):
            iraf.hedit("arc2.fits", f"REFSPEC{i}", ref, add="yes", verify="no", show="no",
                       update="yes", mode="h")
        iraf.dispcor.unlearn()
        iraf.dispcor("arc2", "out", table="", database="database", logfile="",
                     confirm="no", Stdout="out.txt", Stderr="err.txt", mode="h",
                     **{key: said(value) for key, value in options.items()})
        print(name, flush=True)


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    gold = {}
    for work in sorted((folder / "results").iterdir()):
        case = {}
        for stream in ("out", "err"):
            text = (work / f"{stream}.txt").read_text(encoding="utf-8", errors="replace")
            text = text.replace(str(work) + "/", "").replace(str(folder), "")
            case[stream] = re.sub(
                r"(?m)^(ECREIDENTIFY: )?.*IRAF V2.*$", r"\1IRAF", text)
        case["records"] = {
            path.name: re.sub(r"(?m)^# .*$", "#", path.read_text(encoding="utf-8"))
            for path in sorted((work / "database").glob("ec*"))} \
            if (work / "database").exists() else {}
        if work.name.startswith("dc-"):
            case.pop("records")
            data, header = fits.getdata(work / "out.fits", header=True)
            case["shape"] = data.shape
            case["data"] = base64.b85encode(zlib.compress(
                np.asarray(data, "<f4").tobytes(), 9)).decode()
            text = "".join(f"{header[k]:<68}" for k in header if k.startswith("WAT2"))
            case["wcs"] = re.findall(r'spec\d+ = "([^"]*)"', text)
        gold[work.name] = case
    (HERE / "gold.json").write_text(json.dumps(gold, indent=0), encoding="utf-8")


if __name__ == "__main__":
    word, *rest = sys.argv[1:]
    if word == "--arcs":
        arcs(Path(rest[0]).resolve())
    elif word == "--after":
        after(Path(rest[0]).resolve())
    elif word == "--collect":
        collect(Path(rest[0]).resolve())
    else:
        run(Path(word).resolve(), *(map(int, rest) if rest else (0, 1)))
