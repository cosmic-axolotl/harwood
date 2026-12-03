"""Run StarFinder's IDL code in GDL and bring the arrays back -- the gabarito's engine.

Only the script that freezes StarFinder's answers uses this (build.py, beside it); the
tests read what they froze and need no GDL. GDL is GNU's free implementation of IDL:
StarFinder was written for IDL, and where GDL 1.1.3 and IDL differ the copies of StarFinder's
routines are changed for it (compat(): SEARCH2D, which GDL lacks, written again in gdl_compat/;
GDL's MEDIAN(/EVEN), which is wrong now and then; GDL's CATCH, which does not see an error
through a routine without ON_ERROR).

    run(script, inputs={"image": array}, outputs=["x", "y"]) -> {"x": array, ...}

An input named `image` is an IDL variable `image`, read before the script runs; each output
is written after it. numpy's (ny, nx) is IDL's [nx, ny]: the same bytes. Scalars come back as
0-d arrays. One thread (CPU, TPOOL_NTHREADS=1), so that TOTAL adds in the one order.

Where GDL lives is the environment's business: HARWOOD_GDL (the launcher, by default
~/src/gdl-deb/gdl.sh) and HARWOOD_STARFINDER_IDL (the IDL sources, by default
~/src/starfinder).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HOME = Path.home()
GDL = Path(os.environ.get("HARWOOD_GDL", HOME / "src/gdl-deb/gdl.sh"))
SOURCES = Path(os.environ.get("HARWOOD_STARFINDER_IDL", HOME / "src/starfinder"))

#: IDL type codes for the dtypes that cross.
_CODES = {np.dtype("uint8"): 1, np.dtype("int16"): 2, np.dtype("int32"): 3,
          np.dtype("float32"): 4, np.dtype("float64"): 5, np.dtype("complex64"): 6,
          np.dtype("int64"): 14}
_TYPES = {1: "uint8", 2: "<i2", 3: "<i4", 4: "<f4", 5: "<f8", 6: "<c8", 9: "<c16",
          12: "<u2", 13: "<u4", 14: "<i8", 15: "<u8"}
_MAKE = {1: "bytarr", 2: "intarr", 3: "lonarr", 4: "fltarr", 5: "dblarr", 6: "complexarr",
         14: "lon64arr"}


COMPAT = Path(__file__).with_name("gdl_compat")

#: StarFinder's routines that call MEDIAN(..., /EVEN), which GDL gets wrong (see
#: gdl_compat/median_even.pro): their copies call median_even instead.
EVEN_MEDIAN = ("image_background.pro", "stack_combine.pro", "halo_smooth.pro",
               "replace_pix.pro")


#: One-line fixes to StarFinder's own defects, applied to the copies when a run asks for
#: them (run(..., fixes=("deblend",))): file, the line as it is, the line as it should be.
FIXES = {
    # Since the list of stars became a structure of arrays (September 2024), N_ELEMENTS of
    # it is 1, so the new component of a blend got index 0 and the brightest star was fitted
    # in its place: no blend was ever split.
    "deblend": ("starfinder.pro", "index = n_elements(list) - 1",
                "index = n_elements(list.is_a_star) - 1"),
}


def compat(where: Path, fixes=()) -> Path:
    """The compatibility directory, made in `where`: GDL_COMPAT's routines (SEARCH2D, which
    GDL lacks, and median_even) and copies of StarFinder's .pro files made for GDL:

    - MEDIAN(..., /EVEN) calls median_even (GDL's MEDIAN /EVEN is wrong now and then);
    - every routine without ON_ERROR gets ON_ERROR, 2. GDL 1.1.3 carries an error up to a
      CATCH only through routines that have it, where IDL looks for the CATCH whatever they
      say; FITSTARS counts on its CATCH to take a diverged fit (an error in FS_MODEL, which
      has no ON_ERROR) as fit_error = -1. With a CATCH above, ON_ERROR changes nothing in IDL;
    - the FIXES asked for.

    The copies are made from the StarFinder sources on this machine and never kept:
    StarFinder's IDL code is not harwood's to distribute."""
    import re
    import shutil

    out = where / "compat"
    out.mkdir(exist_ok=True)
    even = re.compile(r"median\(([^;]*?),\s*/EVEN\)", re.IGNORECASE)
    for f in sorted((SOURCES / "idl").glob("*.pro")):
        text = f.read_text(errors="replace")
        if f.name in EVEN_MEDIAN:
            text, n = even.subn(r"median_even(\1)", text)
            if n == 0:
                raise RuntimeError(f"no MEDIAN(/EVEN) left to replace in {f.name}")
        (out / f.name).write_text(_with_on_error(text))
    for f in COMPAT.glob("*.pro"):
        shutil.copy(f, out / f.name)
    for key in fixes:
        name, old, new = FIXES[key]
        text = (out / name).read_text()
        if text.count(old) != 1:
            raise RuntimeError(f"{name} does not hold '{old}' once")
        (out / name).write_text(text.replace(old, new))
    return out


def _with_on_error(text: str) -> str:
    """ON_ERROR, 2 after the header of each routine that has no ON_ERROR of its own."""
    import re

    header = re.compile(r"^\s*(FUNCTION|PRO)\s+\w", re.IGNORECASE)
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if header.match(line)]
    inserts = []
    for k, i in enumerate(starts):
        stop = starts[k + 1] if k + 1 < len(starts) else len(lines)
        body = "\n".join(lines[i:stop])
        if re.search(r"^\s*on_error\b", body, re.IGNORECASE | re.MULTILINE):
            continue
        j = i
        while lines[j].split(";")[0].rstrip().endswith("$") and j + 1 < stop:
            j += 1
        inserts.append(j + 1)
    for j in reversed(inserts):
        lines.insert(j, "    on_error, 2")
    return "\n".join(lines) + "\n"


def path(compat_dir: Path) -> str:
    """GDL_PATH: the compatibility routines first, then StarFinder, then its astron."""
    return ":".join(f"+{d}" for d in (compat_dir, SOURCES / "idl", SOURCES / "astron"))


def available() -> bool:
    return GDL.exists() and (SOURCES / "idl" / "starfinder.pro").exists()


def run(script: str, inputs: dict | None = None, outputs: list[str] | tuple = (),
        timeout: float = 3600, fixes=()) -> dict[str, np.ndarray]:
    inputs = inputs or {}
    with tempfile.TemporaryDirectory(prefix="gdl_") as tmp:
        tmp = Path(tmp)
        lines = ["CPU, TPOOL_NTHREADS = 1", "!EXCEPT = 0"]
        for name, value in inputs.items():
            a = np.asarray(value)
            if a.dtype == np.float64 and a.ndim == 0:
                lines.append(f"{name} = {float(a)!r}D")
                continue
            if a.dtype not in _CODES:
                a = a.astype(np.float32 if a.dtype.kind == "f" else np.int32)
            file = tmp / f"in_{name}.bin"
            np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tofile(file)
            dims = ", ".join(str(d) for d in reversed(a.shape)) or "1"
            lines += [f"{name} = {_MAKE[_CODES[a.dtype]]}({dims})",
                      f"openr, u_, '{file}', /GET_LUN  &  readu, u_, {name}  &  free_lun, u_"]
            if a.ndim == 0:
                lines.append(f"{name} = {name}[0]")
        lines.append(script)
        for name in outputs:
            file = tmp / f"out_{name}.bin"
            lines += [f"if n_elements({name}) eq 0 then {name} = -999L",
                      f"openw, u_, '{file}.hdr', /GET_LUN  &  printf, u_, size({name})"
                      f"  &  free_lun, u_",
                      f"openw, u_, '{file}', /GET_LUN  &  writeu, u_, {name}  &  free_lun, u_"]
        lines.append("exit")
        pro = tmp / "run.pro"
        pro.write_text(_split("\n".join(lines)) + "\n")
        env = dict(os.environ, GDL_PATH=path(compat(tmp, fixes)))
        env.pop("GTK_IM_MODULE", None)
        done = subprocess.run([str(GDL), "-quiet", str(pro)], cwd=tmp, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=timeout)
        log = "\n".join(line for line in (done.stdout + done.stderr).splitlines()
                        if "Compiled module" not in line and "XIM input" not in line)
        # An error StarFinder catches itself (FITSTARS' CATCH, a diverged fit) is still
        # printed by GDL: what failed is told by the outputs that are missing.
        result = {}
        for name in outputs:
            file = tmp / f"out_{name}.bin"
            if not file.exists():
                raise RuntimeError(f"GDL wrote no {name}:\n{log}")
            head = [int(v) for v in (tmp / f"out_{name}.bin.hdr").read_text().split()]
            ndim = head[0]
            dims = head[1:1 + ndim]
            code = head[1 + ndim]
            a = np.fromfile(file, dtype=_TYPES[code])
            result[name] = a.reshape(tuple(reversed(dims))) if ndim else a.reshape(())
        result["_log"] = log
        return result


def _split(text: str) -> str:
    """GDL reads a .pro as a main program: a FOR or IF block spread over lines needs BEGIN;
    the scripts here write each statement on one line, so nothing more is done."""
    return text
