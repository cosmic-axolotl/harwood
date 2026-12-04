"""grpselect and pfmerge: select/t_grpselect.x, dpsgroup.x, dpgwselect.x (with
nstar/dpggroup.x's dp_ggroup) and t_pfmerge.x, dppfmerge.x.

grpselect keeps the groups of a group file whose size is within [min_group,
max_group] -- a group being a run of rows with the same GROUP; pfmerge writes several
photometry files as one PSF star list (id, x, y, magnitude, sky), headed by the first
file's header.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from pathlib import Path

from . import photlist, text
from .group import gr_row


def _banner_of(path) -> str:
    """dp_apbanner: the file's comment lines, but its #K ones, up to its first record."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            if line[1:2] == "K":
                continue
            out.append(line if line.endswith("\n") else line + "\n")
    return "".join(out)


def runs(group_ids) -> list[tuple[int, int, int]]:
    """dp_ggroup's groups: (group number, first row, last row + 1), a group a run of
    rows with the same number."""
    out = []
    start = 0
    for i in range(1, len(group_ids) + 1):
        if i == len(group_ids) or group_ids[i] != group_ids[start]:
            out.append((int(group_ids[start]), start, i))
            start = i
    return out


def grpselect(infile, outfile, min_group: int, max_group: int) -> list[str]:
    """dp_sgroup on a text group file. Returns the messages (verbose)."""
    from .pstselect import header_of

    phot, gids = photlist.read(infile, groups=True)
    out = header_of(infile)
    out += (text.iparam("MINSZGROUP", min_group, "number")
            + text.iparam("MAXSZGROUP", max_group, "number"))
    out += _banner_of(infile)
    say = []
    for gid, a, b in runs(gids):
        n = b - a
        if n < min_group or n > max_group:
            continue
        say.append(f"Selecting group: {gid:6d}  of {n:6d} star(s)")
        for k in range(a, b):
            out += gr_row(gid, phot.id[k], phot.x[k], phot.y[k], phot.mag[k], phot.sky[k])
    Path(outfile).write_text(out, encoding="utf-8")
    return say


def pfmerge(infiles, outfile) -> list[str]:
    """t_pfmerge on text files."""
    from .pstselect import header_of

    out = ""
    say = []
    for i, f in enumerate(infiles):
        say.append(f"Merging photometry file {f} into {outfile}")
        if i == 0:
            out += header_of(f) + text.banner(text.PS_BANNER)
        phot = photlist.read(f)
        for k in range(len(phot)):
            out += text.ps_row(phot.id[k], phot.x[k], phot.y[k], phot.mag[k], phot.sky[k])
    Path(outfile).write_text(out, encoding="utf-8")
    return say
