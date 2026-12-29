"""Which number, beam and title each aperture gets: apextract's apids.x.

A fibre keeps its number whatever happens to its neighbours: where the gap to the next spectrum
is more than `maxsep`, a fibre is missing there and its number is passed over; and a table
(apidtable) says which numbers exist, what each was pointed at (the beam) and its title."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import advice

f32 = np.float32


@dataclass
class Row:
    ap: int
    beam: int
    title: str = ""


def _integer(word: str) -> int | None:
    return int(word) if re.fullmatch(r"[+-]?\d+", word) else None


def read(name: str) -> list[Row]:
    """ap_gids: 'aperture beam title' on each line of a file, or in the SLFIBn keywords of an
    image, where a position may come before the title."""
    name = name.strip()
    if not name:
        return []
    path = Path(name) if Path(name).exists() else Path(f"{name}.fits")
    if not path.exists():
        advice.fail(f"{name} not found", "check the name of the aperture table",
                    FileNotFoundError)
    with open(path, "rb") as handle:
        image = handle.read(6) == b"SIMPLE"
    if image:
        from astropy.io import fits

        header = fits.getheader(path)
        lines = [str(header[key]) for key in header if re.match(r"SLFIB\d", key)]
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for line in lines:
        words = line.split(None, 2)
        ap = _integer(words[0]) if words else None
        if ap is None:
            continue
        if ap < 1:
            advice.fail("Aperture numbers in apidtable must be > 0", f"correct {name}: {line}")
        beam = _integer(words[1]) if len(words) > 1 else None
        if beam is None:
            rows.append(Row(ap, ap, line.split(None, 1)[1].strip() if len(words) > 1 else ""))
            continue
        title = words[2].strip() if len(words) > 2 else ""
        if image:
            title = _position(title)
        rows.append(Row(ap, beam, title))
    if not rows:
        advice.fail(f"{name} has no apertures", "write an aperture, a beam and a title "
                                                "on each line")
    return rows


def _position(text: str) -> str:
    """'ra dec title' of a SLFIB keyword as IRAF writes it: title (ra dec)."""
    from .iraffmt import ctod, dtoc

    words = text.split(None, 2)
    if len(words) < 2:
        return text
    try:
        ra, dec = ctod(words[0]), ctod(words[1])
    except ValueError:
        return text
    if ra is None or dec is None:
        return text
    where = f"({dtoc(ra, 2, 'h')} {dtoc(dec, 2, 'h')})"
    return f"{words[2].strip()} {where}" if len(words) > 2 else where


def assign(apertures: list, maxsep: float, rows: list[Row] | None = None) -> None:
    """ap_ids and ap_titles: numbers and beams for the apertures without one, in the order
    they are in, from the first that has a number both ways."""
    rows = rows or []
    if not apertures:
        return
    maxsep = f32(maxsep)
    used = {ap.number for ap in apertures if ap.number is not None}
    first = next((i for i, ap in enumerate(apertures) if ap.number is not None), None)
    if first is None:
        first = 0
        apertures[0].number = rows[0].ap if rows else 1
        apertures[0].beam = rows[0].beam if rows else 1
        used.add(apertures[0].number)
    elif rows or apertures[first].beam is None:
        number = apertures[first].number
        apertures[first].beam = next((r.beam for r in rows if r.ap == number), number)

    def free(near, here, step: int) -> tuple[int, int]:
        skip = int(f32(abs(f32(here.centre) - f32(near.centre))) / maxsep)
        if not rows:
            number = near.number + step * skip
            while True:
                number += step
                if number != 0 and abs(number) not in used:
                    return abs(number), abs(number)
        if len(rows) <= len(apertures):     # every fibre of the table is there
            skip = 0
        at = next((k for k, r in enumerate(rows) if r.ap == near.number), None)
        if at is None:                      # not in the table: from the nearest that is
            at = min(range(len(rows)), key=lambda k: abs(near.number - rows[k].ap))
            skip -= 1
        k = at + step * skip
        while True:
            k += step
            if 0 <= k < len(rows):
                number, beam = rows[k].ap, rows[k].beam
            else:                           # past its ends: counting on
                past = k + 1 if k < 0 else k - len(rows)
                number, beam = rows[at].ap + past, max(0, rows[at].beam + past)
            if number != 0 and abs(number) not in used:
                return abs(number), beam

    for j in range(first - 1, -1, -1):
        apertures[j].number, apertures[j].beam = free(apertures[j + 1], apertures[j], -1)
        used.add(apertures[j].number)
    for i in range(first + 1, len(apertures)):
        if apertures[i].number is None:
            apertures[i].number, apertures[i].beam = free(apertures[i - 1], apertures[i], 1)
            used.add(apertures[i].number)
    titles = {r.ap: r.title for r in rows}
    for ap in apertures:
        if not ap.title:
            ap.title = titles.get(ap.number, "")
