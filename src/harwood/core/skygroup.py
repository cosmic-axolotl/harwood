"""Distances on the sky, and lists of coordinates in groups: skysep and skygroup.

From IRAF 2.18's noao/nproto/skysep.cl and skygroup.cl. The groups are the ones skygroup.hlp
describes -- every member within the separation of another -- and not always the ones IRAF's
script makes: it compares the difference of the declinations, in degrees, with the separation,
in arcseconds; it breaks a group at any two members next to each other in right ascension that
are far apart in declination; and it does not join what is at the two sides of 0h."""

from __future__ import annotations

import math

import numpy as np


def separation(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """skysep: the arcseconds between two points given in degrees, from the chord."""
    r1, d1, r2, d2 = (math.radians(v) for v in (ra1, dec1, ra2, dec2))
    c1, c2 = math.cos(d1), math.cos(d2)
    x = math.cos(r1) * c1 - math.cos(r2) * c2
    y = math.sin(r1) * c1 - math.sin(r2) * c2
    z = math.sin(d1) - math.sin(d2)
    half = (x * x + y * y + z * z) / 4.0
    return 2 * math.degrees(math.atan2(math.sqrt(half), math.sqrt(max(0.0, 1 - half)))) * 3600


def groups(ra, dec, sep: float) -> list[list[int]]:
    """The points, in degrees, joined while each is within `sep` arcseconds of another. The
    groups and their members go in the order of the right ascension, and one that crosses 0h
    starts before it."""
    ra, dec = np.asarray(ra, float) % 360.0, np.asarray(dec, float)
    n = ra.size
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = np.argsort(dec, kind="stable")
    r, d = np.radians(ra[order]), np.radians(dec[order])
    xyz = np.stack([np.cos(r) * np.cos(d), np.sin(r) * np.cos(d), np.sin(d)], axis=1)
    reach = sep / 3600.0 * (1 + 1e-12) + 1e-12
    limit = 2 * math.sin(math.radians(min(sep / 3600.0, 180.0)) / 2) * (1 + 1e-12)
    ends = np.searchsorted(dec[order], dec[order] + reach, side="right")
    for i in range(n):
        near = np.sqrt(((xyz[i + 1:ends[i]] - xyz[i]) ** 2).sum(axis=1)) <= limit
        for k in np.flatnonzero(near):
            parent[root(int(order[i + 1 + k]))] = root(int(order[i]))
    members: dict[int, list[int]] = {}
    for i in np.argsort(ra, kind="stable"):
        members.setdefault(root(int(i)), []).append(int(i))
    out = []
    for group in members.values():
        # It starts after the widest stretch of right ascension without a member.
        gaps = [(ra[i] - ra[group[k - 1]]) % 360.0 for k, i in enumerate(group)]
        if len(group) > 1 and gaps[0] < max(gaps[1:]):
            start = int(np.argmax(gaps))
            group = group[start:] + group[:start]
        out.append(group)
    return sorted(out, key=lambda group: ra[group[0]])
