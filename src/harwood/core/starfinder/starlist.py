"""StarFinder's list of stars: one array per field (starlist.pro and its helpers).

IDL's list is a structure of float32 arrays x, sigma_x, y, sigma_y, f, sigma_f, c (the
correlation, -1 until measured) and a byte is_a_star. The helpers keep their IDL names:
update_list, merge_list, star_param, where_stars, extract_stars, sort_list, reverse_class.
An empty list is None, as IDL's is a variable with no tags.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import idl
from .idl import F4

FIELDS = ("x", "sigma_x", "y", "sigma_y", "f", "sigma_f", "c", "is_a_star")


@dataclass
class StarList:
    x: np.ndarray
    sigma_x: np.ndarray
    y: np.ndarray
    sigma_y: np.ndarray
    f: np.ndarray
    sigma_f: np.ndarray
    c: np.ndarray
    is_a_star: np.ndarray

    def __len__(self):
        return self.is_a_star.size

    def copy(self):
        return StarList(*(getattr(self, k).copy() for k in FIELDS))


def starlist(n, x=None, y=None, f=None, c=None):
    """STARLIST: n empty entries, filled with x, y, f (and c) when given."""
    n = int(n)
    lst = StarList(np.zeros(n, F4), np.zeros(n, F4), np.zeros(n, F4), np.zeros(n, F4),
                   np.zeros(n, F4), np.zeros(n, F4), np.full(n, -1.0, F4),
                   np.zeros(n, np.uint8))
    if x is not None and y is not None:
        update_list(lst, None, x, y, f, c)
    return lst


def _s(s, n):
    return np.arange(n) if s is None else np.atleast_1d(np.asarray(s, dtype=np.int64))


def update_list(lst, s, x, y, f=None, c=None, sigma_x=None, sigma_y=None, sigma_f=None,
                is_star=False):
    """UPDATE_LIST: the entries s (all, when None) given these values, and marked as stars
    or not; a negative first subscript changes nothing."""
    s = _s(s, np.size(x))
    if s.size == 0 or s[0] < 0:
        return
    lst.x[s] = x
    lst.y[s] = y
    if f is not None:
        lst.f[s] = f
    if c is not None:
        lst.c[s] = c
    if sigma_x is not None:
        lst.sigma_x[s] = sigma_x
    if sigma_y is not None:
        lst.sigma_y[s] = sigma_y
    if sigma_f is not None:
        lst.sigma_f[s] = sigma_f
    lst.is_a_star[s] = 1 if is_star else 0


def create_element(x, y, f):
    lst = starlist(1)
    update_list(lst, None, x, y, f)
    return lst


def merge_list(l1, l2):
    if l1 is None:
        return l2
    return StarList(*(np.concatenate([getattr(l1, k), getattr(l2, k)]) for k in FIELDS))


def add_subscript(subscripts, s):
    sub = np.atleast_1d(subscripts)
    return np.atleast_1d(s) if sub[0] < 0 else np.concatenate([sub, np.atleast_1d(s)])


def star_param(lst, s=None):
    """STAR_PARAM -> (n, x, y, f, c, sigma_x, sigma_y, sigma_f) of the entries s."""
    if lst is None:
        return (0,) + (None,) * 7
    s = _s(s, len(lst))
    if s.size == 0 or s[0] < 0:
        return (0,) + (None,) * 7
    return (s.size, lst.x[s], lst.y[s], lst.f[s], lst.c[s], lst.sigma_x[s], lst.sigma_y[s],
            lst.sigma_f[s])


def where_stars(lst, lx=None, ux=None, ly=None, uy=None):
    """WHERE_STARS: the stars' subscripts, those within [lx, ux] x [ly, uy] when given;
    [-1] when none."""
    if lst is None:
        return np.array([-1])
    flag = lst.is_a_star.astype(bool)
    if lx is not None:
        flag = flag & (lst.x >= lx) & (lst.x <= ux) & (lst.y >= ly) & (lst.y <= uy)
    w = np.flatnonzero(flag)
    return w if w.size else np.array([-1])


def count(s):
    return 0 if np.atleast_1d(s)[0] < 0 else np.size(s)


def extract_stars(lst):
    """EXTRACT_STARS -> (sublist of the stars or None, n)."""
    s = where_stars(lst)
    n = count(s)
    if n == 0:
        return None, 0
    return StarList(*(getattr(lst, k)[s] for k in FIELDS)), n


def sort_list(lst):
    """SORT_LIST: by decreasing flux (SORT reversed: equal fluxes in reverse order)."""
    if lst is None:
        return None
    s = idl.reverse(idl.sort(lst.f))
    return StarList(*(getattr(lst, k)[s] for k in FIELDS))


def reverse_class(lst, s=None):
    s = _s(s, len(lst))
    out = lst.copy()
    out.is_a_star[s] = (~out.is_a_star[s].astype(bool)).astype(np.uint8)
    return out


def is_star(lst, s):
    return bool(lst.is_a_star[s])
