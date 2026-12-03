"""Comparing lists of stars: StarFinder's compare_lists (compare_lists.pro)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import arrays


class Coincidences(NamedTuple):
    x1c: np.ndarray
    y1c: np.ndarray
    x2c: np.ndarray
    y2c: np.ndarray
    sub1c: np.ndarray         #: SUBSCRIPTS_1: the matched points of list 1
    sub2c: np.ndarray         #: SUBSCRIPTS_2: their partners in list 2
    sub1: np.ndarray          #: SUB1: list 1's points left without a partner (-1 if none)
    sub2: np.ndarray          #: SUB2: list 2's


def compare_lists(x1, y1, x2, y2, max_distance=None) -> Coincidences:
    """COMPARE_LISTS: each point of list 1, in its order, paired with the nearest point of
    list 2 not yet taken -- when it is within max_distance, if one is given."""
    x1, y1, x2, y2 = (np.atleast_1d(np.asarray(v)) for v in (x1, y1, x2, y2))
    n1, n2 = x1.size, x2.size
    marked1 = np.zeros(n1, bool)
    marked2 = np.zeros(n2, bool)
    s1: list[int] = []
    s2: list[int] = []
    for n in range(n1):
        u = np.flatnonzero(~marked2)
        if u.size == 0:
            continue
        d = arrays.distance(x1[n], y1[n], x2[u], y2[u])
        w = int(np.argmin(d))
        if max_distance is None or d[w] <= max_distance:
            s1.append(n)
            s2.append(int(u[w]))
            marked1[n] = True
            marked2[u[w]] = True
    s1a = np.array(s1, np.int64)
    s2a = np.array(s2, np.int64)
    left1 = np.flatnonzero(~marked1)
    left2 = np.flatnonzero(~marked2)
    return Coincidences(x1[s1a], y1[s1a], x2[s2a], y2[s2a], s1a, s2a,
                        left1 if left1.size else np.array([-1]),
                        left2 if left2.size else np.array([-1]))


def rot_trans(x, y, origin, angle):
    """ROT_TRANS: the points rotated by angle and moved by -origin -> (x', y')."""
    a = np.ravel(angle)[0]
    c, s = np.cos(a), np.sin(a)
    x = np.asarray(x)
    y = np.asarray(y)
    rtx = -origin[0] + x * c + y * s
    rty = -origin[1] - x * s + y * c
    return rtx, rty


def _frt_stack(x, y):
    n = np.size(x)
    z = np.zeros(2 * n, np.float32)
    z[0::2] = x
    z[1::2] = y
    return z


def find_rot_trans(x1, y1, x2, y2, origin_0, angle_0, origin_tol=0.1, angle_tol=0.01):
    """FIND_ROT_TRANS: the origin and angle that bring the points 1 onto the points 2, by
    Newton-Gauss from (origin_0, angle_0) -> (found, origin, angle)."""
    from . import arrays, fitting

    x1 = np.asarray(x1, np.float32)
    y1 = np.asarray(y1, np.float32)
    if x1.size < 2:
        raise ValueError("at least 2 points are required")
    f4 = np.float32

    def model(p):
        rtx, rty = rot_trans(x1, y1, p[0:2], p[2])
        return _frt_stack(rtx, rty)

    def iacobi(p, _pvar):
        n = x1.size
        jac = np.zeros((3, 2 * n), np.float32)
        one = np.ones(n, np.float32)
        zero = np.zeros(n, np.float32)
        jac[0] = _frt_stack(-one, zero)
        jac[1] = _frt_stack(zero, -one)
        rtx, rty = rot_trans(x1, y1, [0, 0], p[2])
        jac[2] = _frt_stack(rty, -rtx)
        return jac.T

    def converg(p0, p1):
        return (arrays.convergence(p0[0:2], p1[0:2], origin_tol, absolute=True)
                and arrays.convergence(p0[2:3], p1[2:3], angle_tol))

    p0 = np.array([origin_0[0], origin_0[1], angle_0], f4)
    found, p, _, _, _ = fitting.newton_gauss(model, iacobi, converg, p0, _frt_stack(x2, y2))
    return found, (p[0:2] if found else None), (p[2] if found else None)


def remove_coincident(x, y):
    """REMOVE_COINCIDENT: the points without repeats (the first of each kept)."""
    x = np.atleast_1d(x)
    y = np.atleast_1d(y)
    xo, yo = [x[0]], [y[0]]
    for n in range(1, x.size):
        if np.min(arrays.distance(x[n], y[n], np.array(xo), np.array(yo))) != 0:
            xo.append(x[n])
            yo.append(y[n])
    return np.array(xo, x.dtype), np.array(yo, y.dtype)



def match_coord(x1, y1, x2, y2, x_ref, y_ref, origin_0=(0.0, 0.0), angle_0=0.0,
                origin_tol=0.1, angle_tol=0.01):
    """MATCH_COORD: list 2 brought onto list 1's frame, by the rotation and shift that take
    the reference points' nearest stars in list 2 onto those in list 1 -> (x2rt, y2rt, origin,
    angle); x2rt is None when the reference stars repeat or the fit does not converge."""
    f4 = np.float32
    o0 = np.asarray(origin_0, f4)
    a0 = f4(angle_0)
    x2 = np.asarray(x2, f4)
    y2 = np.asarray(y2, f4)
    x2t, y2t = rot_trans(x2 + o0[0], y2 + o0[1], np.zeros(2, f4), -a0)
    n_ref = np.size(x_ref)
    x1r = np.zeros(n_ref, f4)
    y1r = np.zeros(n_ref, f4)
    x2r = np.zeros(n_ref, f4)
    y2r = np.zeros(n_ref, f4)
    for n in range(n_ref):
        w = int(np.argmin(arrays.distance(x_ref[n], y_ref[n], x1, y1)))
        x1r[n], y1r[n] = x1[w], y1[w]
        w = int(np.argmin(arrays.distance(x_ref[n], y_ref[n], x2t, y2t)))
        x2r[n], y2r[n] = x2t[w], y2t[w]
    x1r, y1r = remove_coincident(x1r, y1r)
    x2r, y2r = remove_coincident(x2r, y2r)
    if x1r.size != n_ref or x2r.size != n_ref:
        return None, None, None, None
    xt, yt = rot_trans(x2r, y2r, o0, a0)
    found, origin, angle = find_rot_trans(x1r, y1r, xt, yt, o0, a0, origin_tol, angle_tol)
    if not found:
        return None, None, None, None
    x2rt, y2rt = rot_trans(x2 + origin[0], y2 + origin[1], [0, 0], -angle)
    return x2rt, y2rt, origin, angle
