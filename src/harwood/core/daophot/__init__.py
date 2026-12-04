"""IRAF's daophot (noao.digiphot.daophot), ported from the SPP of IRAF 2.18.1.

Stetson's DAOPHOT II as NOAO carried it into IRAF: the PSF built from stars of the
frame (an analytic function and look-up tables of what it leaves), and the fits that
use it -- peak (one star), nstar (a group), allstar (all of them at once) -- with
group, grpselect, substar, addstar, seepsf, pstselect and pfmerge around them.

The arithmetic is IRAF's as it is built (SPP -> Fortran -> f2c -R -> C): REAL is
single precision, each operation rounded to it, and an expression is carried in
double from a call to exp, log, sqrt or a real power on, rounded once when stored.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""
