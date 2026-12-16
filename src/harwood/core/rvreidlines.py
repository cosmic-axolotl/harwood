"""IRAF's rvreidlines (noao.rv, noao/rv/rvidlines/t_reidentify.x with ID_TASK =
RVIDLINES): the lines identified in one spectrum by rvidlines found again in
others, and a redshift fitted to each.

It is reidentify's code, compiled for rvidlines: REFIT is 3, which means no
dispersion fit -- each feature is moved by the shift (or by id_shift's mode of
the differences between the reference features and the new spectrum's peaks,
with shift INDEF), centred, and the velocity is the weighted mean redshift of
the features with a rest coordinate. One `id` structure goes through the
whole run, so the shift, the redshift and the feature width and type in hand
carry from one spectrum to the next, as in IRAF.

What follows from the code, kept:

* nlost is applied to the features in hand *before* the reference record is
  read: at that moment there are none, so a trace stops only when every
  feature is lost;
* when two features end up closer than minsep the one further from its rest
  coordinate is dropped; the labels are not moved with the others when the
  list closes up, so a feature after a dropped one takes its neighbour's
  label;
* the image's apertures are matched to the saved ones by restoring each saved
  spectrum in turn, last first (id_getid), so an aperture with no reference
  starts from the first one saved;
* a database record already there for the new image is kept (override no),
  looked for in the database file as it was when it was first opened.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from . import iraffmt, shdr
from .rvidlines import (
    INDEFD,
    VLIGHT,
    RvidlinesError,
    RvidlinesSession,
    Saved,
    Source,
    find_peaks,
    is_indef,
)

f32 = np.float32
NBIN = 10


@dataclass
class Logs:
    """The log files open (and the standard output first, with verbose)."""
    stdout: bool
    files: list[str] = field(default_factory=list)


def _scan2(text: str, kind, what: str):
    """clscan + two garg: one or two values, the second the first when alone;
    INDEF for a double that is INDEF."""
    words = str(text).split()
    got = []
    for w in words[:2]:
        if kind is float and w.upper().startswith("INDEF"):
            got.append(None)
            continue
        try:
            got.append(kind(float(w)) if kind is int else float(w))
        except ValueError:
            break
    if not got:
        raise RvidlinesError(f"Error in '{what}' parameter")
    if len(got) == 1:
        got.append(got[0])
    return got


def _g(value, decpl: int, width: int) -> str:
    """%W.Pg of a double."""
    text = iraffmt.printf(float(value), "g", decpl, double=True, width=width)
    return text.rjust(width)


class Reidlines:
    """reiden (RVIDLINES): one run over a reference and its images."""

    def __init__(self, *, section: str = "middle line", nsum: str = "10",
                 newaps: bool = True, override: bool = False, trace: bool = False,
                 step: str = "10", shift: str = "0.", nlost: int = 0, cradius: float = 5.0,
                 threshold: float = 10.0, addfeatures: bool = False, coordlist: str = "",
                 match: float = 10.0, maxfeatures: int = 50, minsep: float = 2.0,
                 database: str = "database", logfiles: list[str] | None = None,
                 verbose: bool = False, zwidth: float = 100.0, ftype: str = "absorption",
                 fwidth: float = 4.0, observatory: str = "kpno",
                 keywords: dict | None = None, sysid: str = "harwood") -> None:
        self.section, self.nsum = section, nsum
        _scan2(nsum, int, "nsum")
        self.newaps, self.override, self.trace = newaps, override, trace
        self.step_text, self.shift_text = step, shift
        self.nlost = int(nlost)
        self.addfeatures = addfeatures
        self.verbose = verbose
        self.logs = Logs(verbose, list(logfiles or []))
        self.sysid = sysid
        self.kw = dict(coordlist=coordlist, database=database, match=match,
                       maxfeatures=maxfeatures, zwidth=zwidth, ftype=ftype, fwidth=fwidth,
                       cradius=cradius, threshold=threshold, minsep=minsep, logfile="",
                       observatory=observatory, keywords=keywords, sysid=sysid)
        self.id: RvidlinesSession | None = None
        self.out = ""
        self.out_err = ""

    # ------------------------------------------------------------ output

    def _say(self, text: str) -> None:
        """To the standard output, in order with the session's own."""
        if self.id is not None:
            self.id._print(text)
        else:
            self.out += text

    def _each_log(self, text: str, *, stdout: bool = True) -> None:
        if self.logs.stdout and stdout:
            self._say(text)
        for name in self.logs.files:
            with open(name, "a", encoding="utf-8") as fd:
                fd.write(text)

    def _loghdr(self, reference: str, flag: int) -> None:
        """ri_loghdr."""
        if flag == 1:
            self._each_log(f"\nRVREIDLINES: {self.sysid}\n")
        elif flag == 2:
            self._each_log(f"  Reference image = {reference}, New image = {self.id.image}\n"
                           f"{'Image Data':>20}  {'Found':>7} {'Fit':>7} {'Pix Shift':>9}  "
                           f"{'User Shift':>10} {'Velocity':>8}  {'RMS':>7}\n")
        elif flag == 3:
            self._each_log("    ** Too many features lost **\n")

    # ------------------------------------------------------- the image

    def _map(self, name: str) -> bool:
        """id_map; its error a warning, and the image passed over."""
        try:
            src = Source(name, self.section, self.nsum)
        except (RvidlinesError, OSError, ValueError) as error:
            text = f"Warning: {error}\n"
            if self.id is not None:
                self.id._eprint(text)
            else:
                self.out_err += text
            return False
        if self.id is None:
            self.id = RvidlinesSession(src, **self.kw)
            self.id.stdout = self.out + self.id.stdout
            self.id.stderr = self.out_err + self.id.stderr
        idd = self.id
        idd.src = src
        idd.image = src.image
        idd.line = tuple(src.line)
        idd.ap = (src.aps[idd.line[0] - 1], 1) if src.aps else tuple(src.line)
        idd.sh = src.open(idd.line)
        return True

    # ------------------------------------------------- saved spectra

    def _sid(self, n: int) -> None:
        """id_sid: what is in hand kept as saved spectrum n (1-based)."""
        idd = self.id
        if n > len(idd.saved):
            old = None
            idd.saved.append(Saved(idd.line, idd.ap, [], 0, 0.0, 0.0, 0.0, 0.0, 0,
                                   False, False, False, 0))
        else:
            old = idd.saved[n - 1]
        kept = idd.saved[n - 1]
        del old
        if idd.features:
            kept.features = copy.deepcopy(idd.features)
            kept.nalloc = len(idd.features)
        kept.line, kept.ap = idd.line, idd.ap
        kept.nfeatures = len(idd.features)
        kept.shift, kept.redshift = idd.shift, idd.redshift
        kept.rmsred, kept.zhelio = idd.rmsred, idd.zhelio
        kept.current = idd.current
        kept.newfeatures, kept.newcv, kept.newdb = idd.newfeatures, idd.newcv, idd.newdb

    def _saveid(self, line) -> None:
        idd = self.id
        n = next((k for k, kept in enumerate(idd.saved, 1) if kept.line == tuple(line)),
                 len(idd.saved) + 1)
        self._sid(n)

    def _getid(self, n: int) -> bool:
        """id_getid: saved spectrum n back in hand -- its features, not its shift or
        redshift (those come back only with a dispersion fit)."""
        idd = self.id
        if n < 1 or n > len(idd.saved):
            return False
        kept = idd.saved[n - 1]
        if kept.nfeatures > 0:
            idd.features = copy.deepcopy(kept.features[:kept.nfeatures])
            idd.nalloc = kept.nalloc
            idd.newfeatures = kept.newfeatures
            idd.current = kept.current
            idd.newdb = kept.newdb
        idd.line, idd.ap = kept.line, kept.ap
        return True

    def _gid(self, line) -> bool:
        idd = self.id
        n = next((k for k, kept in enumerate(idd.saved, 1) if kept.line == tuple(line)),
                 len(idd.saved) + 1)
        return self._getid(n)

    def _dbcheck(self, ap) -> bool:
        """id_dbcheck: is there a record for this spectrum already?"""
        idd = self.id
        try:
            dt = idd._dtremap(idd.image, "r")
        except RvidlinesError:
            return False
        sec = idd._dbsection(idd.image, ap)
        return f"identify {idd.image}{sec}" in dt["index"]

    def _set_line(self, line1: int, line2: int) -> None:
        idd = self.id
        idd.line = (line1, line2)
        ap1 = idd.src.aps[line1 - 1] if idd.src.aps else line1
        idd.ap = (ap1, line2)

    # -------------------------------------------------------- the shift

    def _shift(self) -> float:
        """id_shift: the mode of the differences between the new spectrum's peaks
        and the features, in bins of NBIN differences."""
        idd = self.id
        x = find_peaks(idd.data, 0.0, int(idd.minsep), 0, idd.maxfeatures, 0.0)
        y = []
        pix = None
        for v in x:
            pix = idd._center(v, idd.fwidth, idd.ftype, False)
            if not is_indef(pix):
                y.append(idd.fitpt(pix))
        diff = sorted(f32(yy - f.fit) for f in idd.features for yy in y)
        if not diff:
            return INDEFD if pix is None else pix
        dmin = f32(diff[-1] - diff[0])
        for i in range(0, len(diff) - NBIN):
            d = f32(diff[i + NBIN] - diff[i])
            if d < dmin:
                dmin = d
                pix = float(f32(diff[i] + f32(d / f32(2.0))))
        return INDEFD if pix is None else pix

    # --------------------------------------------------- reidentifying

    def _reidentify(self, fit_shift):
        """ri_reidentify; the shift found goes back to the caller."""
        idd = self.id
        n1 = len(idd.features)
        oldpix = [f.pix for f in idd.features]
        oldfit = [f.fit for f in idd.features]
        labels = [f.label for f in idd.features]
        if fit_shift is None or is_indef(fit_shift):
            if idd.features:
                idd.fwidth, idd.ftype = idd.features[0].fwidth, idd.features[0].ftype
            shift = self._shift()
        else:
            shift = fit_shift
        for f in idd.features:
            p = idd.fit_to_pix(f.fit + shift) if not is_indef(shift) else None
            p = idd._center(p, f.fwidth, f.ftype, False)
            f.pix = INDEFD if is_indef(p) else p
            if not is_indef(f.pix):
                f.fit = idd.fitpt(f.pix)
        feats = idd.features
        for i in range(len(feats) - 1):
            if is_indef(feats[i].pix):
                continue
            for j in range(i + 1, len(feats)):
                if is_indef(feats[j].pix):
                    continue
                if abs(feats[i].pix - feats[j].pix) < idd.minsep:
                    if abs(feats[i].fit - feats[i].user) < abs(feats[j].fit - feats[j].user):
                        feats[j].pix = INDEFD
                    else:
                        feats[i].pix = INDEFD
                        break
        pix_shift = fshift = z_shift = 0.0
        kept = []
        for i, f in enumerate(feats):
            if is_indef(f.pix):
                continue
            pix_shift += f.pix - oldpix[i]
            fshift += f.fit - oldfit[i]
            if oldfit[i] != 0.:
                z_shift += idd.zval(f.fit, oldfit[i])
            kept.append(f)
        # the labels stay where they were: PIX, FIT, USER, WTS, FWIDTH and FTYPE
        # close up, ID_LABEL does not
        for j, f in enumerate(kept):
            f.label = labels[j]
        idd.features = kept
        n2 = len(kept)
        pix_shift /= max(1, n2)
        fshift /= max(1, n2)
        z_shift /= max(1, n2)
        idd._velocity(False)
        v = idd.redshift * VLIGHT
        vrms = idd.rmsred * VLIGHT
        if idd.newcv:
            idd._fitdata()
            idd._fitfeatures()
        if self.addfeatures:
            if idd.features:
                idd.fwidth, idd.ftype = idd.features[0].fwidth, idd.features[0].ftype
            idd._linelist()
            if idd.newfeatures:
                idd._velocity(False)
                v = idd.redshift * VLIGHT
                vrms = idd.rmsred * VLIGHT
                if idd.newcv:
                    idd._fitdata()
                    idd._fitfeatures()
        nfit = sum(1 for f in idd.features if f.wts > 0.)
        head = f"{idd.image}{idd.section}"
        head = head.ljust(22)
        line = (f"{head}{n2:3d}/{n1:<3d} {nfit:3d}/{len(idd.features):<3d} "
                f"{_g(pix_shift, 3, 9)}  {_g(fshift, 3, 10)}  {_g(v, 3, 7)}  "
                f"{_g(vrms, 3, 7)}\n")
        if self.logs.stdout:
            self._say(line)
        for name in self.logs.files:
            head_lines: list = []
            text = idd._log_text(head_lines)
            with open(name, "a", encoding="utf-8") as fd:
                fd.write(line + "".join(head_lines) + text)
        return fshift

    def _one(self, reference: str, line, fit_shift, loghdr: list) -> float:
        """The body every loop shares: the spectrum, the log header the first time,
        the reidentification."""
        idd = self.id
        idd._gdata()
        idd._fitdata()
        if loghdr[0]:
            self._loghdr(reference, loghdr[0])
            loghdr[0] = 0
        return self._reidentify(fit_shift)

    def _store(self, line) -> None:
        idd = self.id
        if idd.features:
            idd._dbwrite(idd.image, idd.ap)
            self._saveid(line)

    # ---------------------------------------------------- the reference

    def reference(self, reference: str) -> None:
        """ri_reference: the reference's record, then its other lines or apertures."""
        if not self._map(reference):
            return
        idd = self.id
        start = list(idd.line)
        step = _scan2(self.step_text, int, "step")
        shift = _scan2(self.shift_text, float, "shift")
        nreid = max(1, len(idd.features) - self.nlost)
        idd._dbread(idd.image, idd.ap, False, False)
        self._saveid(idd.line)
        maxl = idd.src.maxline
        if not self.override:
            def readall(l2, l1s):
                for l1 in l1s:
                    self._set_line(l1, l2)
                    try:
                        idd._dbread(idd.image, idd.ap, False, False)
                    except RvidlinesError:
                        continue
                    self._saveid(idd.line)

            for l2 in range(start[1], 0, -step[1]):
                readall(l2, [v for v in range(start[0], 0, -step[0])
                             if not (v == start[0] and l2 == start[1])])
                readall(l2, range(start[0] + step[0], maxl[0] + 1, step[0]))
            for l2 in range(start[1] + step[1], maxl[1] + 1, step[1]):
                readall(l2, range(start[0] - step[0], 0, -step[0]))
                readall(l2, range(start[0] + step[0], maxl[0] + 1, step[0]))
        loghdr = [2]

        def sweep(l2, l1s, sign, fit_shift):
            """One run along line[1]; False when a trace has lost too much."""
            for l1 in l1s:
                if l1 == start[0] and l2 == start[1]:
                    continue
                self._set_line(l1, l2)
                if not self.override and self._dbcheck(idd.ap):
                    continue
                if not self.trace:
                    self._gid(start)
                    idd.line = (l1, l2)
                if shift[0] is None:
                    fit_shift = None
                elif not self.trace:
                    fit_shift = fit_shift + sign * shift[0]
                else:
                    fit_shift = sign * shift[0]
                fit_shift = self._one(reference, (l1, l2), fit_shift, loghdr)
                if len(idd.features) < nreid and self.trace:
                    self._loghdr(reference, 3)
                    return
                self._store((l1, l2))

        fs2 = shift[1]
        for l2 in range(start[1], 0, -step[1]):
            self._set_line(start[0], l2)
            if shift[1] is None:
                fs2 = None
            elif not self.trace:
                fs2 = fs2 - shift[1]
            else:
                fs2 = -shift[1]
            sweep(l2, range(start[0], 0, -step[0]), -1, fs2)
            self._gid(start)
            sweep(l2, range(start[0] + step[0], maxl[0] + 1, step[0]), 1, fs2)
        fs2 = 0.0
        for l2 in range(start[1] + step[1], maxl[1] + 1, step[1]):
            self._set_line(start[0], l2)
            if shift[1] is None:
                fs2 = None
            elif not self.trace:
                fs2 = fs2 + shift[1]
            else:
                fs2 = shift[1]
            sweep(l2, range(start[0], 0, -step[0]), -1, fs2)
            self._gid(start)
            sweep(l2, range(start[0] + step[0], maxl[0] + 1, step[0]), 1, fs2)

    # ------------------------------------------------------- the images

    def image(self, reference: str, name: str) -> None:
        """ri_image: each saved spectrum of the reference found in the image."""
        if not self._map(name):
            return
        idd = self.id
        idd._dt = None
        loghdr = [2]
        shift = _scan2(self.shift_text, float, "shift")[0]
        if idd.src.format in (shdr.ES, shdr.MS):
            for i in range(1, idd.src.maxline[0] + 1):
                ap = idd.src.aps[i - 1]
                j = len(idd.saved)
                while self._getid(j):
                    if ap == idd.ap[0]:
                        break
                    j -= 1
                if j == 0 and not self.newaps:
                    if self.verbose:
                        self._say(f"{idd.image}: Reference for aperture {ap} not found\n")
                    continue
                idd.ap = (ap, idd.ap[1])
                idd.line = (i, idd.line[1])
                if not self.override and self._dbcheck(idd.ap):
                    continue
                self._one(reference, idd.line, shift, loghdr)
                if idd.features:
                    idd._dbwrite(idd.image, idd.ap)
                    if j == 0 and self.newaps:
                        self._sid(len(idd.saved) + 1)
                        if self.verbose:
                            self._say(f"{idd.image}: New reference for aperture {ap}\n")
        else:
            i = 1
            while self._getid(i):
                if not self.override and self._dbcheck(idd.ap):
                    i += 1
                    continue
                self._one(reference, idd.line, shift, loghdr)
                if idd.features:
                    idd._dbwrite(idd.image, idd.ap)
                i += 1

    # -------------------------------------------------------------- run

    def run(self, reference: str, images: list[str]) -> tuple[str, str]:
        self._loghdr(reference, 1)
        self.reference(reference)
        for name in images:
            self.image(reference, name)
        if self.id is None:
            return self.out, self.out_err
        return self.id.stdout, self.id.stderr
