"""sptime's pages: what was assumed, what came of it, what to doubt, and its graphs.

From iraf-community 2.18, noao/obsutil/src/sptime/t_sptime.x (st_results, st_check, st_snr1
and st_output). See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from contextlib import suppress

import numpy as np

from . import advice
from .gpage import Page
from .spgrating import RADIAN, nint
from .sptables import TableError
from .sptime import LISTED, C, Graph, H, Setup, f32, say

_TITLES = {"spectrograph": "title", "spectrum": "spectitle", "sky": "skytitle",
           "extinction": "exttitle", "emissivity": "emistitle", "telescope": "teltitle",
           "adc": "adctitle", "collimator": "coltitle", "aperture": "aptitle",
           "fiber": "fibtitle", "filter": "ftitle", "filter2": "f2title",
           "disperser": "disptitle", "xdisperser": "xdisptitle", "corrector": "cortitle",
           "camera": "camtitle", "detector": "dettitle"}
#: The outputs that are a table's own curve: what it is called without a title, and its label.
_CURVES = {"telescope": ("Telescope", "Telescope Transmission (%)"),
           "adc": ("ADC", "ADC (%)"), "fiber": ("Fiber", "Fiber (%)"),
           "filter": ("Filter", "Filter (%)"), "filter2": ("Filter", "Filter (%)"),
           "collimator": ("Collimator", "Collimator (%)"),
           "corrector": ("Corrector", "Corrector (%)"), "camera": ("Camera", "Camera (%)"),
           "detector": ("Detector", "DQE (%)")}
_ALWAYS = ("telescope", "collimator", "camera", "detector")
#: Those st_check looks at for wavelengths the table does not have.
_CHECKED = (("spectrum", "Spectrum"), ("sky", "Sky"), ("sensfunc", "Sensitivity"),
            ("extinction", "Extinction"), ("telescope", "Telescope"), ("adc", "ADC"),
            ("filter", "Filter"), ("filter2", "Second filter"), ("fiber", "Fiber"),
            ("collimator", "Collimator"), ("disperser", "Disperser"),
            ("xdisperser", "Cross disperser"), ("corrector", "Corrector"),
            ("camera", "Camera"), ("detector", "Detector"))


def title_of(st: Setup, table: str) -> str:
    param = _TITLES[table]
    given = str(st.given.get(param) or "")
    if given.strip():
        return given
    for other, name in (("spectrograph", param), ("", "title")):
        try:
            return st.tab.text(table, other, name)
        except TableError:
            pass
    return st.tab.all[table].name if table in st.tab else ""


def _model(st: Setup, word: str = "") -> str:
    if st.spectrum == "blackbody":
        return say("Blackbody spectrum of temperature %g K", st.param)
    kind = "lambda" if st.spectrum == "flambda_power" else "nu"
    return say(f"F({kind}) power law {word}of index %g", st.param)


def results(st: Setup) -> list[str]:
    """st_results: everything that was assumed."""
    out = [""]

    def put(text, *values):
        out.append(say(text, *values))

    def describe(label, table):
        out.append(label + title_of(st, table))
        with suppress(TableError):
            out.extend(st.tab.text(table, "", "description").splitlines())

    def has(table):
        return table in st.tab

    if st.spectrum is None:
        describe("Object spectrum: ", "spectrum")
    else:
        out.append("Object spectrum: " + _model(st))
        if st.av > 0:
            put("Reddening: E(B-V) of %g with A(V)/E(B-V) of %g", f32(st.av / st.rv), st.rv)
        put("Reference wavelength: %.4g %s", st.shown(st.refwave), st.units)
        if st.funits == "F_lambda":
            put("Reference flux: %.3g ergs/s/cm^2/A", st.refflux)
        elif st.funits == "F_nu":
            put("Reference flux: %.3g ergs/s/cm^2/Hz", st.refflux)
        else:
            put(f"Reference flux: {st.funits} = %.3g (%.3g ergs/s/cm^2/A)", st.refflux,
                st.reffl)
    if has("sky"):
        describe("Sky spectrum: ", "sky")
        if st.tab.all["sky"].ndim == 2:
            put("\tMoon phase: %d", st.phase)
    if st.airmass > 0:
        describe("Extinction: ", "extinction")
        put("\tAirmass: %.3g", st.airmass)
    put('Seeing: %.2g" (FWHM)', st.seeing)
    if has("emissivity") and st.thermal > 0:
        out.append("Thermal Background:")
        describe("\tEmissivity: ", "emissivity")
        put("\tTemperature: %.1g K", st.thermal)
    out.append("")
    describe("Telescope: ", "telescope")
    put("\tArea: %.1f m^2, Scale: %.4g arcsec/mm", f32(st.area / f32(10000)), st.telscale)
    if has("adc"):
        describe("ADC: ", "adc")
    if has("spectrograph"):
        describe("Spectrograph: ", "spectrograph")
    describe("Collimator: ", "collimator")
    put("\tFocal length = %.4g m", st.colfl)
    describe("Apertures: ", "aperture")
    (wide, long), (sx, sy) = st.apsize, st.scale
    if st.aptype == "circular":
        put('\tSize: %.2f", %.3g mm, %.1f pixels', wide, f32(wide / st.telscale),
            f32(wide / sx))
    else:
        put('\tSize: %.2f" x %.2f", %.3g x %.3g mm, %.1f x %.1f pixels', wide, long,
            f32(wide / st.telscale), f32(long / st.telscale), f32(wide / sx), f32(long / sy))
    for label, table in (("Fibers: ", "fiber"), ("Filter: ", "filter"),
                         ("Filter: ", "filter2")):
        if has(table):
            describe(label, table)
    for k, (label, table) in enumerate((("Disperser: ", "disperser"),
                                        ("Crossdisperser: ", "xdisperser"))):
        if st.gr[k] is not None:
            describe(label, table)
            out.extend(_disperser(st, k, table))
    if has("corrector"):
        describe("Corrector: ", "corrector")
    describe("Camera: ", "camera")
    put("\tFocal length = %.4g m, Resolution = %.1g pixels", st.camfl, st.res)
    describe("Detector: ", "detector")
    put('\tPixel size: %d microns, %.2f"', nint(f32(1000) * st.pixsize), sx)
    if st.bins != [1, 1]:
        put("\tBinning: %dx%d (XxY)", *st.bins)
    put("\tNumber of pixels = %d", st.pixels() // st.bins[0])
    put("\tRead noise = %.1f e-, Gain = %.1f e-/DN, Dark = %.3g e-/s", st.rdnoise, st.gain,
        st.dark)
    out.append("")
    put("Source pixels: %d pixels%s", st.nobjpix,
        " (aperture & camera resolution limited)" if st.limited
        else " (3xFWHM seeing disk & camera resolution)")
    if st.skysub == "none":
        out.append("Background pixels: no background subtraction done")
    elif st.skysub == "longslit":
        put("Background pixels: %3d pixels", st.nskypix)
    elif st.skysub == "multiap":
        put("Background pixels: %d apertures each with %d pixels", st.nskyaps,
            st.nskypix // max(1, st.nskyaps))
    else:
        put("Background pixels: shuffle with %d pixels (same as source)", st.nskypix)
    return [*out, ""]


def _disperser(st: Setup, k: int, table: str) -> list[str]:
    gr = st.gr[k]
    out = [say("\tCentral order = %d", gr.order),
           say("\tCentral wavelength = %.6g %s", st.shown(gr.w), st.units)]
    disp = abs(gr.dispersion)
    line = say("\tCentral dispersion = %.3g %s/mm", st.shown_width(disp, gr.w), st.units)
    if k == 0:
        line += say(", %.3g %s/pixel", st.shown_width(st.disp[0], gr.w), st.units)
    out.append(line)
    if st.disptype[k] == "grating" and gr.full:
        out.append(say("\tRuling = %d lines/mm", nint(gr.g * f32(1e7))))
        out.append(say("\tBlaze = %.1f deg", f32(gr.blaze * RADIAN)))
        if abs(gr.tilt) > 0.1:
            out.append(say("\tGrating tilt = %.1f degrees", gr.tilt))
            if abs(gr.magnification) < 0.99:
                out.append(say("\tGrating magnification = %.2f", gr.magnification))
        measured = f"{'x' if k else ''}eff{gr.order}" in st.tab or (
            gr.order == 1 and table in st.tab and st.tab.all[table].ndim != 0)
        out.append(f"\tUsing {'tabulated' if measured else 'predicted'} efficiencies")
    return out


def check(st: Setup, waves: np.ndarray) -> list:
    """st_check: what is wrong, or may be, and what to do about it."""
    out = []
    low, high = float(waves.min()), float(waves.max())
    for table, label in _CHECKED:
        if table not in st.tab:
            continue
        t = st.tab.all[table]
        order = {"disperser": st.orders[0], "xdisperser": st.orders[1]}.get(table)
        reach = t.range()
        if reach and (reach[0] / (order or 1) > low or reach[1] / (order or 1) < high):
            out.append(advice.warn(f"{label} table extrapolated in wavelength",
                        f"past its ends it is held at the last value: look for a table that "
                        f"goes from {low:.0f} to {high:.0f} Angstroms"))
        reach = t.range(1) if t.ndim == 2 else None
        if reach and table == "sky" and not reach[0] <= st.phase <= reach[1]:
            out.append(advice.warn("Sky table extrapolated in lunar phase",
                        f"--phase goes from {reach[0]:g} to {reach[1]:g} in it"))
    if st.skysub == "longslit" and st.nskypix <= 0:
        out.append(advice.warn("Slit is too short for sky subtraction",
                    "the source takes all of it: give a longer --length, or --skysub"))
    n = waves.size
    if n > 3:
        step = max(1, n // 21)
        where = waves[3 * step - 1:n - 3 * step:step]
    else:
        where = waves[:1]
    most, part = 0.0, 0.0
    for w in where:
        _, nobj, nsky = st.snr(w, st.time)
        most = max(most, float(nobj[0] + nsky[2]))
        if nobj[0] > 0:
            part = max(part, float(nobj[1] / nobj[0]), float(nobj[3] / nobj[0]))
    if most > st.saturation:
        out.append(advice.warn("Exposure may saturate.", "give a shorter --maxexp"))
    if most / st.gain > st.dnmax:
        out.append(advice.warn("Exposure may overflow DN maximum.", "give a shorter --maxexp"))
    if part > 0.1:
        out.append(advice.warn("More than 10% contribution from other orders.",
                    "a --filter that keeps them out is missing; --block yes says there is "
                    "one"))
    if st.gr[1] is not None:
        i = st.orders[0]
        dw = float(abs(st.gr[1].dispersion) * st.pixsize * f32(st.bins[1]))
        apart = int(float(st.wave) * (1 - i / (i + 1)) / dw)
        if apart < st.apsize[1] / st.scale[1]:
            out.append(advice.warn("Orders overlap", f"they are {apart} pixels apart: give a "
                                                     "shorter --length"))
    return out


def signal(st: Setup, r) -> list[str]:
    """st_snr1's page: the light's way to the detector, and what it is worth there."""
    out = []

    def put(text, *values):
        out.extend(say(text, *values).split("\n"))

    w, w0 = st.shown(st.wave), st.wave
    many = st.nexp > 1
    if many:
        put("---- Results for %d exposures of %.2fs at %.4g %s ----", st.nexp, st.time, w,
            st.units)
    else:
        put("---- Results for %.2fs exposure at %.4g %s ----", st.time, w, st.units)
    flux = float(r.nmag) * float(C * H / w0)
    ab = (say("%.3g", -2.5 * math.log10(flux) - 5 * math.log10(w0) - 2.40) if flux > 0
          else "INDEF")
    put("\nSource flux: %.3g photons/s/cm^2/A (AB=%s)", r.nmag, ab)
    put("Background flux: %.3g photons/s/cm^2/A (over source pixels)", r.bkg)
    put("\nTransmision/Efficiencies:%40t%10s %10s", "individual", "cumulative")
    total = 1.0
    if r.ext is not None and r.ext < 1:
        total *= float(r.ext)
        per = -2.5 * math.log10(r.ext) / float(st.airmass) if r.ext > 0 else math.inf
        put("    Atmosphere (%.2g mag/airmass)%40t%9.1f%% %9.1f%%", per, 100 * r.ext,
            100 * total)
    for name, label in LISTED:
        part = r.parts.get(name)
        if part is None or part >= (0.999 if name == "vignetting" else 1):
            continue
        total *= float(part)
        if name == "aperture":
            label += say(' (seeing=%.2g")', st.seeing)
        put(f"    {label}%40t%9.1f%% %9.1f%%", 100 * part, 100 * total)
    put("\nStatistics per exposure per pixel:%40t%10s %10s", "e-", "sigma")
    put("    Source%40t%10d %10.1f", r.nobj, math.sqrt(r.nobj))
    if r.nbkg > 0:
        put("    Background%40t%10d %10.1f", r.nbkg, math.sqrt(r.nbkg))
    put("    Dark%40t%10d %10.1f", r.ndark, math.sqrt(r.ndark))
    put("    Readout%40t%10w %10.1f", math.sqrt(st.nobjpix) * float(st.rdnoise))
    put("    Net%40t%10d %10.1f", r.nobj + r.nbkg + r.ndark, r.noise)
    ncols = nint(f32(st.disp[1] / st.disp[0]))
    wide = st.shown_width(st.disp[1], w0)
    put("\nSignal-to-Noise Statistics:")
    put("  %3d%7tper exposure per pixel", r.snr)
    put("  %3d%7tper exposure per %.3g %s (%d pixel) resolution element",
        r.snr * math.sqrt(ncols), wide, st.units, ncols)
    if many:
        each = math.sqrt(st.nexp)
        put("  %3d%10tper %d exposures per pixel", r.snr * each, st.nexp)
        put("  %3d%10tper %d exposures per %.3g %s (%d pixel) resolution element",
            r.snr * math.sqrt(ncols) * each, st.nexp, wide, st.units, ncols)
    whole = float(st.nexp * st.time)
    line = (say("Exposure time: %d exposures of %.2fs", st.nexp, st.time) if many
            else say("Exposure time: %.2fs", st.time))
    if whole > 60:
        line += say(" (%.1h)", whole / 3600)
    elif many:
        line += say(" (%.1f)", whole)
    if st.skysub == "shuffle":
        line += " (shuffled)"
    return [*out, "", line, ""]


def graph(st: Setup, name: str, waves: np.ndarray) -> Graph | None:
    """st_output: one of the quantities across the detector; None where there is none."""
    tab, n = st.tab, waves.size
    head = [title_of(st, "spectrograph")] if title_of(st, "spectrograph") else []
    source = title_of(st, "spectrum") or (_model(st, "spectrum ") if st.spectrum else "")
    percent, limits = "Transmission (%)", None
    total = st.nexp * max(float(st.time), 1.0)
    many = say("(%d exposures)", st.nexp) if st.nexp > 1 else ""
    exposure = say("Exposure time = %d seconds", total) + many
    x = np.array([st.shown(w) for w in waves], f32)

    def all_of(value):
        return np.array([value(w) for w in waves], f32)

    def table(what=name, factor=100):
        try:
            return all_of(lambda w: f32(factor * tab.at(what, w)))
        except TableError:
            return np.full(n, 100, f32)

    def photons(time):
        got = [st.snr(w, time) for w in waves]
        return (np.array([g[1] for g in got], f32), np.array([g[2] for g in got], f32))

    if name in ("rate", "counts"):
        labels = [f"{what} ({'ph/s/A' if name == 'rate' else 'counts'})"
                  for what in ("Object", "Background", "Total")]
        if name == "rate":
            nobj, nsky = photons(st.time)
            by, label = f32(st.time * st.disp[0]), "Photons/s/A"
            what, end = "photon rates", ""
        else:
            nobj, nsky = photons(f32(f32(st.nexp) * st.time))
            by, label = st.gain, "DN"
            what, end = "DN", say(" at gain of %.2g", st.gain)
        curves = [(labels[0], 1, nobj[:, 0] / by)]
        if nsky[:, 0].max() > 0:
            curves += [(labels[1], 2, nsky[:, 0] / by),
                       (labels[2], 3, (nobj[:, 0] + nsky[:, 0]) / by)]
            what = "Object, background, and total " + what + end
        else:
            what = "Object " + what + end
        title = [source, *([exposure] if name == "counts" else []), what]
    elif name == "object":
        nobj, _ = photons(f32(f32(st.nexp) * st.time))
        nobj, label = nobj / st.gain, "Object DN"
        order = st.orders[0]
        curves = [("Total Object (counts)", 1, nobj[:, 0])]
        others = [k for k in (1, 3) if nobj[:, k].max() > 0]
        if others:
            curves += [(f"Order {order + k - 2} (counts)", k + 1, nobj[:, k])
                       for k in sorted([*others, 2])]
        title = [source, exposure, say("Object DN at gain of %.2g", st.gain)
                 + (" with order contributions" if others else "")]
    elif name == "snr":
        each = f32(math.sqrt(st.nexp))
        curves = [("S/N", 1, all_of(lambda w: f32(each * st.snr(w, st.time)[0].snr)))]
        title, label = [source, exposure], "S/N"
    elif name == "atmosphere":
        try:
            values = all_of(lambda w: f32(
                100 * 10 ** (-0.4 * float(tab.at("extinction", w)) * float(st.airmass))))
        except TableError:
            values = np.full(n, 100, f32)
        title = [title_of(st, "extinction") or "Extinction", say("Airmass of %g", st.airmass)]
        curves, label = [("ATM Transmission (%)", 1, values)], percent
    elif name == "aperture":
        value = f32(100 * st.snr(st.wave, st.time)[0].parts.get("aperture", 1))
        title = [title_of(st, name) or "Aperture", say('Seeing of %.2f"', st.seeing)]
        curves, label = [("Aperture (%)", 1, np.full(n, value, f32))], percent
    elif name in _CURVES:
        if name not in _ALWAYS and name not in tab:
            return None
        called, column = _CURVES[name]
        title = [title_of(st, name) or called]
        curves, label = [(column, 1, table())], "DQE (%)" if name == "detector" else percent
    elif name in ("disperser", "xdisperser"):
        k = int(name == "xdisperser")
        if st.gr[k] is None:
            return None
        title = [title_of(st, name) or ("Crossdisperser" if k else "Disperser")]
        curves = [("Cross-disperser (%)" if k else "Disperser (%)", 1,
                   all_of(lambda w: f32(100 * st.dispeff(k, w, st.orders[k]))))]
        label = "Efficiency (%)"
    elif name == "spectrograph":
        if name not in tab or tab.all[name].ndim == 0:
            return None
        title, label = ["Spectrograph Other"], percent
        curves = [("Spectrograph Other (%)", 1, table())]
    elif name == "emissivity":
        if name not in tab or st.thermal <= 0:
            return None
        title = [title_of(st, name) or "Emissivity", say("Temperature  = %.1f K", st.thermal)]
        curves, label = [("Emissivity (%)", 1, table())], "Emissivity (%)"
    elif name == "thruput":
        title, label = ["System Thruput (Telescope to Detected Photons)"], "Thruput (%)"
        curves = [(label, 1, all_of(lambda w: f32(100 * st.snr(w, st.time)[0].thruput)))]
    else:
        return _sensitivity(st, name, waves, x, head)
    return Graph(name, [*head, *(t for t in title if t)], f"Dispersion ({st.units})", label,
                 x, curves, limits)


def _sensitivity(st: Setup, name: str, waves, x, head) -> Graph | None:
    """The instrument's own sensitivity, and what takes it to a measured one."""
    measured = name == "correction"
    if measured and "sensfunc" not in st.tab:
        return None
    airmass, st.airmass = st.airmass, f32(0)
    try:
        values = np.full(waves.size, np.nan)
        for i, w in enumerate(waves):
            count = float(st.snr(w, st.time)[1][0] / st.gain / st.time / st.disp[0])
            flux = float(st.flux(w))
            if count > 0 and flux > 0:
                values[i] = float(f32(2.5 * (math.log10(count) - math.log10(flux))))
    finally:
        st.airmass = airmass
    good = np.isfinite(values)
    if measured:
        low, high = st.tab.all["sensfunc"].range() or (0, 0)
        good &= (waves >= low) & (waves <= high)
        x, waves, values = x[good], waves[good], values[good]
        values = np.array([f32(10.0 ** (0.4 * (float(st.tab.at("sensfunc", w)) - v)))
                           for w, v in zip(waves, values, strict=True)], f32)
        try:
            called = st.tab.text("sensfunc", "", "title")
        except TableError:
            called = st.tab.all["sensfunc"].name
        title, label = f"Correction from: {called}", "Correction factor"
        column, least = label, 0.1
    else:
        title, label = "Sensitivity Function", "Magnitudes"
        column, least = "Sensitivity (mag)", 0.0
    if not values.size:
        return None
    reach = values[np.isfinite(values)]
    limits = None
    if reach.size and reach.min() < reach.max():
        room = 0.1 * max(least, float(reach.max() - reach.min()))
        limits = float(reach.min()) - room, float(reach.max()) + room
    return Graph(name, [*head, title], f"Dispersion ({st.units})", label, x,
                 [(column, 1, np.nan_to_num(values).astype(f32))], limits)


def listing(g: Graph) -> list[str]:
    """The graph as a table; the columns numbered as they come."""
    out = [f"# {line}" for line in g.title] + [f"# Column 1: {g.xlabel}"]
    out += [f"# Column {k}: {label}" for k, (label, _, _) in enumerate(g.curves, 2)]
    for i, x in enumerate(g.x):
        out.append(say("%12.8g", x) + "".join(say("  %12.8g", c[2][i]) for c in g.curves))
    return [*out, ""]


def _wider(low: float, high: float) -> tuple[float, float]:
    room = 0.1 * (high - low)
    return low - room, high + room


class Session:
    """The graphs one after the other: any key for the next, q to leave them."""

    def __init__(self, graphs: list[Graph], heading: str = "") -> None:
        self.graphs, self.heading, self.at = graphs, heading, 0
        self.done, self.said = False, ""
        self.page = self.draw(graphs[0])

    def key(self, key: str, *_) -> None:
        if key == "q" or self.at == len(self.graphs) - 1 and key != "b":
            self.done = True
            return
        self.at = max(0, self.at + (-1 if key == "b" else 1))
        self.page = self.draw(self.graphs[self.at])
        self.said = f"{self.at + 1}/{len(self.graphs)}: {self.graphs[self.at].name}"

    def draw(self, g: Graph) -> Page:
        page = Page()
        page.graph(1)
        page.view(0.15, 0.95, 0.15, 0.80)
        low, high = g.limits or _wider(min(float(c[2].min()) for c in g.curves),
                                       max(float(c[2].max()) for c in g.curves))
        page.window(*_wider(float(g.x.min()), float(g.x.max())), low, high)
        page.axes("", g.xlabel, g.ylabel)
        lines = [self.heading, *g.title]
        for k, line in enumerate(reversed(lines)):
            page.text(0.55, 0.812 + 0.027 * k, line, (0.5, 0.0), page=True)
        for k, (label, kind, values) in enumerate(g.curves):
            page.ltype = page.color = kind
            page.line(g.x, values)
            if len(g.curves) > 1:
                y = 0.775 - 0.027 * k
                page.view(0.0, 1.0, 0.0, 1.0)
                page.window(0.0, 1.0, 0.0, 1.0)
                page.line([0.17, 0.21], [y, y], clip=False)
                page.color = 1
                page.text(0.22, y, label, page=True)
                page.view(0.15, 0.95, 0.15, 0.80)
                page.window(*_wider(float(g.x.min()), float(g.x.max())), low, high)
        page.ltype = page.color = 1
        return page
