"""XStarFinder's session: the image, its noise, PSF, background, stars and next command.

XStarFinder is a window over StarFinder's routines that keeps what each gave for the next:
the PSF extracted goes to the search of the stars, the stars found go back to the PSF, made
again with their neighbours taken out. This is that memory, without a window: each step is a
harwood command (`line`), whose files the session takes when it has run (`took`). So what the
window does can be typed, and is in the log as if it had been.

StarFinder writes each result over the one before; here each has a name of its own
(field.psf1.fits, field.psf2.fits...), and none is lost.

The stars chosen are 1-based x, y, as everywhere a person sees them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..i18n import N_

#: What the window can show, in the order of XStarFinder's "Select data" menu.
LAYERS = ("image", "psf", "background", "stars", "field", "residual")
#: The lists a click adds to.
KINDS = ("psf", "secondary", "reference")
#: The box CLICK_ON_MAX looks for the maximum in, for each: its own default for the PSF stars,
#: 3 for the secondary sources (XPsf_Extract); the PSF's FWHM for the reference stars, 3 before
#: there is one (XStarFinder's "Reference sources").
CLICK_BOX = {"psf": 11, "secondary": 3, "reference": 3}


class NotYet(ValueError):
    """A step asked for before what it needs is there; `fix` says what to do."""

    def __init__(self, what: str, fix: str) -> None:
        super().__init__(what)
        self.fix = fix


@dataclass
class Step:
    """One command, and what the session has when it has worked."""

    name: str
    line: str
    gives: dict[str, Path]          #: what of the session each file becomes


@dataclass
class Session:
    image: Path                     #: the image being worked on (repaired, once it is)
    folder: Path                    #: where the results go
    original: Path | None = None    #: the image first given
    psf: Path | None = None
    noise: Path | None = None
    table: Path | None = None       #: the stars found
    background: Path | None = None
    stars: Path | None = None       #: their synthetic image
    residual: Path | None = None
    fitted_psf: Path | None = None  #: the PSF the stars were found with
    other: Path | None = None       #: list 2, to compare
    matched: Path | None = None     #: list 2 on the frame of this image
    pairs: Path | None = None
    picks: dict[str, list[tuple[float, float]]] = field(
        default_factory=lambda: {kind: [] for kind in KINDS})
    history: list[str] = field(default_factory=list)
    _pixels: tuple[Path, np.ndarray] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.image = Path(self.image).absolute()
        self.folder = Path(self.folder).absolute()
        if self.original is None:
            self.original = self.image

    # ------------------------------------------------------------- the names

    @property
    def stem(self) -> str:
        name = self.original.name
        for ending in (".fits.fz", ".fits.gz", ".fits", ".fit", ".imh"):
            if name.lower().endswith(ending):
                return name[: -len(ending)]
        return self.original.stem

    def new_name(self, kind: str, ending: str) -> Path:
        """field.psf3.fits after field.psf1 and 2: never a file that is there."""
        taken = re.compile(re.escape(f"{self.stem}.{kind}") + r"(\d+)\.")
        last = 0
        if self.folder.is_dir():
            for path in self.folder.iterdir():
                found = taken.match(path.name)
                if found:
                    last = max(last, int(found.group(1)))
        return self.folder / f"{self.stem}.{kind}{last + 1}{ending}"

    # ------------------------------------------------------------- the picks

    def snap(self, kind: str, xs, ys, saturation: float | None = None):
        """CLICK_ON_MAX, as the window calls it for each list: the brightest pixel of a box
        about each place; a saturated PSF star stays where it was put."""
        from . import search

        box = CLICK_BOX[kind]
        if kind == "reference" and self.psf is not None:
            fwhm = self.summary()["fwhm"]
            box = max(int(round(fwhm)), 1) if fwhm else box
        data = self.pixels()
        ny, nx = data.shape
        xs, ys = (np.atleast_1d(np.asarray(v, float)) - 1 for v in (xs, ys))
        inside = (xs > -0.5) & (xs < nx - 0.5) & (ys > -0.5) & (ys < ny - 0.5)
        upper = saturation if kind == "psf" else None
        x, y = search.click_on_max(data, xs[inside], ys[inside], box, upper)
        return [(float(a) + 1, float(b) + 1) for a, b in zip(x, y, strict=True)]

    def pixels(self) -> np.ndarray:
        """The image's pixels, read once."""
        if self._pixels is None or self._pixels[0] != self.image:
            self._pixels = (self.image, read_image(self.image)[0])
        return self._pixels[1]

    def pick(self, kind: str, x: float, y: float, near: float = 3.0,
             saturation: float | None = None) -> bool:
        """A click: the star there added to the list, or taken off it when one of the list
        is within `near` pixels. True when it was added."""
        if self.drop(kind, x, y, near):
            return False
        for place in self.snap(kind, [x], [y], saturation):
            if place in self.picks[kind]:           # the click fell on a star chosen
                self.picks[kind].remove(place)
                return False
            self.picks[kind].append(place)
            return True
        return False

    def drop(self, kind: str, x: float, y: float, near: float = 3.0) -> bool:
        chosen = self.picks[kind]
        if not chosen:
            return False
        gaps = [math.hypot(x - a, y - b) for a, b in chosen]
        k = int(np.argmin(gaps))
        if gaps[k] > near:
            return False
        del chosen[k]
        return True

    def load_picks(self, kind: str, path, saturation: float | None = None) -> int:
        """The list from a file (daofind's, DS9's, starfinder's), over the one there is."""
        from .. import catalog

        x, y = catalog.coordinates(catalog.read(path), path)
        self.picks[kind] = self.snap(kind, x, y, saturation)
        return len(self.picks[kind])

    def cutout(self, x: float, y: float, side: int) -> np.ndarray:
        """The box about a star, for the look XPsf_Extract gives at each one chosen."""
        data = self.pixels()
        i, j, half = int(round(x)) - 1, int(round(y)) - 1, max(side // 2, 3)
        return data[max(j - half, 0):j + half + 1, max(i - half, 0):i + half + 1]

    def trouble(self, x: float, y: float, side: int,
                saturation: float | None = None) -> str:
        """What a PSF star has against it: "saturated", "near the edge", or nothing."""
        data = self.pixels()
        ny, nx = data.shape
        if saturation is not None and data[int(round(y)) - 1, int(round(x)) - 1] >= saturation:
            return "saturated"
        half = side / 2
        if min(x - 1, y - 1, nx - x, ny - y) < half:
            return "near the edge"
        return ""

    def suggested_size(self, saturation: float | None = None) -> int | None:
        """A side for the PSF, 15 FWHM of the brightest star chosen that is not saturated
        (XPsf_Extract offers 0 and waits for a number): odd, no more than half the image."""
        from .psf import peak_fwhm

        data = self.pixels()
        places = [(int(x) - 1, int(y) - 1) for x, y in self.picks["psf"]]
        if saturation is not None:
            places = [(i, j) for i, j in places if data[j, i] < saturation]
        if not places:
            return None
        i, j = max(places, key=lambda p: data[p[1], p[0]])
        try:
            fwhm = float(peak_fwhm(data, x=i, y=j, mag=3, cubic=True))
        except (ValueError, IndexError):
            return None
        if not math.isfinite(fwhm) or fwhm <= 0:
            return None
        return max(min(int(round(15 * fwhm)), min(data.shape) // 2), 9) | 1

    def _write_picks(self, kind: str) -> Path:
        """The list as a file, for the command to read."""
        from astropy.table import Table

        from .. import catalog

        path = self.new_name({"psf": "psfstars", "secondary": "secondary",
                              "reference": "reference"}[kind], ".coo")
        x, y = zip(*self.picks[kind], strict=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        catalog.write(Table({"x": x, "y": y}), path, harwood_image=str(self.original))
        return path

    # -------------------------------------------------------------- the steps

    @property
    def varies(self) -> bool:
        """Whether the PSF is svpsf_extract's, one for each region."""
        return self.psf is not None and is_stack(self.psf)

    def noise_line(self, gain: float | None = None, nterms: int = 3) -> Step:
        out = self.new_name("noise", ".fits")
        return self._step("gauss_noise_std", {"image": self.image, "output": out,
                                              "gain": gain, "nterms": nterms},
                          {"noise": out})

    def replace_line(self, boxsize: int = 3) -> Step:
        out = self.new_name("fixed", ".fits")
        return self._step("replace_pix", {"image": self.image, "output": out,
                                          "boxsize": boxsize}, {"image": out})

    def extract_line(self, psf_size: int, regions: tuple[int, int] = (1, 1),
                     saturation: float | None = None, **options) -> Step:
        """The PSF. The first time from the stars chosen, with the secondary sources chosen
        near them; once the stars of the image are known, their neighbours are taken out
        instead, as XStarFinder does. With more than one region, svpsf_extract's."""
        known = self.table is not None and self.fitted_psf is not None
        if regions != (1, 1):
            return self._extract_regions(psf_size, regions, saturation, known, options)
        if not self.picks["psf"]:
            raise NotYet(N_("no star chosen for the PSF"),
                         N_("click on bright stars away from the edges, or load a list"))
        out = self.new_name("psf", ".fits")
        values = {"image": self.image, "stars": self._write_picks("psf"),
                  "psf_size": psf_size, "output": out, "upper_level": saturation,
                  "boxsize": 0, **options}           # each is on its maximum already
        gives = {"psf": out}
        if known:
            values |= {"known": self.table, "known_psf": self.fitted_psf,
                       "known_background": self.background}
        else:
            values["background"] = self.new_name("bg", ".fits")
            gives["background"] = values["background"]
            if self.picks["secondary"]:
                values["secondary"] = self._write_picks("secondary")
        if saturation is not None:
            # XStarFinder goes on with the image whose saturated stars were repaired
            values["repaired"] = gives["image"] = self.new_name("repaired", ".fits")
        return self._step("psf_extract", values, gives)

    def _extract_regions(self, psf_size, regions, saturation, known, options) -> Step:
        out = self.new_name("svpsf", ".fits")
        values = {"image": self.image, "psf_size": psf_size, "nx": regions[0],
                  "ny": regions[1], "output": out, "satur_lev": saturation}
        values |= {k: v for k, v in options.items() if k in ("back_box",)}
        if known:
            values |= {"stars": self.table, "known_psf": self.fitted_psf,
                       "background": self.background}
        elif self.picks["psf"]:
            values["stars"] = self._write_picks("psf")
        return self._step("svpsf_extract", values, {"psf": out})

    def _one_psf(self) -> Path:
        if self.psf is None:
            raise NotYet(N_("there is no PSF yet"),
                         N_("extract it from the image, or load one"))
        if self.varies:
            raise NotYet(N_("this is for one PSF, and there is one for each region"),
                         N_("extract the PSF with 1 x 1 regions"))
        return self.psf

    def smooth_line(self, radius: int | None = None) -> Step:
        psf, out = self._one_psf(), self.new_name("psf", ".fits")
        return self._step("halo_smooth", {"psf": psf, "output": out, "radius": radius,
                                          "normalize": True}, {"psf": out})

    def support_line(self, radius: float | None = None,
                     threshold: float | None = None) -> Step:
        psf, out = self._one_psf(), self.new_name("psf", ".fits")
        if radius is None and threshold is None:
            raise NotYet(N_("the support has no limit"),
                         N_("give a radius, a threshold or both"))
        return self._step("image_support", {"psf": psf, "output": out, "radius": radius,
                                            "threshold": threshold, "normalize": True},
                          {"psf": out})

    def load_psf_line(self, path) -> Step | None:
        """A PSF from a file, brought to a total of 1 as XStarFinder does; None when it needs
        nothing (its total is 1, or it is a stack), and it is taken as it is."""
        path = Path(path).absolute()
        if not is_stack(path):
            total = float(np.sum(read_plane(path), dtype=float))
            if abs(total - 1) > 1e-4:
                out = self.new_name("psf", ".fits")
                return self._step("image_support", {"psf": path, "output": out,
                                                    "normalize": True}, {"psf": out})
        self.psf = path
        return None

    def search_line(self, **options) -> Step:
        """Astrometry and photometry: the stars, with their image and the residual."""
        if self.psf is None:
            raise NotYet(N_("there is no PSF yet"),
                         N_("extract it from the image, or load one"))
        table = self.new_name("sf", ".ecsv")
        gives = {"table": table, "stars": self.new_name("stars", ".fits"),
                 "residual": self.new_name("residual", ".fits"),
                 "background": self.new_name("bg", ".fits")}
        values = {"image": self.image, "psf": self.psf, "output": table, "noise": self.noise,
                  "stars_image": gives["stars"], "residual": gives["residual"],
                  "background_out": gives["background"], **options}
        return self._step("starfinder", values, gives)

    def match_line(self) -> Step:
        """List 2 brought onto this image's frame from the reference stars."""
        self._two_lists()
        if len(self.picks["reference"]) < 2:
            raise NotYet(N_("the frames need two reference stars or more"),
                         N_("click on stars of this image that are in both lists"))
        out = self.new_name("matched", ".ecsv")
        return self._step("match_coord", {"list1": self.table, "list2": self.other,
                                          "refstars": self._write_picks("reference"),
                                          "output": out}, {"matched": out})

    def compare_line(self, max_distance: float = 1.0) -> Step:
        self._two_lists()
        out = self.new_name("pairs", ".ecsv")
        return self._step("compare_lists", {"list1": self.table,
                                            "list2": self.matched or self.other,
                                            "output": out, "max_distance": max_distance},
                          {"pairs": out})

    def _two_lists(self) -> None:
        if self.table is None:
            raise NotYet(N_("the stars of this image are not known yet"),
                         N_("find them first (Astrometry and photometry)"))
        if self.other is None:
            raise NotYet(N_("there is no second list"),
                         N_("load the stars of the other image"))

    def _step(self, task: str, values: dict, gives: dict[str, Path]) -> Step:
        from .. import replay
        from ..registry import get_class

        self.folder.mkdir(parents=True, exist_ok=True)
        shown = {k: _from_here(v) if isinstance(v, Path) else v for k, v in values.items()
                 if v is not None}
        return Step(task, replay.command(task, get_class(task).Params, shown), gives)

    # ------------------------------------------------------------- the results

    def took(self, step: Step) -> str:
        """The step's files into the session, once its command has worked -> the layer worth
        showing."""
        for path in step.gives.values():
            if not path.is_file():
                raise FileNotFoundError(f"{step.name} did not write {path.name}")
        if step.name == "starfinder":
            self.fitted_psf = self.psf
            self.pairs = self.matched = None        # they were of the stars before
        for name, path in step.gives.items():
            setattr(self, name, path)
        if step.name == "replace_pix":
            self.noise = None                       # the noise was the other image's
        self.history.append(step.line)
        return {"psf_extract": "psf", "svpsf_extract": "psf", "halo_smooth": "psf",
                "image_support": "psf"}.get(step.name, "image")

    def set_other(self, path) -> int:
        """List 2: another image's stars. How many it has."""
        from .. import catalog

        path = Path(path).absolute()
        table = catalog.read(path)
        catalog.coordinates(table, path)            # said now, not at the comparison
        self.other, self.matched, self.pairs = path, None, None
        return len(table)

    def has(self, layer: str) -> bool:
        return {"image": True, "psf": self.psf is not None,
                "background": self.background is not None, "stars": self.stars is not None,
                "field": self.stars is not None and self.background is not None,
                "residual": self.residual is not None}[layer]

    def data(self, layer: str) -> np.ndarray:
        """A layer's pixels. The synthetic field is the stars and the background; the PSFs of
        the regions are side by side, as the regions are."""
        if layer == "field":
            return read_plane(self.stars) + read_plane(self.background)
        path = getattr(self, layer)
        if layer == "psf" and is_stack(path):
            return tiled(path)
        return read_plane(path)

    def sources(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """x, y (1-based) and flux of the stars found."""
        if self.table is None:
            empty = np.zeros(0)
            return empty, empty, empty
        from .. import catalog

        t = catalog.read(self.table)
        return tuple(np.asarray(t[name], float) for name in ("x", "y", "flux"))

    def summary(self) -> dict:
        """The PSF's FWHM and the number of stars, for the window to say."""
        from astropy.io import fits

        out: dict = {"stars": len(self.sources()[0]) if self.table else None, "fwhm": None}
        if self.psf is not None:
            out["fwhm"] = fits.getheader(self.psf).get("PSFFWHM")
            if out["fwhm"] is None and not self.varies:
                from . import arrays

                out["fwhm"] = float(arrays.fwhm(read_plane(self.psf), mag=3, cubic=True))
        return out

    def diagram(self, zero1: float = 0.0, zero2: float = 0.0):
        """XCompare_Lists' colour-magnitude diagram: Mag1 - Mag2 across, Mag1 up the side, for
        the stars of both lists with a positive flux -> a core.graph.Graph. The bright stars
        are at the top, where IDL's plot has them at the foot."""
        from .. import catalog
        from ..graph import Graph

        if self.pairs is None:
            raise NotYet(N_("the two lists are not compared yet"),
                         N_("find the common stars first"))
        t = catalog.read(self.pairs)
        if "flux1" not in t.colnames:
            raise NotYet(N_("the second list has no fluxes"),
                         N_("give one with a flux column"))
        f1, f2 = np.asarray(t["flux1"], float), np.asarray(t["flux2"], float)
        good = (f1 > 0) & (f2 > 0)
        if not good.any():
            raise NotYet(N_("no star has a flux in both lists"),
                         N_("give a larger distance, or match the frames first"))
        mag1 = zero1 - 2.5 * np.log10(f1[good])
        colour = mag1 - (zero2 - 2.5 * np.log10(f2[good]))
        graph = Graph([f"{self.stem} and {self.other.stem}: {int(good.sum())} stars"],
                      xlabel="mag1 - mag2", ylabel="mag1")
        for a, b in zip(colour, mag1, strict=True):
            graph.mark(float(a), float(b), "point")
        px, py = (max(0.05 * float(np.ptp(v)), 0.1) for v in (colour, mag1))
        graph.window = (float(colour.min()) - px, float(colour.max()) + px,
                        float(mag1.max()) + py, float(mag1.min()) - py)
        return graph

    # ------------------------------------------------------------- to be kept

    def state(self) -> dict:
        """Everything, as plain values, for harwood gui's session."""
        out = {k: (str(v) if isinstance(v, Path) else v) for k, v in self.__dict__.items()
               if not k.startswith("_")}
        out["picks"] = {k: list(v) for k, v in self.picks.items()}
        out["history"] = list(self.history)
        return out

    @classmethod
    def back(cls, state: dict) -> tuple[Session, list[str]]:
        """The session kept, and the names of what is not on the disk any more."""
        paths = {"image", "folder", "original", "psf", "noise", "table", "background", "stars",
                 "residual", "fitted_psf", "other", "matched", "pairs"}
        values, gone = {}, []
        for name, value in state.items():
            if name in paths and value is not None:
                value = Path(value)
                if name != "folder" and not value.exists():
                    gone.append(value.name)
                    if name not in ("image", "original"):
                        value = None
            values[name] = value
        return cls(**values), gone


def _from_here(path: Path) -> Path:
    """A path as one would type it: relative when it is in the folder harwood is in."""
    try:
        return path.relative_to(Path.cwd())
    except ValueError:
        return path


def read_image(path):
    """The image, its header and its bad pixels: those the DQ flags and those that are not
    finite (their values replaced by replace_pix, which StarFinder needs)."""
    from .. import mef
    from . import arrays

    data, header, _, quality = mef.load(str(path))
    data = np.asarray(data, np.float32)
    bad = np.asarray(quality != 0) | ~np.isfinite(data)
    if (~np.isfinite(data)).any():
        yb, xb = np.nonzero(~np.isfinite(data))
        work = np.where(np.isfinite(data), data, np.float32(0))
        data = arrays.replace_pix(work, xb, yb)
    return data, header, bad


def read_plane(path) -> np.ndarray:
    """The first image of a file, as it is on the disk."""
    from .. import mef

    return np.asarray(mef.load(str(path))[0], np.float32)


def is_stack(path) -> bool:
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        return "REGIONS" in hdul


def tiled(path) -> np.ndarray:
    """svpsf_extract's PSFs side by side, each where its region is, each to its own peak."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        stack, t = np.asarray(hdul[0].data, np.float32), hdul["REGIONS"].data
        nx, ny = np.unique(t["x1"]).size, np.unique(t["y1"]).size
    size = stack.shape[-1]
    peaks = stack.max(axis=(1, 2), keepdims=True)
    tiles = (stack / np.where(peaks > 0, peaks, 1)).reshape(ny, nx, size, size)
    return tiles.transpose(0, 2, 1, 3).reshape(ny * size, nx * size)
