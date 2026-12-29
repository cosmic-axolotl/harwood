"""objmasks: the objects of an image found and masked, and its sky."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "sky": "What is an object depends on what the sky is there and on how much it varies. "
           "Both are measured in blocks, from the peak of the histogram, so that the stars do "
           "not pull them.",
    "detect": "Averaging a pixel with its neighbours lowers the noise and not the light of a "
              "faint extended object, so it is compared with the sky after the convolution. "
              "Pixels that touch are one object.",
    "grow": "The light of a star goes on beyond the last pixel above the threshold: the rings "
            "take the wings, which spoil a sky or a flat as the core does.",
    "write": "The mask has the image's size: 0 is sky, and 11 and above are objects.",
}


class ObjmasksParams(TaskParams):
    images: str = Field(..., description="Images, or files with several extensions.",
                        json_schema_extra={"positional": True})
    objmasks: str = Field("", description="A mask to make for each: .pl is added if the name "
                                          "has no extension; .fits makes an image. Empty: "
                                          "only "
                                          "the report and the maps.",
                          json_schema_extra={"positional": True})
    omtype: Literal["boolean", "numbers", "colors", "all"] = Field(
        "numbers", description="Values of the mask. numbers: 1-10 bad, 11 and up a number "
                               "for each object. boolean: 1. colors: 1 bad, 2-9 objects. all: "
                               "numbers, with bit 24 for edges and 26 for dark objects.")
    skys: str = Field("", description="The sky: a number, a map that exists, or the name of "
                                      "one to write.")
    sigmas: str = Field("", description="The sigma of the sky, likewise.")
    masks: str = Field("!BPM", description="Bad pixel masks: one, one for each image, or "
                                           "!KEYWORD. An image's own DQ counts too.")
    extnames: str = Field("", description="Which extensions of a file with several, by name: "
                                          "'im1,im[3-5]'. Empty: all.")
    blkstep: int = Field(1, ge=1, description="Measure the sky on one line in so many.")
    blksize: int = Field(-10, description="Blocks for the sky: pixels of each, or, negative, "
                                          "how many across the shorter side.")
    blknsubblks: int = Field(2, ge=1, description="Pieces a block is measured in, along each "
                                                  "axis.")
    convolve: str = Field("block 3 3", description="What to average before detecting: 'block "
                                                   "3 "
                                                   "3', 'bilinear 5 5', 'gauss 7 7 1.5 1.5', "
                                                   "'1 2 1, 2 3 2, 1 2 1', @file, or ''.")
    hsigma: float = Field(3.0, ge=0.1, description="An object is above the sky by this many "
                                                   "sigma.")
    lsigma: float = Field(10.0, ge=0.1, description="With --ldetect, below it by this many.")
    hdetect: bool = Field(True, description="Look for objects above the sky.")
    ldetect: bool = Field(False, description="Look for objects below the sky.")
    neighbors: Literal["8", "4"] = Field("8", description="Pixels touch by a corner too (8), "
                                                          "or only by a side (4).")
    minpix: int = Field(6, ge=1, description="Fewer pixels than this are not an object.")
    sigavg: float = Field(4.0, ge=0, description="An object has this significance as a whole, "
                                                 "or --sigmax at its peak.")
    sigmax: float = Field(4.0, ge=0, description="Sigma of the peak above the sky; see "
                                                 "--sigavg.")
    ngrow: int = Field(2, ge=0, description="Rings of pixels to add around each object, at "
                                            "most.")
    agrow: float = Field(2.0, ge=0, description="No more rings once its area is this many "
                                                "times "
                                                "what was detected.")
    bpval: int | None = Field(None, description="Value of the bad pixels in the mask. Left "
                                                "out, "
                                                "their own, up to 10.")
    updatesky: bool = Field(True, description="Measure the maps to write a second time, from "
                                              "the sky the first gave.")
    skytype: Literal["block", "fit"] = Field("block", description="The sky in blocks, or only "
                                                                  "the plane that comes "
                                                                  "first.")
    fitstep: float = Field(100.0, ge=1, description="The plane is fitted to one line in so "
                                                    "many.")
    fitblk1d: int = Field(10, ge=1, description="Pixels averaged along those lines.")
    fithclip: float = Field(2.0, gt=0, description="Sigma above the plane to leave out.")
    fitlclip: float = Field(3.0, gt=0, description="Sigma below the plane to leave out.")
    fitxorder: int = Field(2, ge=1, description="Order along x: 1 a constant, 2 a plane.")
    fityorder: int = Field(2, ge=1, description="Order along y.")
    exps: str = Field("", description="Exposure maps: a pixel's sigma is the sky's over the "
                                      "root of its exposure.")
    record: bool = Field(False, description="Write the mask's name in the image's header, as "
                                            "OBJMASK. IRAF always does.")
    verbose: bool = Field(True, description="Say what was done.")


#: DQ reasons that make a pixel useless here. A saturated star is a star.
def _useless():
    from ..core import dq

    return ~(dq.NON_LINEAR | dq.SATURATED | dq.OVERLAP) & 0xFFFF


def _list(text: str, count: int, what: str, many: bool = True) -> list[str]:
    """One name for each image; a single one goes to all, where that makes sense."""
    from ..core import images

    names = [piece for item in images.split_list(text) for piece in
             (_lines(item[1:]) if item.startswith("@") else [item])] if text.strip() else [""]
    if len(names) == 1 and (many or not names[0]):
        names = names * count
    if len(names) != count:
        advice.fail(f"{count} image(s) and {len(names)} {what}",
                    "give as many as there are images")
    return names


def _lines(name: str) -> list[str]:
    try:
        text = Path(name).read_text(encoding="utf-8")
    except OSError as error:
        advice.fail(f"Cannot open file ({name}): {error.strerror}", "check the list's name")
    return [line.strip() for line in text.splitlines() if line.strip()]


def _extensions(spec, extnames: str) -> list[str]:
    """The names of a file's images when it holds several, each an image on its own: not
    harwood's or IRAF's planes of a single one."""
    from fnmatch import fnmatchcase

    from ..core import images

    if spec.extension is not None or spec.section or not images.is_fits_name(spec.path):
        return []
    from astropy.io import fits

    with fits.open(spec.path, memmap=False) as hdul:
        held = [(hdu.name, i) for i, hdu in enumerate(hdul)
                if hdu.is_image and hdu.header.get("NAXIS", 0) == 2]
    names = [name or str(i) for name, i in held]
    planes = {"VAR", "DQ", "ERR", "UNCERT", "MASK", "SIGMA", "PL", "NOISEMAP"}
    if len(held) < 2 or any(name.upper() in planes for name in names):
        return []
    if len(set(names)) < len(names):
        names = [str(i) for _, i in held]
    wanted = [p.strip() for p in extnames.split(",") if p.strip()]
    if wanted:
        names = [n for n in names if any(fnmatchcase(n.lower(), p.lower()) for p in wanted)]
        if not names:
            advice.fail(f"no extension of {spec.path} is called {extnames}",
                        "see their names with imextensions")
    return names


@register
class Objmasks(Task[ObjmasksParams]):
    """IRAF's objmasks, from noao/nproto/ace: the masks and the maps are IRAF 2.18's, pixel for
    pixel, but for the mistakes of its own that the page names. Of the hidden objmasks1 it has
    all that is not for splitting objects and for catalogues."""

    name = "objmasks"
    package = "nproto"
    description = "Find the objects of images, and make masks of them and maps of the sky."
    Params = ObjmasksParams

    def plan(self, params: ObjmasksParams) -> list[Step]:
        size = f"{-params.blksize} blocks across" if params.blksize < 0 \
            else f"blocks of {params.blksize} pixels"
        steps = [Step("sky", size if params.skytype == "block" else "a plane",
                      why=WHY["sky"]),
                 Step("detect", f"{params.hsigma:g} sigma above" * params.hdetect
                      + " and " * (params.hdetect and params.ldetect)
                      + f"{params.lsigma:g} sigma below" * params.ldetect
                      + f", after {params.convolve or 'no convolution'}", why=WHY["detect"])]
        if params.ngrow:
            steps.append(Step("grow", f"{params.ngrow} rings, up to {params.agrow:g} times "
                                      f"the "
                                      "area", why=WHY["grow"]))
        if params.objmasks:
            steps.append(Step("write", f"{params.objmasks}: {params.omtype}",
                              why=WHY["write"]))
        return steps

    # -------------------------------------------------------------- one image

    def _map(self, name: str, ext: str, header, shape, every: int = 5):
        """map_open: (the map as large as the image, how it is called), or (None, '') when it
        is to be written."""
        import numpy as np

        from ..core import images, iraffmt, objmasks

        name = name.strip()
        if name.startswith("!"):
            keyword, name = name[1:], str(header.get(name[1:], "")).strip()
            if not name:
                advice.fail(f"no keyword {keyword} in the image", "give a number or a map")
        if not name:
            return None, ""
        spec = images.parse(name)
        if not spec.path.exists() and spec.path.suffix == "":
            spec = images.ImageSpec(spec.path.with_name(spec.path.name + ".fits"),
                                    spec.extension, spec.section)
        if not spec.path.exists():
            value = iraffmt.ctod(name) if _is_number(name) else None
            if value is None:
                return None, ""
            return np.full(shape, value, np.float32), f"constant input @: {iraffmt.g(value)}"
        if ext and spec.extension is None:
            spec = images.ImageSpec(spec.path, ext, spec.section)
        pixels, above = images.read(spec)
        if pixels.ndim != 2:
            advice.fail(f"{spec} is not a 2-D image", "give a map this task wrote, or a "
                                                      "number")
        # The image's pixels to the physical ones, and those to the map's.
        scale, shift = [], []
        for axis in (1, 2):
            im, iv = (float(header.get(k, d)) for k, d in ((f"LTM{axis}_{axis}", 1.0),
                                                           (f"LTV{axis}", 0.0)))
            mm, mv = (float(above.get(k, d)) for k, d in ((f"LTM{axis}_{axis}", 1.0),
                                                          (f"LTV{axis}", 0.0)))
            scale.append(mm / im)
            shift.append(mv - mm * iv / im)
        return (objmasks.block_map(np.asarray(pixels, np.float32), scale, shift, shape,
                                   every),
                f"input @: {name}")

    def _bad(self, name: str, ext: str, header, quality, shape):
        import numpy as np

        from ..core import images, pixmask

        text, invert = pixmask.resolve(name, header)
        bad = None
        if text:
            path = images.parse(text) if not text.startswith("[") else None
            if ext and path is not None and path.extension is None and _extensions(path, ""):
                pixels, above = images.read(images.ImageSpec(path.path, ext))
                pixels = (pixels <= 0) if invert else np.maximum(pixels, 0)
                bad = pixmask.match(pixels.astype(np.int32), above, header, shape)
            elif path is not None and path.extension is not None:
                pixels, above = images.read(path)
                pixels = (pixels <= 0) if invert else np.maximum(pixels, 0)
                bad = pixmask.match(pixels.astype(np.int32), above, header, shape)
            else:
                bad = pixmask.read(name, header, shape)
        flagged = (np.asarray(quality) & _useless()) != 0
        if flagged.any():
            bad = np.where(flagged, np.maximum(1, 0 if bad is None else bad),
                           0 if bad is None else bad)
        return bad

    def _one(self, params, spec, ext, names, settings, target: str):
        """(what was made, the image's header, the notes)."""
        import numpy as np

        from ..core import mef, objmasks, pixmask

        data, header, _, quality = mef.load(spec)
        if data.ndim != 2:
            advice.fail(f"{spec} is not a 2-D image", "name a plane of it: cube.fits[*,*,1]")
        mask, skyname, signame, expname = names
        maps, sources, wanted = [], [], []
        for name in (skyname, signame):
            pixels, source = self._map(name, ext, header, data.shape)
            maps.append(pixels)
            sources.append(source)
            wanted.append(name if pixels is None else "")
        exposure, _ = self._map(expname, ext, header, data.shape, every=1)
        if expname and exposure is None:
            advice.fail(f"Can't open map ({expname})", "give an exposure map or a number")
        made = objmasks.make(
            np.asarray(data, np.float32), self._bad(mask, ext, header, quality, data.shape),
            settings, params.omtype, *maps, exposure, tuple(wanted), tuple(sources), target)
        if (text := pixmask.resolve(mask, header)[0]):
            made.said.insert(0, f"  Bad pixel mask: {text}")
        made.said.insert(0, f"  Image: {spec} - {str(header.get('OBJECT', '')).strip()}")
        return made, header

    # ------------------------------------------------------------ the outputs

    def _map_header(self, header, blocks, spec):
        """The image's header for a map of blocks: skb_wmap."""
        from ..core import provenance

        out = header.copy()
        for key in ("BPM", "DATASEC", "TRIMSEC", "BSCALE", "BZERO", "BLANK", "EXTNAME",
                    "EXTVER", "DATAMIN", "DATAMAX"):
            out.remove(key, ignore_missing=True)
        if blocks is not None:
            (scales, shifts) = blocks.scale
            for axis, a, b in zip((1, 2), scales, shifts, strict=True):
                m = float(out.get(f"LTM{axis}_{axis}", 1.0))
                v = float(out.get(f"LTV{axis}", 0.0))
                out[f"LTM{axis}_{axis}"], out[f"LTV{axis}"] = m * a, v * a + b
                if f"CRPIX{axis}" in out:
                    out[f"CRPIX{axis}"] = float(out[f"CRPIX{axis}"]) * a + b
                for i in (1, 2):
                    if f"CD{i}_{axis}" in out:
                        out[f"CD{i}_{axis}"] = float(out[f"CD{i}_{axis}"]) / a
                if f"CDELT{axis}" in out:
                    out[f"CDELT{axis}"] = float(out[f"CDELT{axis}"]) / a
        out["OBJECT"] = f"Sky for {spec}"
        provenance.stamp_header(out, [f"objmasks: the sky of {spec}"])
        return out

    def _write(self, path: Path, planes: list, dtype) -> Path:
        """[(pixels, header, extension's name)] as a FITS file."""
        import numpy as np
        from astropy.io import fits

        path.parent.mkdir(parents=True, exist_ok=True)
        if len(planes) == 1 and not planes[0][2]:
            hdus = [fits.PrimaryHDU(np.asarray(planes[0][0], dtype), planes[0][1])]
        else:
            hdus = [fits.PrimaryHDU()]
            for pixels, header, name in planes:
                hdu = fits.ImageHDU(np.asarray(pixels, dtype), header)
                if not name.isdigit():
                    hdu.name = name
                hdus.append(hdu)
        fits.HDUList(hdus).writeto(path, overwrite=True, output_verify="silentfix")
        return path

    def _mask_path(self, name: str, several: bool, source: Path) -> Path:
        from ..core import images

        path = Path(name)
        if several and path.suffix == ".pl":
            advice.fail(f"{name}: a pixel list holds one mask, and {source} has several "
                        f"images",
                        "give a name that ends in .fits")
        if not images.is_fits_name(path) and path.suffix != ".pl":
            path = path.with_name(path.name + (".fits" if several else ".pl"))
        return path

    def execute(self, params: ObjmasksParams) -> TaskResult:
        from ..core import images, objmasks, plio, provenance

        if not (params.hdetect or params.ldetect):
            advice.fail("neither --hdetect nor --ldetect: nothing to look for",
                        "leave --hdetect on, or add --ldetect")
        if params.blksize == 0:
            advice.fail("--blksize 0 is no size", "-10 is ten blocks across; 200 is 200 "
                                                  "pixels")
        shared = objmasks.Settings.__dataclass_fields__
        settings = objmasks.Settings(**{k: getattr(params, k) for k in shared
                                        if k != "neighbors"}, neighbors=int(params.neighbors))
        objmasks.kernel(settings.convolve)
        specs = images.expand([params.images])
        n = len(specs)
        masks = _list(params.objmasks, n, "object masks", many=n == 1)
        rows = zip(specs, masks, _list(params.masks, n, "bad pixel masks"),
                   _list(params.skys, n, "sky maps"), _list(params.sigmas, n, "sigma maps"),
                   _list(params.exps, n, "exposure maps"), strict=True)
        for names, what in ((params.skys, "skys"), (params.sigmas, "sigmas")):
            one = _list(names, n, what)
            if n > 1 and len(set(one)) < n and one[0] and not _is_number(one[0]) \
                    and not _fits(one[0]).exists() and not one[0].startswith("!"):
                advice.fail(f"--{what} {one[0]} would be written once for each image",
                            "give as many names as there are images")
        outputs, notes, text, table = [], [], [], []
        for spec, target, *names in rows:
            extensions = _extensions(spec, params.extnames)
            path = self._mask_path(target, bool(extensions), spec.path) if target else None
            if path is not None and path.resolve() == Path(spec.path).resolve():
                advice.fail(f"the mask would be written over {spec.path}",
                            "give the mask another name")
            planes, skies, sigs = [], [], []
            for ext in extensions or [""]:
                one = images.ImageSpec(spec.path, int(ext) if ext.isdigit() else ext) if ext \
                    else spec
                label = f"{path}[{ext}]" if path and ext else str(path or "")
                made, header = self._one(params, one, ext, names, settings, label)
                notes += made.notes
                text += made.said
                covered = float((made.mask > 0).mean())
                table.append({"image": str(one), "objects": made.objects,
                              "masked": round(100 * covered, 2)})
                if covered > 0.9:
                    notes.append(advice.warn(
                        f"{100 * covered:.0f}% of {one} is masked: the sky was not found, or "
                        "its sigma is too small", "look at the maps (--skys, --sigmas), and "
                                                  "try "
                                                  "larger blocks: --blksize -3"))
                for held, pixels in ((skies, made.sky), (sigs, made.sigma)):
                    if pixels is not None:
                        held.append((pixels, self._map_header(header, made.blocks, one), ext))
                head = header.copy()
                for key in ("BSCALE", "BZERO", "BLANK", "DATASEC", "TRIMSEC", "EXTNAME",
                            "EXTVER", "DATAMIN", "DATAMAX"):
                    head.remove(key, ignore_missing=True)
                provenance.stamp_header(head, [f"objmasks: {one}, {made.objects} objects"])
                planes.append((made.mask, head, ext))
            if path is not None:
                if path.suffix == ".pl":
                    path.parent.mkdir(parents=True, exist_ok=True)
                    outputs.append(plio.write(path, planes[0][0], header=planes[0][1]))
                else:
                    outputs.append(self._write(path, planes, "int32"))
                if params.record:
                    for ext in extensions or [spec.extension]:
                        images.set_keywords(images.ImageSpec(
                            spec.path, int(ext) if isinstance(ext, str) and ext.isdigit()
                            else ext or None),
                            {"OBJMASK": f"{path}[{ext}]" if extensions else str(path)})
            for held, name in ((skies, names[1]), (sigs, names[2])):
                if held:
                    outputs.append(self._write(_fits(name), held, "float32"))
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=notes,
                          data={"text": text, "rows": table} if params.verbose
                          else {"rows": table},
                          history=[f"objmasks: {r['image']}, {r['objects']} objects"
                                   for r in table])


def _is_number(text: str) -> bool:
    import re

    return re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?", text.strip()) is not None


def _fits(name: str) -> Path:
    from ..core import images

    path = Path(name)
    return path if images.is_fits_name(path) else path.with_name(path.name + ".fits")
