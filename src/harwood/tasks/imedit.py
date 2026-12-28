"""imedit: the pixels of an image changed by hand, and those of its mask.

``imedit``   replace regions of an image at the cursor, or from a file (images.tv in IRAF)
``bpmedit``  the same keys on the bad pixel mask an image names
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field, uncertainty_field

WHY = {
    "edit": "Each key replaces a region: b by a surface fitted to the ring around it, c, l "
            "and f by a line drawn across its narrow side, e by a constant. The numbers are "
            "invented: they make a frame easier to look at or to fit, and carry no "
            "information about the sky.",
    "search": "The region is moved onto the brightest pixel within the search radius, so the "
              "cursor only has to land near a cosmic ray. A negative radius looks for the "
              "faintest, and 0 leaves the region where it was put.",
    "noise": "With no sigma, the residuals of the background around it are drawn at random "
             "and added, so that the patch has the grain of its surroundings; its noise is "
             "not a measurement either.",
    "write": "Only an image that was changed is written. The pixels keep their type, and the "
             "ones that were changed are flagged in the DQ, so that photometry can leave them "
             "out.",
    "mask": "The mask is the one the image's keyword names. Its values are the user's: zero "
            "is a good pixel, and anything else is a bad one.",
    "overwrite": "The image points to its mask by name, so the edited mask takes the old "
                 "one's place. The old one is kept in this run's directory.",
}


class _EditParams(TaskParams):
    cursor: str = Field(
        "", description="Keys from a file instead of the window: 'x y 1 key' per line, or x y "
                        "alone for --default. A log of an earlier run is one.")
    logfile: str = Field(
        "", description="Add the keys that changed the image to this file, to be repeated "
                        "with --cursor.")
    aperture: Literal["circular", "square"] = Field(
        "circular", description="Shape of the region the one-position keys mark.")
    radius: float = Field(2.0, ge=0, description="Its radius, or half its side, in pixels; 0 "
                                                 "is one pixel.")
    value: float = Field(0.0, description="What d, e, v, =, < and > put in the image.")
    minvalue: float | None = Field(
        None, description="Leave pixels below this alone. Empty is no limit.")
    maxvalue: float | None = Field(
        None, description="Leave pixels above this alone. Empty is no limit.")


class ImeditParams(_EditParams):
    input: list[str] = Field(..., description="Images to edit. Lists, globs and sections "
                                              "expand.",
                             json_schema_extra={"positional": True})
    output: str = Field(
        "", description="Where to write: a name for one image, a,b,c or @list one per image, "
                        "%old%new%, a directory (ending in /) or a prefix. Left out, this "
                        "run's own directory. IRAF then writes over the input; name the input "
                        "to do the same.")
    search: float = Field(
        2.0, description="Move the region to the brightest pixel this near; the faintest if "
                         "negative; 0 leaves it where it is.")
    buffer: float = Field(1.0, ge=0, description="Gap between the region and its background, "
                                                 "in pixels.")
    width: float = Field(2.0, ge=1, description="Width of the background around it, in "
                                                "pixels.")
    xorder: int = Field(2, ge=0, description="Terms in x of the background surface; 0, in x "
                                             "or y, is the median.")
    yorder: int = Field(2, ge=0, description="Terms in y of the background surface.")
    sigma: float | None = Field(
        None, description="Sigma of the noise added to what is replaced; 0 for none. Empty is "
                          "IRAF's INDEF: residuals of the background, picked at random.")
    angh: float = Field(-33.0, description="Horizontal angle of the surface plots, degrees.")
    angv: float = Field(25.0, description="Vertical angle of the surface plots, degrees.")
    autodisplay: bool = Field(True, description="Redraw the image after each change; r "
                                                "redraws it otherwise.")
    autosurface: bool = Field(False, description="Draw the surface before and after each "
                                                 "change.")
    default: str = Field("b", min_length=1, max_length=1,
                         description="Key for the lines of --cursor that have none.")
    fixpix: bool = Field(False, description="--cursor is a list of regions, 'x1 x2 y1 y2', to "
                                            "interpolate across their narrow side.")
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


class _Cursor:
    """The events of a cursor file. Each image gets the whole file, or goes on from where q
    ended the one before."""

    def __init__(self, params, default: str = "b", fixpix: bool = False):
        from ..core import imedit

        self.at, self.events = 0, None
        if not params.cursor:
            return
        if not Path(params.cursor).is_file():
            advice.fail(f"cursor file '{params.cursor}' does not exist",
                        "write 'x y 1 key' lines in it, or leave --cursor out for the window",
                        FileNotFoundError)
        self.events = (imedit.read_regions(params.cursor) if fixpix
                       else imedit.read_cursor(params.cursor, default))

    def drive(self, session) -> None:
        if self.at >= len(self.events):
            self.at = 0
        while self.at < len(self.events) and not session.done:
            session.feed(self.events[self.at])
            self.at += 1


def _plane(stored):
    """What the cursor sees: the first plane of a cube, a spectrum as one line."""
    if stored.ndim == 1:
        return stored.reshape(1, -1)
    return stored.reshape((-1, *stored.shape[-2:]))[0]


def _storage(pixtype: str):
    from ..core import images

    return lambda values: images.as_type(values, pixtype)


@register
class Imedit(Task[ImeditParams]):
    """IRAF's imedit, from pkg/images/tv/imedit: regions of an image replaced by the
    background around them, by interpolation, by a constant or by another region, and
    statistics and surfaces to look at them. The same pixels as IRAF 2.18's, its random
    noise included.
    """

    name = "imedit"
    package = "tv"
    description = "Edit the pixels of an image at the cursor."
    Params = ImeditParams

    def plan(self, params: ImeditParams) -> list[Step]:
        steps = [Step("edit", ", ".join(params.input), why=WHY["edit"])]
        if params.search:
            steps.append(Step("search", f"{params.search:g} pixels", why=WHY["search"]))
        if params.sigma is None or params.sigma > 0:
            steps.append(Step("noise", "from the background" if params.sigma is None
                              else f"sigma {params.sigma:g}", why=WHY["noise"]))
        return [*steps, Step("write", params.output or "this run's directory",
                             why=WHY["write"])]

    def execute(self, params: ImeditParams) -> TaskResult:
        from ..core import images, imedit

        specs = images.expand(params.input)
        if not specs:
            advice.fail(f"'{' '.join(params.input)}' matches no image",
                        "check the name, or run `harwood sections` on the template",
                        FileNotFoundError)
        from .crutil import _named

        named = _named(params.output, specs)
        cursor = _Cursor(params, params.default, params.fixpix)
        out = _Written(params)
        session = None
        for spec in specs:
            target = named.get(str(spec.path))
            while True:
                image = _Image(spec, params, target)
                if session is None:
                    session = imedit.Session(image.plane, str(spec), str(image.target or ""),
                                             imedit.settings_from(params),
                                             _storage(image.pixtype))
                else:
                    session.store = _storage(image.pixtype)
                    session.begin(image.plane, str(spec), str(image.target or ""))
                session.exists = lambda name: _with_suffix(name).exists()
                session.write = lambda name, image=image: out.add(image, name)
                if cursor.events is not None:
                    cursor.drive(session)
                else:
                    _in_window(session, image.header, image.quality, "imedit")
                out.finish(image, session)
                if not session.next_image:
                    break
                spec, target = images.parse(session.next_image), ""
        out.log(session, interactive=cursor.events is None)
        steps = self.plan(params)
        steps[0].measured = {"images": len(out.rows),
                             "pixels changed": sum(r["changed"] for r in out.rows)}
        data = {"rows": out.rows}
        if session.said:
            data["text"] = session.said
        return TaskResult(outputs=out.files, steps=steps, data=data, warnings=out.warnings,
                          history=[f"imedit: {sum(r['changed'] for r in out.rows)} pixels"])


def _with_suffix(name) -> Path:
    from ..core import images

    path = Path(name)
    return path if images.is_image_name(path) else path.with_name(path.name + ".fits")


class _Image:
    """An image open for editing: its pixels in the file's own type."""

    def __init__(self, spec, params, target):
        import numpy as np

        from ..core import images, mef

        self.spec = spec
        self.stored, self.header = images.read(spec, keep_axes=True)
        if spec.path.suffix == ".pl":
            self.pixtype = "int"
        else:
            self.pixtype = images.iraf_type(
                images.read_header(images.ImageSpec(spec.path, spec.extension)))
        self.stored = np.array(images.as_type(self.stored, self.pixtype))
        self.first = self.stored.copy()
        self.plane = _plane(self.stored)
        if spec.path.suffix == ".pl":
            self.var, self.quality = None, np.zeros(self.stored.shape, np.uint16)
        else:
            _, _, self.var, self.quality = mef.load(spec)
        if self.quality.shape != self.stored.shape:
            self.quality = np.zeros(self.stored.shape, np.uint16)
        self.target = target
        if target is None and params.output:
            from ..core import output
            from .crutil import _destination

            stem = images.strip_suffix(spec.path.name)
            self.target = _destination(params.output, stem, spec.path.suffix or ".fits", spec,
                                       output)

    def destination(self) -> Path:
        """The output's name; this run's directory is only made when there is one."""
        from ..core import output

        if self.target:
            return Path(self.target)
        return output.named_for(str(self.spec.path),
                                ".pl" if self.spec.path.suffix == ".pl" else ".fits")

    def save(self, name, params) -> tuple[list[Path], list]:
        import numpy as np

        from ..core import dq, imedit, mef, plio, provenance

        path = _with_suffix(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        changed = imedit.differs(self.stored, self.first)
        note = f"imedit: {int(changed.sum())} pixels changed at the cursor"
        header = self.header.copy()
        if path.suffix == ".pl":
            return [plio.write(path, self.stored, header=header)], []
        provenance.stamp_header(header, [note])
        quality = self.quality | np.where(changed & (self.quality == 0), dq.BAD_PIXEL,
                                          0).astype(dq.DTYPE)
        return mef.save(path, self.stored, header, self.var, quality, params.uncertainty,
                        params.format, keep_type=True)


class _Written:
    """What a run writes: the images, the log and what to tell about them."""

    def __init__(self, params):
        self.params = params
        self.files: list[Path] = []
        self.rows: list[dict] = []
        self.warnings: list = []

    def add(self, image: _Image, name) -> str:
        files, notes = image.save(name or image.destination(), self.params)
        self.files += [f for f in files if f not in self.files]
        self.warnings += [n for n in notes if n not in self.warnings]
        return str(files[0])

    def finish(self, image: _Image, session) -> None:
        from ..core import imedit

        changed = int(imedit.differs(image.stored, image.first).sum())
        kept = session.changes > 0 and session.save
        if session.waiting:
            self.warnings.append(advice.warn(
                f"{session.waiting} was left waiting for its second position, and did "
                "nothing.", "give the two positions, one line each, with the same key."))
        if kept:
            if session.output:
                image.target = session.output
            self.add(image, "")
        elif session.changes:
            self.warnings.append(advice.note(
                f"{image.spec}: Q threw the changes away; nothing was written.",
                "end with q to save them."))
        else:
            self.warnings.append(advice.note(
                f"{image.spec} was not changed, so nothing was written.",
                "b at a cosmic ray replaces it by the background; ? lists the keys."))
        self.rows.append({"image": str(image.spec), "changed": changed if kept else 0})

    def log(self, session, interactive: bool) -> None:
        """The log asked for; and of a session in the window, its keys as they were given."""
        from ..core import output

        if self.params.logfile:
            with open(self.params.logfile, "a", encoding="utf-8") as file:
                file.write("\n".join(session.log) + "\n")
            self.files.append(Path(self.params.logfile))
        if interactive and self.files:
            path = output.named_for(self.files[0], ".cur")
            path.write_text("\n".join(session.typed) + "\n", encoding="utf-8")
            self.files.append(path)


# ------------------------------------------------------------------ the window

def _in_window(session, header, quality, task: str, picture=None) -> None:
    """The image in the window, its keys the session's until q. With `picture`, that is what
    is shown, and what is edited is drawn over it as its DQ."""
    import numpy as np

    from ..core import display, imedit

    screen = display.get(None)
    window = getattr(screen, "window", None)
    if window is None or not hasattr(window, "wait_for_examine"):
        advice.fail(f"{task} needs the window to edit at the cursor",
                    "run it where there is a screen, or give the keys in a file with "
                    "--cursor")

    def flags():
        return (session.data != 0).astype(np.uint16)

    if picture is None:
        # Drawn with the DQ it came with; what is changed is seen in the pixels.
        screen.show(session.data, header, name=session.image,
                    quality=_plane(quality) if np.any(quality) else None)
    else:
        screen.show(picture, header, name=session.image, quality=flags())
    said = [len(session.said)]

    def draw() -> None:
        frame = window.frames.get(window.current)
        if frame is None:
            return
        if picture is None:
            frame.data = np.asarray(session.data, float)
        else:
            frame.quality = flags()
        window._redraw()

    def after(redraw: bool = False) -> None:
        for line in session.said[said[0]:]:
            window.log("  " + line)
        said[0] = len(session.said)
        if session.redraw and session.settings.autodisplay or redraw:
            draw()
            session.redraw = False
        if session.surface is not None:
            _draw_surface(window, session)
            session.surface = None
        if session.zoom is not None:
            xa, ya, xb, yb = session.zoom
            session.zoom = None
            _zoom(window, (xa + xb) / 2, (ya + yb) / 2, abs(xb - xa) + 1, abs(yb - ya) + 1)
        if session.waiting:
            window.log(f"  {session.waiting}: again, at the second position")
        if session.done:
            window.examine_done.emit()

    def key(name: str, x: float, y: float) -> bool:
        if name in "0P" or name in "123456789":
            _shift(window, name)
            return True
        session.key(name, x, y)
        after(redraw=name in "rR")
        return True

    def colon(line: str) -> str:
        session.colon(line)
        after()
        return ""

    window.key_hook, window.colon_hook, window.hook_capitals = key, colon, "QIEPR"
    window.set_task_keys(task, imedit.HELP)
    window.log(f"{task}: b replaces a spot by its background, e sets it to value, u undoes, "
               "q ends and saves -- the Keys panel has them all.")
    try:
        window.wait_for_examine()
    finally:
        window.key_hook = window.colon_hook = None
        window.hook_capitals = ""
        window.set_task_keys(None)


def _zoom(window, x: float, y: float, width: float, height: float) -> None:
    from ..core import pixels

    sx, sy = pixels.to_scene(x, y)
    window.view.setRange(xRange=(float(sx) - width / 2, float(sx) + width / 2),
                         yRange=(float(sy) - height / 2, float(sy) + height / 2), padding=0)


def _shift(window, key: str) -> None:
    """IRAF's 0 to 9 and P: the whole image, a move of 0.4 of the view as the key sits on a
    keypad, and half the zoom."""
    from ..core import pixels

    if key == "0":
        window.view.autoRange(padding=0.02)
        return
    (x1, x2), (y1, y2) = window.view.viewRange()
    x, y = pixels.from_scene((x1 + x2) / 2, (y1 + y2) / 2)
    width, height = x2 - x1, y2 - y1
    if key == "P":
        width, height = 2 * width, 2 * height
    else:
        across, up = (int(key) - 1) % 3 - 1, 1 - (int(key) - 1) // 3
        x, y = x + 0.4 * width * across, y + 0.4 * height * up
    _zoom(window, float(x), float(y), width, height)


def _draw_surface(window, session) -> None:
    """The pixels as a surface, those before the change on the left of those after it."""
    import numpy as np

    from ..core import examine

    box, before, after = session.surface
    s = session.settings
    section = f"[{box.x1}:{box.x2},{box.y1}:{box.y2}]"
    pictures = [before] if after is None else [before, after]
    low = min(float(np.min(p)) for p in pictures)
    high = max(float(np.max(p)) for p in pictures)
    window._plot(examine.Result("s", 0.0, 0.0, "", {}, {
        "kind": "surface", "title": f"surface {section}", "xlabel": "", "ylabel": "",
        "z": before.astype(float), "after": None if after is None else after.astype(float),
        "limits": (low, high), "angh": s.angh, "angv": s.angv}))


# --------------------------------------------------------------------- bpmedit

class BpmeditParams(_EditParams):
    images: list[str] = Field(..., description="Images whose masks are to be edited.",
                              json_schema_extra={"positional": True})
    bpmkey: str = Field("BPM", description="Keyword that names the mask.")
    output: str = Field(
        "", description="Write the mask here, for one image, and leave the old one alone. "
                        "Left out, the mask is written over, as in IRAF.")


@register
class Bpmedit(Task[BpmeditParams]):
    """IRAF's bpmedit: imedit's keys on the mask an image names, with the image shown and
    the mask over it. d, e and v set a rectangle, a spot and a line to :value; =, < and >
    change every pixel with a value; :minvalue and :maxvalue keep the others as they are.
    """

    name = "bpmedit"
    package = "tv"
    description = "Edit the bad pixel mask of an image at the cursor."
    Params = BpmeditParams

    def plan(self, params: BpmeditParams) -> list[Step]:
        return [Step("mask", f"{params.bpmkey} of {', '.join(params.images)}",
                     why=WHY["mask"]),
                Step("write", params.output or "over the old mask", why=WHY["overwrite"])]

    def execute(self, params: BpmeditParams) -> TaskResult:
        import shutil

        from ..core import images, imedit, output

        specs = images.expand(params.images)
        if not specs:
            advice.fail(f"'{' '.join(params.images)}' matches no image",
                        "check the name, or run `harwood sections` on the template",
                        FileNotFoundError)
        if params.output and len(specs) > 1:
            advice.fail("--output names one mask, and there are "
                        f"{len(specs)} images", "edit them one at a time, or leave it out")
        cursor = _Cursor(params)
        files, rows, warnings, session = [], [], [], None
        for spec in specs:
            header = images.read_header(spec)
            mask = _mask_of(spec, header, params.bpmkey, warnings)
            if mask is None:
                continue
            stored, mask_header, kind = _read_mask(mask)
            first = stored.copy()
            settings = imedit.settings_from(params)
            settings.search = 0.0
            if session is None:
                session = imedit.Session(_plane(stored), str(mask), params.output, settings,
                                         _storage(kind))
            else:
                session.store = _storage(kind)
                session.begin(_plane(stored), str(mask), params.output)
            if cursor.events is not None:
                cursor.drive(session)
            else:
                picture = _plane(images.read(spec)[0])
                if picture.shape != session.data.shape:
                    advice.fail(f"{mask} is {session.data.shape[1]} by "
                                f"{session.data.shape[0]} pixels, and {spec} is not",
                                "name a mask of the image's size in its keyword")
                _in_window(session, header, None, "bpmedit", picture)
            changed = int(imedit.differs(stored, first).sum())
            if session.waiting:
                warnings.append(advice.warn(
                    f"{session.waiting} was left waiting for its second position, and did "
                    "nothing.", "give the two positions, one line each, with the same key."))
            if not changed or not session.save:
                warnings.append(advice.note(f"{mask} was left as it was.",
                                            ":value 1 and then e at a bad pixel marks it."))
                rows.append({"image": str(spec), "mask": str(mask), "changed": 0})
                continue
            target = Path(params.output) if params.output else mask.path
            if not params.output:
                kept = output.directory() / mask.path.name
                shutil.copy2(mask.path, kept)
                files.append(kept)
            files.append(_write_mask(target, stored, mask_header, mask))
            rows.append({"image": str(spec), "mask": str(mask), "changed": changed})
        if session is None:
            advice.fail("none of the images has a mask to edit",
                        "make one with text2mask or mskexpr, and name it with "
                        "hedit image.fits BPM --value mask.pl --add")
        if params.logfile:
            with open(params.logfile, "a", encoding="utf-8") as file:
                file.write("\n".join(session.log) + "\n")
            files.append(Path(params.logfile))
        steps = self.plan(params)
        steps[0].measured = {"masks": len(rows),
                             "pixels changed": sum(r["changed"] for r in rows)}
        data = {"rows": rows} | ({"text": session.said} if session.said else {})
        return TaskResult(outputs=files, steps=steps, data=data, warnings=warnings,
                          history=[f"bpmedit: {sum(r['changed'] for r in rows)} pixels"])


def _mask_of(spec, header, keyword: str, warnings: list):
    """The mask an image names, beside it when it is not here; None, and a warning as
    IRAF's, when there is none."""
    import dataclasses

    from ..core import images

    name = str(header.get(keyword, "")).strip()
    if not name:
        warnings.append(advice.warn(f"No {keyword} keyword ({spec})",
                                    "name the mask with hedit, or its keyword with "
                                    "--bpmkey."))
        return None
    mask = images.parse(name)
    for path in (mask.path, _pl(mask.path), Path(spec.path).parent / mask.path,
                 _pl(Path(spec.path).parent / mask.path)):
        if path.is_file():
            return dataclasses.replace(mask, path=path)
    warnings.append(advice.warn(f"Can't access mask ({name})",
                                "check the name in the image's header."))
    return None


def _pl(path: Path) -> Path:
    return path if path.suffix else path.with_name(path.name + ".pl")


def _read_mask(mask):
    import numpy as np

    from ..core import images, plio

    if mask.path.suffix == ".pl":
        data, header = plio.read(mask.path)
        return np.array(data, np.int32), plio.fits_header(data, header), "int"
    data, header = images.read(mask, keep_axes=True)
    kind = images.iraf_type(images.read_header(mask))
    return np.array(images.as_type(data, kind)), header, kind


def _write_mask(target: Path, data, header, mask) -> Path:
    """The mask as it was kept: a .pl, or the pixels of its own extension of its file."""
    import shutil

    from astropy.io import fits

    from ..core import images, plio

    if target.suffix == ".pl" or not target.suffix:
        return plio.write(target, data, header=header)
    if mask.path.suffix == ".pl":
        header = header.copy()
        fits.PrimaryHDU(data, header).writeto(target, overwrite=True)
        return target
    if target != mask.path:
        shutil.copy2(mask.path, target)
    with fits.open(target, mode="update", memmap=False) as hdul:
        hdul[images._resolve_extension(hdul, mask.extension)].data = data
    return target
