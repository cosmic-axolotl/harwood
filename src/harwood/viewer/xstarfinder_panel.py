"""XStarFinder in a tab: the image, the PSF, the stars and their residual, by clicks.

StarFinder's window (Diolaiti et al. 2000) is a menu over its routines, with a small window
for each. Here its menus are four blocks at the side, in the order the work goes, and the
image beside them, where XStarFinder's "Select data" is a list and a key.

Nothing is computed here. Each button makes a harwood command (core.starfinder.session), the
window runs it as if it had been typed at the prompt, and the panel shows what it wrote.
"""

from __future__ import annotations

import weakref
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import pixels, render
from ..core.starfinder.session import KINDS, LAYERS, NotYet, Session
from . import _qt, keyguide, lang, theme
from .lang import N_, tr, trf
from .theme import palette as _c

HELP = [
    ("click", "choose a star, or let it go"), ("p", "PSF star at the cursor"),
    ("s", "secondary source"), ("r", "reference star"), ("d", "let go the nearest chosen"),
    ("1-6", "image, PSF, background, stars, synthetic field, residual"),
    ("m", "show or hide the stars found"), ("Z", "the whole image"),
    ("wheel", "zoom about the cursor"), ("drag", "pan"),
]

NAMES = {"image": N_("Image"), "psf": N_("PSF"), "background": N_("Background"),
         "stars": N_("Detected stars"), "field": N_("Synthetic field"),
         "residual": N_("Residual image")}
KIND_NAMES = {"psf": N_("PSF stars"), "secondary": N_("Secondary sources"),
              "reference": N_("Reference stars")}
#: How each list is marked: its shape says which it is, not only its colour.
MARKS = {"psf": ("o", "accent", 22), "secondary": ("s", "sky", 16),
         "reference": ("d", "note", 20)}
FITS = "FITS (*.fits *.fit *.fits.fz *.fits.gz);;* (*)"
LISTS = "(*.ecsv *.coo *.txt *.dat *.reg *.csv);;* (*)"


class XStarFinderPanel(QtWidgets.QWidget):
    """One image's session, and the buttons that carry it on."""

    keep_after_quit = True

    def __init__(self, session: Session, runner=None, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        self.runner = runner or (lambda line: _qt.window().run_line(line))
        self.layer = "image"
        self.stretches = {name: "log" if name == "psf" else "linear" for name in LAYERS}
        self.clicks = "psf"
        self._cursor: tuple[float, float] | None = None
        self._shown: np.ndarray | None = None
        self._found = (np.zeros(0), np.zeros(0), np.zeros(0))
        self._size_typed = False
        self.fields: dict[str, QtWidgets.QWidget] = {}

        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(self._build_steps())
        split.addWidget(self._build_view())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([330, 800])
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(split, stretch=1)
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.keys = keyguide.strip(HELP)
        layout.addWidget(self.keys)
        self.setFocusProxy(self.canvas)
        theme.follow(self, [], self._restyle)
        me = weakref.ref(self)

        def spoken() -> None:
            panel = me()
            if panel is None:
                raise RuntimeError("gone")          # on_switch forgets it
            panel._sync()

        lang.on_switch(spoken)
        if session.table is not None:
            self._found = session.sources()
        self._sync()
        self.show_layer("image")
        self.say(tr("Click on the stars that will make the PSF: bright, alone, away from the "
                    "edges."))

    # ------------------------------------------------------------- the blocks

    def _build_steps(self) -> QtWidgets.QWidget:
        body = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(body)
        column.setContentsMargins(8, 8, 8, 8)
        column.setSpacing(10)

        box = self._block(column, N_("1 · Image"))
        self.image_note = self._note(box)
        self._number(box, "gain", N_("Gain, e-/ADU"), "",
                     N_("For the photon noise. Blank: the Gaussian noise alone."))
        self._buttons(box, (N_("Noise"), self.do_noise,
                            N_("The noise of each pixel, from the image's histogram "
                               "(gauss_noise_std)")),
                      (N_("Bad pixels"), self.do_replace,
                       N_("The pixels the DQ flags, and those not finite, replaced by the "
                          "median about them (replace_pix)")))

        box = self._block(column, N_("2 · PSF"))
        self._kind_button(box, "psf")
        self.thumbs = QtWidgets.QListWidget()
        self.thumbs.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        self.thumbs.setIconSize(QtCore.QSize(56, 56))
        self.thumbs.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.thumbs.setMovement(QtWidgets.QListView.Movement.Static)
        self.thumbs.setFixedHeight(96)
        self.thumbs.itemClicked.connect(self._thumb_clicked)
        lang.bind(self.thumbs, "setToolTip",
                  "Each star chosen, as XPsf_Extract shows it: a click lets it go")
        box.addWidget(self.thumbs)
        self._kind_button(box, "secondary")
        size = self._number(box, "psf_size", N_("Side of the PSF, px"), "",
                            N_("Some 10 to 20 FWHM. Offered from the first star chosen."))
        size.textEdited.connect(lambda *_: setattr(self, "_size_typed", True))
        size.editingFinished.connect(self._sync)
        level = self._number(box, "saturation", N_("Saturation, ADU"), "",
                             N_("A star whose peak is at it or above is repaired. Blank: "
                                "none is."))
        level.editingFinished.connect(self._sync)
        self._number(box, "norm_rad", N_("Normalization, FWHM"), "1",
                     N_("Each star is scaled to its total within this radius."))
        self._choice(box, "combine", N_("Combined by"), ("median", "minimum", "mean"))
        self._number(box, "regions", N_("Regions"), "1 x 1",
                     N_("Columns x rows. More than one: a PSF for each region, for a field "
                        "where it varies (svpsf_extract)."))
        self._buttons(box, (N_("Extract"), self.do_extract,
                            N_("The PSF from the stars chosen (psf_extract). Once the stars "
                               "of the image are found, their neighbours are taken out.")),
                      (N_("Load..."), self.do_load_psf, N_("A PSF from a FITS file")))
        self._number(box, "halo", N_("Halo from, px"), "",
                     N_("Beyond this radius the halo is smoothed. Blank: a quarter of the "
                        "side."))
        self._buttons(box, (N_("Smooth the halo"), self.do_smooth,
                            N_("halo_smooth: a median that widens outwards")))
        self._number(box, "radius", N_("Support radius, px"), "",
                     N_("Pixels farther from the peak are made zero."))
        self._number(box, "cut", N_("Support above"), "",
                     N_("Only what is joined to the peak above this value is kept."))
        self._buttons(box, (N_("Cut the support"), self.do_support, N_("image_support")))
        self.psf_note = self._note(box)

        box = self._block(column, N_("3 · Astrometry and photometry"))
        self._number(box, "threshold", N_("Thresholds, sigma"), "3,3",
                     N_("One search each, separated by commas."))
        self._number(box, "min_correlation", N_("Correlation"), "0.7",
                     N_("A source is a star when it is this much like the PSF."))
        self._number(box, "min_distance", N_("Least distance, px"), "1",
                     N_("Two stars closer than this are one."))
        self._number(box, "back_box", N_("Background box, FWHM"), "9",
                     N_("The background's boxes, for the PSF too."))
        self._number(box, "n_iter", N_("Final fits"), "2",
                     N_("Times all the stars are fitted again at the end."))
        self._tick(box, "deblend", N_("Split blends"), False)
        self._tick(box, "deblost", N_("Look again for lost stars"), False)
        self._tick(box, "slant", N_("Fit the background under the stars"), True)
        self._buttons(box, (N_("Find the stars"), self.do_search, N_("starfinder")))
        self.stars_note = self._note(box)

        box = self._block(column, N_("4 · Compare lists"))
        self._buttons(box, (N_("List 2..."), self.do_load_other,
                            N_("The stars of another image of the field")))
        self.other_note = self._note(box)
        self._kind_button(box, "reference")
        self._buttons(box, (N_("Match the frames"), self.do_match,
                            N_("List 2 turned and moved onto this image, from the reference "
                               "stars (match_coord)")))
        self._number(box, "distance", N_("Distance, px"), "1",
                     N_("How far apart the same star may be in the two lists."))
        self._buttons(box, (N_("Common stars"), self.do_compare, N_("compare_lists")),
                      (N_("Colour-magnitude"), self.do_diagram,
                       N_("mag1 against mag1 - mag2, in a tab of its own")))
        self._number(box, "zero1", N_("Zero point 1"), "0", "")
        self._number(box, "zero2", N_("Zero point 2"), "0", "")
        column.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        self.steps, self._steps_view = body, scroll
        return scroll

    def _block(self, column, title: str) -> QtWidgets.QVBoxLayout:
        heading = lang.bind(QtWidgets.QLabel(), "setText", title)
        heading.setObjectName("param")
        column.addWidget(heading)
        inside = QtWidgets.QVBoxLayout()
        inside.setContentsMargins(6, 0, 0, 6)
        inside.setSpacing(5)
        column.addLayout(inside)
        return inside

    def _note(self, box) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel("")
        label.setObjectName("hint")
        label.setWordWrap(True)
        box.addWidget(label)
        return label

    def _row(self, box, label: str, widget, tip: str) -> None:
        row = QtWidgets.QHBoxLayout()
        words = lang.bind(QtWidgets.QLabel(), "setText", label)
        words.setBuddy(widget)
        if tip:
            lang.bind(words, "setToolTip", tip)
            lang.bind(widget, "setToolTip", tip)
        row.addWidget(words, stretch=1)
        widget.setFixedWidth(104)
        row.addWidget(widget)
        box.addLayout(row)

    def _number(self, box, name: str, label: str, value: str, tip: str) -> QtWidgets.QLineEdit:
        edit = QtWidgets.QLineEdit(value)
        self.fields[name] = edit
        self._row(box, label, edit, tip)
        return edit

    def _choice(self, box, name: str, label: str, values) -> None:
        combo = QtWidgets.QComboBox()
        combo.addItems(values)              # the parameter's own words: not translated
        self.fields[name] = combo
        self._row(box, label, combo, "")

    def _tick(self, box, name: str, label: str, on: bool) -> None:
        tick = lang.bind(QtWidgets.QCheckBox(), "setText", label)
        tick.setChecked(on)
        self.fields[name] = tick
        box.addWidget(tick)

    def _buttons(self, box, *buttons) -> None:
        row = QtWidgets.QHBoxLayout()
        for label, slot, tip in buttons:
            button = lang.bind(QtWidgets.QPushButton(), "setText", label)
            lang.bind(button, "setToolTip", tip)
            button.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(button)
        box.addLayout(row)

    def _kind_button(self, box, kind: str) -> None:
        """What a click on the image chooses, with how many there are, and a list to load."""
        if not hasattr(self, "kinds"):
            self.kinds = {}
            self._group = QtWidgets.QButtonGroup(self)
        row = QtWidgets.QHBoxLayout()
        button = QtWidgets.QToolButton()
        button.setCheckable(True)
        button.setChecked(kind == self.clicks)
        button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                             QtWidgets.QSizePolicy.Policy.Fixed)
        lang.bind(button, "setToolTip", "A click on the image adds to this list")
        button.toggled.connect(lambda on, k=kind: on and self._choose_kind(k))
        self._group.addButton(button)
        self.kinds[kind] = button
        row.addWidget(button, stretch=1)
        for sign, tip, slot in (("📂", N_("Load a list of positions"), self.do_load_picks),
                                ("✕", N_("Let them all go"), self._clear_picks)):
            small = QtWidgets.QToolButton()
            small.setText(sign)
            lang.bind(small, "setToolTip", tip)
            small.clicked.connect(lambda _=False, s=slot, k=kind: s(k))
            row.addWidget(small)
        box.addLayout(row)

    # ---------------------------------------------------------------- the view

    def _build_view(self) -> QtWidgets.QWidget:
        side = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(side)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(8, 4, 8, 4)
        bar.setSpacing(8)
        self.layers = QtWidgets.QComboBox()
        self.layers.activated.connect(lambda k: self.show_layer(LAYERS[k]))
        self.stretch = QtWidgets.QComboBox()
        self.stretch.addItems([s for s in render.STRETCHES if s != "user"])
        self.stretch.textActivated.connect(self._stretched)
        self.found_box = lang.bind(QtWidgets.QCheckBox(), "setText", "Stars found")
        self.found_box.setChecked(True)
        self.found_box.toggled.connect(lambda *_: self._draw_marks())
        for label, widget in ((N_("Show"), self.layers), (N_("stretch"), self.stretch)):
            bar.addWidget(lang.bind(QtWidgets.QLabel(), "setText", label))
            bar.addWidget(widget)
        bar.addWidget(self.found_box)
        bar.addStretch(1)
        column.addLayout(bar)

        self.canvas = pg.GraphicsLayoutWidget()
        self.canvas.setBackground(_c().ground)
        self.view = self.canvas.addViewBox()
        self.view.setAspectLocked(True)
        self.view.setMenuEnabled(False)
        self.picture = pg.ImageItem()
        self.view.addItem(self.picture)
        self.found = pg.ScatterPlotItem()
        self.view.addItem(self.found)
        self.marks = {}
        for kind in KINDS:
            self.marks[kind] = pg.ScatterPlotItem()
            self.view.addItem(self.marks[kind])
        self.numbers: list[pg.TextItem] = []
        self.canvas.scene().sigMouseMoved.connect(self._moved)
        self.canvas.scene().sigMouseClicked.connect(self._clicked)
        self.canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.canvas.installEventFilter(self)
        column.addWidget(self.canvas, stretch=1)
        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("readout")
        self.readout.setContentsMargins(9, 3, 9, 3)
        column.addWidget(self.readout)
        return side

    def show_layer(self, name: str) -> bool:
        """One of XStarFinder's "Select data". The view stays where it was between layers of
        the same size, so that a star and its residual are seen in the same place."""
        if not self.session.has(name):
            self.say(trf("{0}: not made yet", tr(NAMES[name])))
            self.layers.setCurrentIndex(LAYERS.index(self.layer))
            return False
        try:
            data = self.session.data(name)
        except (OSError, ValueError) as error:
            self.say(str(error))
            return False
        same = self._shown is not None and self._shown.shape == data.shape
        self.layer, self._shown = name, data
        self.layers.setCurrentIndex(LAYERS.index(name))
        self.stretch.setCurrentText(self.stretches[name])
        self._paint()
        self._draw_marks()
        if not same:
            self.view.autoRange(padding=0.02)
        return True

    def _paint(self) -> None:
        data = self._shown
        if data is None:
            return
        # The synthetic field with the image's own limits: the two are to be compared
        if self.layer == "field":
            window = render.limits(self.session.pixels(), "zscale")
        elif self.layer == "psf":
            window = (0.0, float(np.nanmax(data)) or 1.0)   # its noise goes below zero
        else:
            window = render.limits(data, "minmax" if self.layer == "background" else
                                   "zscale")
        shown = render.rgb(data, kind=self.stretches[self.layer], window=window)
        self.picture.setImage(shown[::-1], autoLevels=False, levels=(0, 255),
                              axisOrder="row-major")

    def _stretched(self, kind: str) -> None:
        self.stretches[self.layer] = kind
        self._paint()

    def _draw_marks(self) -> None:
        for item in self.numbers:
            self.view.removeItem(item)
        self.numbers = []
        over = self.layer != "psf"              # the PSF has its own pixels, not the image's
        x, y, _ = self._found
        if over and self.found_box.isChecked() and x.size:
            sx, sy = pixels.to_scene(x, y)
            self.found.setData(sx, sy, symbol="+", size=9, brush=None,
                               pen=pg.mkPen(_c().telluric, width=1.2))
        else:
            self.found.clear()
        for kind, (symbol, colour, size) in MARKS.items():
            chosen = self.session.picks[kind]
            if not over or not chosen:
                self.marks[kind].clear()
                continue
            sx, sy = pixels.to_scene(*np.transpose(chosen))
            tint = getattr(_c(), colour)
            self.marks[kind].setData(sx, sy, symbol=symbol, size=size, brush=None,
                                     pen=pg.mkPen(tint, width=1.8))
            if kind == "psf":
                for k, (a, b) in enumerate(zip(sx, sy, strict=True), 1):
                    text = pg.TextItem(str(k), color=tint, anchor=(-0.4, 1.0))
                    text.setPos(float(a), float(b))
                    self.view.addItem(text, ignoreBounds=True)
                    self.numbers.append(text)

    def _restyle(self) -> None:
        self.canvas.setBackground(_c().ground)
        self._draw_marks()
        self._fit_width()

    # --------------------------------------------------------------- the mouse

    def _moved(self, position) -> None:
        if self._shown is None or not self.view.sceneBoundingRect().contains(position):
            return
        point = self.view.mapSceneToView(position)
        x, y = (float(v) for v in pixels.from_scene(point.x(), point.y()))
        self._cursor = (x, y)
        i, j = int(round(x)) - 1, int(round(y)) - 1
        ny, nx = self._shown.shape
        value = f"{self._shown[j, i]:.5g}" if 0 <= i < nx and 0 <= j < ny else "-"
        text = f"x = {x:8.2f}   y = {y:8.2f}   {tr(NAMES[self.layer])} = {value}"
        fx, fy, flux = self._found
        if self.layer != "psf" and fx.size and self.found_box.isChecked():
            k = int(np.argmin((fx - x) ** 2 + (fy - y) ** 2))
            if np.hypot(fx[k] - x, fy[k] - y) < 3:
                text += f"   ·   {trf('star {0}', k + 1)}: {fx[k]:.3f} {fy[k]:.3f}  " \
                        f"flux {flux[k]:.5g}"
        self.readout.setText(text)

    def _clicked(self, event) -> None:
        if event.button() != QtCore.Qt.MouseButton.LeftButton or event.double():
            return
        if not self.view.sceneBoundingRect().contains(event.scenePos()):
            return
        point = self.view.mapSceneToView(event.scenePos())
        self.pick(self.clicks, *(float(v) for v in pixels.from_scene(point.x(), point.y())))
        self.canvas.setFocus()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt's name)
        if event.type() == QtCore.QEvent.Type.KeyPress and self.key(event.text()):
            return True
        return super().eventFilter(obj, event)

    def key(self, key: str) -> bool:
        if not key:
            return False
        if key in "123456":
            self.show_layer(LAYERS[int(key) - 1])
        elif key == "m":
            self.found_box.toggle()
        elif key == "Z":
            self.view.autoRange(padding=0.02)
        elif key in "psr" and self._cursor is not None:
            self.pick({"p": "psf", "s": "secondary", "r": "reference"}[key], *self._cursor)
        elif key == "d" and self._cursor is not None:
            self._drop_nearest()
        else:
            return False
        return True

    def pick(self, kind: str, x: float, y: float) -> None:
        if self.layer == "psf":
            self.say(tr("Stars are chosen on the image, not on the PSF (key 1)."))
            return
        if not self.steps.isEnabled():
            return                                  # a step is running with the lists it had
        try:
            level = self._value("saturation")
        except ValueError as error:
            self.say(str(error))
            return
        added = self.session.pick(kind, x, y, near=self._reach(), saturation=level)
        self._sync()
        self._draw_marks()
        if added:
            px, py = self.session.picks[kind][-1]
            words = trf("{0}: x = {1}, y = {2}", tr(KIND_NAMES[kind]), f"{px:g}", f"{py:g}")
            against = self._against(px, py) if kind == "psf" else ""
            self.say(words + (f"   ⚠ {against}" if against else ""))

    def _reach(self) -> float:
        """How near a click must be to a mark to mean it: 8 screen pixels, in the image's."""
        width = self.view.viewPixelSize()[0]
        return max(2.0, 8 * float(width))

    def _drop_nearest(self) -> None:
        x, y = self._cursor
        near = [(min(np.hypot(a - x, b - y) for a, b in chosen), kind)
                for kind, chosen in self.session.picks.items() if chosen]
        if near and self.steps.isEnabled():
            gap, kind = min(near)
            self.session.drop(kind, x, y, near=gap + 1e-6)
            self._sync()
            self._draw_marks()

    def _thumb_clicked(self, item) -> None:
        x, y = item.data(QtCore.Qt.ItemDataRole.UserRole)
        self.session.drop("psf", x, y, near=0.01)
        self._sync()
        self._draw_marks()

    def _choose_kind(self, kind: str) -> None:
        self.clicks = kind
        self._sync()

    def _clear_picks(self, kind: str) -> None:
        self.session.picks[kind].clear()
        self._sync()
        self._draw_marks()

    # ------------------------------------------------------------ what it says

    def say(self, text: str) -> None:
        self.status.setText(text)

    def _against(self, x: float, y: float) -> str:
        try:
            side, level = self._value("psf_size", int), self._value("saturation")
        except ValueError:
            side = level = None
        found = self.session.trouble(x, y, side or 0, level)
        return {"saturated": tr("saturated: its core will be repaired"),
                "near the edge": tr("its box goes over the edge of the image")}.get(found, "")

    def _sync(self) -> None:
        """The blocks as the session is: the counts, the thumbnails and the notes."""
        s = self.session
        if not self._size_typed and s.psf is None:
            try:
                size = s.suggested_size(self._value("saturation"))
            except ValueError:
                size = None
            self.fields["psf_size"].setText(str(size) if size else "")
        for kind, button in self.kinds.items():
            sign = "◉" if kind == self.clicks else "○"
            button.setText(f"{sign}  {tr(KIND_NAMES[kind])}: {len(s.picks[kind])}")
        self.thumbs.clear()
        try:
            side = self._value("psf_size", int) or 25
        except ValueError:
            side = 25
        for k, (x, y) in enumerate(s.picks["psf"], 1):
            against = self._against(x, y)
            item = QtWidgets.QListWidgetItem(_icon(s.cutout(x, y, side)),
                                             f"{k} ⚠" if against else str(k))
            item.setData(QtCore.Qt.ItemDataRole.UserRole, (x, y))
            item.setToolTip(f"x = {x:g}, y = {y:g}" + (f"\n{against}" if against else ""))
            self.thumbs.addItem(item)
        for k, name in enumerate(LAYERS):
            text = f"{k + 1}  {tr(NAMES[name])}"
            if self.layers.count() <= k:
                self.layers.addItem(text)
            self.layers.setItemText(k, text)
            self.layers.model().item(k).setEnabled(s.has(name))
        ny, nx = s.pixels().shape
        self.image_note.setText(f"{s.image.name}   {nx} x {ny}\n" + (
            trf("noise: {0}", s.noise.name) if s.noise else tr("noise: from the image")))
        facts = s.summary()
        if s.psf is None:
            self.psf_note.setText(tr("no PSF yet"))
        else:
            fwhm = f"   FWHM {facts['fwhm']:.3f} px" if facts["fwhm"] else ""
            self.psf_note.setText(s.psf.name + fwhm)
        self.stars_note.setText(tr("no stars yet") if s.table is None else
                                trf("{0} stars in {1}", facts["stars"], s.table.name))
        if s.other is None:
            self.other_note.setText(tr("no second list"))
        else:
            self.other_note.setText(s.other.name + ("   ✓ " + tr("matched") if s.matched
                                                    else ""))

        self._fit_width()

    def _fit_width(self) -> None:
        """The blocks as wide as their words: longer in one language than in another, and
        with a larger text; narrower, the fields would be cut at the edge."""
        bar = self._steps_view.verticalScrollBar().sizeHint().width()
        self.steps.layout().activate()
        self._steps_view.setMinimumWidth(
            max(290, self.steps.minimumSizeHint().width() + bar + 4))

    # -------------------------------------------------------------- the values

    def _value(self, name: str, kind=float):
        """A field's number, None when it is blank; ValueError in words when it is not one."""
        text = self.fields[name].text().strip()
        if not text:
            return None
        try:
            return kind(text)
        except ValueError:
            raise ValueError(trf("'{0}' is not a number", text)) from None

    def _regions(self) -> tuple[int, int]:
        text = self.fields["regions"].text().lower().replace("×", "x").replace(",", "x")
        try:
            values = [int(v) for v in text.split("x")] if text.strip() else [1, 1]
            nx, ny = values * 2 if len(values) == 1 else values
            if min(nx, ny) < 1:
                raise ValueError
        except ValueError:
            raise ValueError(trf("'{0}' is not columns x rows, as in 2 x 2", text)) from None
        return nx, ny

    def _given(self, **values) -> dict:
        """The options with a value: a blank field leaves the task its default."""
        return {k: v for k, v in values.items() if v is not None}

    # --------------------------------------------------------------- the steps

    def _do(self, make) -> bool:
        """Make a step's command, run it as if it had been typed, and take what it wrote."""
        from shiboken6 import isValid

        try:
            step = make()
        except NotYet as missing:
            self.say(f"{tr(str(missing))} — {tr(missing.fix)}")
            return False
        except (ValueError, OSError) as error:
            self.say(tr(str(error)))
            return False
        if step is None:
            return True
        self.say(f"⏳ {step.name}")
        self.status.setToolTip(step.line)
        self.steps.setEnabled(False)
        try:
            ok, printed = self.runner(step.line)
        finally:
            if isValid(self):                       # the tab may be closed meanwhile
                self.steps.setEnabled(True)
        if not isValid(self):
            return False
        if not ok:
            lines = [t.strip() for t in printed.splitlines() if t.strip()]
            self.say("✗ " + (lines[-1] if lines else step.line))
            return False
        try:
            layer = self.session.took(step)
        except OSError as error:
            self.say(f"✗ {error}")
            return False
        if step.name == "starfinder":
            self._found = self.session.sources()
        self._sync()
        self.show_layer(layer)
        self.say(f"✓ {step.name}: " + ", ".join(p.name for p in step.gives.values())
                 + _warnings(printed))
        return True

    def do_noise(self) -> bool:
        return self._do(lambda: self.session.noise_line(gain=self._value("gain")))

    def do_replace(self) -> bool:
        return self._do(self.session.replace_line)

    def do_extract(self) -> bool:
        def make():
            size, regions = self._value("psf_size", int), self._regions()
            if size is None:
                raise NotYet(N_("the PSF has no side"), N_("give it in pixels: 10 to 20 FWHM"))
            more = {}
            if regions == (1, 1):
                more = self._given(norm_rad=self._value("norm_rad"),
                                   combine=self.fields["combine"].currentText())
            return self.session.extract_line(
                size, regions, self._value("saturation"),
                **more, **self._given(back_box=self._value("back_box")))
        return self._do(make)

    def do_smooth(self) -> bool:
        return self._do(lambda: self.session.smooth_line(self._value("halo", int)))

    def do_support(self) -> bool:
        return self._do(lambda: self.session.support_line(self._value("radius"),
                                                          self._value("cut")))

    def do_search(self) -> bool:
        def make():
            ticks = {k: self.fields[k].isChecked() for k in ("deblend", "deblost", "slant")}
            return self.session.search_line(**ticks, **self._given(
                threshold=self.fields["threshold"].text().strip() or None,
                min_correlation=self._value("min_correlation"),
                min_distance=self._value("min_distance"), back_box=self._value("back_box"),
                n_iter=self._value("n_iter", int),
                gain=None if self.session.noise else self._value("gain")))
        return self._do(make)

    def do_match(self) -> bool:
        return self._do(self.session.match_line)

    def do_compare(self) -> bool:
        def make():
            distance = self._value("distance")
            return self.session.compare_line(1.0 if distance is None else distance)
        done = self._do(make)
        if done:
            from ..core import catalog

            self.say(trf("✓ {0} stars in both lists", len(catalog.read(self.session.pairs))))
        return done

    def do_diagram(self):
        """The colour-magnitude diagram, in a tab of its own."""
        from .graph_panel import GraphPanel

        try:
            graph = self.session.diagram(self._value("zero1") or 0.0,
                                         self._value("zero2") or 0.0)
        except NotYet as missing:
            self.say(f"{tr(str(missing))} — {tr(missing.fix)}")
            return None
        except (ValueError, OSError) as error:
            self.say(tr(str(error)))
            return None
        panel, window = GraphPanel(graph), _qt.window()
        if window is not None:
            window.add_kept_panel(panel, f"CMD · {self.session.stem}")
            window.views.setCurrentWidget(panel)
        return panel

    # ----------------------------------------------------------------- files

    def _ask(self, title: str, kinds: str) -> str:
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, tr(title), str(self.session.original.parent), kinds)
        return name

    def do_load_psf(self, name: str = "") -> bool:
        name = name or self._ask(N_("A PSF"), FITS)
        if not name:
            return False
        done = self._do(lambda: self.session.load_psf_line(name))
        if done:
            self._sync()
            self.show_layer("psf")
        return done

    def do_load_picks(self, kind: str, name: str = "") -> None:
        name = name or self._ask(N_("A list of positions"), LISTS)
        if not name:
            return
        try:
            count = self.session.load_picks(kind, name, self._value("saturation"))
        except (ValueError, OSError) as error:
            self.say(tr(str(error)))
            return
        self._sync()
        self._draw_marks()
        self.say(f"{tr(KIND_NAMES[kind])}: {count}  ({Path(name).name})")

    def do_load_other(self, name: str = "") -> None:
        name = name or self._ask(N_("The stars of the other image"), LISTS)
        if not name:
            return
        try:
            count = self.session.set_other(name)
        except (ValueError, OSError) as error:
            self.say(tr(str(error)))
            return
        self._sync()
        self.say(trf("{0} stars in {1}", count, Path(name).name))

    # ------------------------------------------------------------- to be kept

    def state(self) -> dict:
        texts = {}
        for name, widget in self.fields.items():
            if isinstance(widget, QtWidgets.QCheckBox):
                texts[name] = widget.isChecked()
            elif isinstance(widget, QtWidgets.QComboBox):
                texts[name] = widget.currentText()
            else:
                texts[name] = widget.text()
        return {"session": self.session.state(), "fields": texts, "layer": self.layer,
                "stretches": dict(self.stretches), "clicks": self.clicks,
                "size_typed": self._size_typed, "found": self.found_box.isChecked()}

    @classmethod
    def back(cls, state: dict) -> XStarFinderPanel:
        """The panel of a session kept, its lists and values as they were."""
        session, gone = Session.back(state["session"])
        panel = cls(session)
        panel._size_typed = state["size_typed"]
        for name, value in state["fields"].items():
            widget = panel.fields.get(name)
            if isinstance(widget, QtWidgets.QCheckBox):
                widget.setChecked(value)
            elif isinstance(widget, QtWidgets.QComboBox):
                widget.setCurrentText(value)
            elif widget is not None:
                widget.setText(value)
        panel.stretches.update(state["stretches"])
        panel.kinds[state["clicks"]].setChecked(True)
        panel.found_box.setChecked(state["found"])
        panel._sync()
        if session.has(state["layer"]):
            panel.show_layer(state["layer"])
        panel.say(trf("not on the disk any more: {0}", ", ".join(gone)) if gone else "")
        return panel


def _warnings(printed: str) -> str:
    """The first line of each notice the task gave; the whole is in the record below."""
    found = [line.strip() for line in printed.splitlines() if line.lstrip().startswith("▲")]
    return "".join(f"\n{line}" for line in found)


def _icon(cut: np.ndarray) -> QtGui.QIcon:
    """A star's box as a picture, to its own limits."""
    shown = np.ascontiguousarray(render.rgb(cut, kind="log", window=(
        float(np.median(cut)), float(cut.max()) or 1.0)))
    height, width = shown.shape[:2]
    image = QtGui.QImage(shown.data, width, height, 3 * width,
                         QtGui.QImage.Format.Format_RGB888).copy()
    return QtGui.QIcon(QtGui.QPixmap.fromImage(image).scaled(
        56, 56, QtCore.Qt.AspectRatioMode.KeepAspectRatio))


@_qt.on_main
def run(window, session: Session, psf=None, stars=None) -> XStarFinderPanel:
    """The tab, brought forward. From inside the window it is left there and the command is
    over; from a shell the window is xstarfinder's, and the command waits for it to close."""
    panel = XStarFinderPanel(session)
    window.add_kept_panel(panel, f"XStarFinder · {session.stem}")
    window.views.setCurrentWidget(panel)
    panel.setFocus()
    inside = bool(window._busy)
    if psf:
        # A PSF whose total is not 1 needs a command, and the window is still running this one
        QtCore.QTimer.singleShot(0, lambda: panel.do_load_psf(str(psf)))
    if stars:
        panel.do_load_picks("psf", str(stars))
    if not inside:
        window.wait_for_examine()
    return panel
