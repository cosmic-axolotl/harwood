"""The harwood viewer: one window, everything in it.

Built rather than borrowed. A generic FITS viewer would need an adapter layer
for every one of the things that make this one worth having: keys that call
harwood tasks, overlays that come *from* those tasks (apertures, tvmark points,
masks), coordinates that are 1-based because the rest of harwood is, and
interactions that end up in the provenance log.

Layout, from the design sketch in section 8.3:

    +-----------+----------------------------------+---------------------------+
    | Tasks     | frame  scale  stretch  colours   |  Examine                  |
    |  all >    |                                  |    radial profile + fit   |
    |  noao >   |            the image             |    centre, FWHM, peak     |
    |  cards,   |         apertures, marks         +---------------------------+
    |  or a     |                                  |  Parameters . rimexam     |
    |  form     |                                  |    each one explained     |
    +-----------+----------------------------------+---------------------------+
    | Command line   what ran, and what it said                                |
    | hw> imcombine @bias.lis Zero.fits && imstatistics Zero.fits  [History]   |
    +--------------------------------------------------------------------------+
    | x = 612.03  y = 539.91  (1-based)  value = 5561.3  a  d                   |
    +--------------------------------------------------------------------------+

Two ways in, by clicks (Tasks) and by typing (Command line), and one way
through: both send a command line to run_line, and both show up below.

Section 8.4's keyboard rule: **lower case belongs to the task, upper case and
`:` commands belong to the window** -- the same split as IRAF's cursor mode, so
the habit transfers.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import dq, examine, logfile, pixels, render
from ..core.display import Marker
from . import crosshair, keyguide, lang, theme
from .lang import N_, tr
from .theme import palette as _c

#: The cursor's helpers in the strip under the tabs (viewer/crosshair.py): the
#: preference, the box's text and its tooltip.
CURSOR_HELPERS = (
    ("cross", N_("Crosshair cursor"),
     N_("A horizontal and a vertical line across the plot, crossing at the mouse, "
        "as IRAF's cursor")),
    ("axes", N_("Values on the axes"),
     N_("With the crosshair: where its lines meet the plot's edges, the values "
        "there (on the image, the pixel's x and y)")),
    ("aperture", N_("Aperture"),
     N_("imexamine's circles around the mouse: the radius it measures within, and "
        "the sky annulus after the buffer -- radius, buffer and width as in "
        "Parameters")),
    ("pixel", N_("Pixel"),
     N_("The square of the pixel under the mouse: the one whose value is at the "
        "bottom of the window")),
    ("centroid", N_("Centre"),
     N_("Where r would centre the star near the mouse: the moments of the "
        "marginals, as IRAF's ie_center")),
)

pg.setConfigOptions(imageAxisOrder="row-major", antialias=False)

#: The look -- colours, fonts, text size -- lives in theme.py: dark or light,
#: colour-blind safe or not, dyslexia friendly or not, all from one switch.
SCALES = theme.SCALES
COLORMAPS = render.COLORMAPS


def stylesheet(scale: float = 1.0) -> str:
    """The window's appearance at a given text scale (in the theme in force)."""
    current = theme.current()
    prefs = replace(current.preferences, scale=scale, autoscale=False)
    return replace(current, preferences=prefs).stylesheet()


#: What each key does, shown in the session log on `?`. The measuring keys
#: come from `core.examine`, so the window cannot list a key it cannot answer.
KEYS = {
    **examine.KEYS,
    "n": "next frame",
    "p": "previous frame",
    "?": "list these keys",
    "q": "end imexamine, when it is running as a task",
    "Z": "reset the view to the whole image",
    "D": "show or hide the DQ layer",
}

#: The colour each DQ reason is drawn in, as a theme token -- the hover text
#: and the legend name it too, so the colour is never all there is.
DQ_COLOURS = {dq.BAD_PIXEL: "problem", dq.NON_LINEAR: "band", dq.SATURATED: "warning",
              dq.COSMIC_RAY: "note", dq.NO_DATA: "muted", dq.OVERLAP: "accent",
              dq.UNILLUMINATED: "line"}


def _wireframe(plot: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """The s key's surface seen from simexam's angles: every line and every
    column of the box, projected -- angh turns the box about its vertical
    axis, angv tilts the view down onto it."""
    z = np.asarray(plot["z"], dtype=float)
    ny, nx = z.shape
    low, high = plot.get("limits") or (z.min(), z.max())
    height = (z - low) / (float(high - low) or 1.0) * max(nx, ny) * 0.6
    h, v = np.radians(plot["angh"]), np.radians(plot["angv"])
    jj, ii = np.mgrid[0:ny, 0:nx].astype(float)
    ii -= (nx - 1) / 2
    jj -= (ny - 1) / 2
    across = ii * np.cos(h) - jj * np.sin(h)
    depth = ii * np.sin(h) + jj * np.cos(h)
    up = height * np.cos(v) + depth * np.sin(v)
    lines = [(across[j], up[j]) for j in range(ny)]
    lines += [(across[:, i], up[:, i]) for i in range(nx)]
    if plot.get("after") is not None:       # imedit's: what it became, on the right
        aside = 1.1 * float(np.ptp(across))
        lines += [(xs + aside, ys)
                  for xs, ys in _wireframe({**plot, "z": plot["after"], "after": None})]
    return lines


#: The scale-box entry for limits given by the display task (z1 and z2).
FIXED = "z1 z2"


class Frame:
    """One loaded image and how it is being shown."""

    def __init__(self, data: np.ndarray, header: Any = None, name: str = "",
                 window: tuple[float, float] | None = None, table: Any = None,
                 quality: Any = None) -> None:
        self.data = np.asarray(data, dtype=float)
        #: the image's DQ (section 12), when it has a flagged pixel
        self.quality = (np.asarray(quality) if quality is not None and np.any(quality)
                        and np.shape(quality) == self.data.shape else None)
        self.header = header
        self.name = name or "image"
        #: where `name`, if it is a file's, is relative to
        self.folder = Path.cwd()
        #: z1 and z2 as the display task worked them out, shown under "z1 z2"
        self.window = window
        #: the lookup table of ztrans=user, for the "user" stretch
        self.table = table
        self.markers: list[Marker] = []
        self.wcs = self._read_wcs()

    def _read_wcs(self):
        if self.header is None:
            return None
        try:
            from astropy.wcs import WCS

            wcs = WCS(self.header)
            return wcs if wcs.has_celestial else None
        except Exception:
            return None

    def limits(self, scale: str) -> tuple[float, float]:
        if scale == FIXED:
            return self.window or render.limits(self.data, "zscale")
        return render.limits(self.data, scale)

    def stretch(self, kind: str) -> tuple[str, Any]:
        """The transfer to draw with: "user" needs this frame's table."""
        if kind == "user" and self.table is None:
            return "linear", None
        return kind, self.table if kind == "user" else None


class HarwoodWindow(QtWidgets.QMainWindow):
    """The one window."""

    #: q pressed, or the window closed: an imexamine waiting on it can return.
    examine_done = QtCore.Signal()
    #: A task holding the keys (tvmark): key(x, y) -> handled, and its colon
    #: commands. None leaves them to imexamine.
    key_hook = None
    colon_hook = None
    #: The capitals the task answers too (imedit's Q), of those the window leaves free.
    hook_capitals = ""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("harwood")
        self.setWindowTitle("harwood")
        # A starting size that fits a laptop, and a floor low enough that the
        # window can actually be made small. A minimum larger than the screen
        # is how a window becomes impossible to arrange, which is most of what
        # is annoying about IRAF's.
        self.resize(1500, 900)
        self.setMinimumSize(640, 420)
        self._param_labels: list[QtWidgets.QLabel] = []
        self._fixed_widths: list[tuple[QtWidgets.QWidget, int]] = []
        self._hints: list[tuple[QtWidgets.QLabel, str]] = []
        self._follow_system_scheme()
        theme.apply()
        theme.on_change(self._restyle)
        # theme=hours: a look at the clock every minute, for dusk and dawn
        self._clock = QtCore.QTimer(self)
        self._clock.timeout.connect(theme.tick)
        self._clock.start(60_000)
        theme.tick()
        # Text that follows the window's size: recomputed a moment after the
        # last resize, so dragging a corner does not restyle on every pixel.
        self._resize_timer = QtCore.QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(120)
        self._resize_timer.timeout.connect(self._follow_window_size)

        #: The command running beside the window, or "" -- one at a time.
        self._busy = ""
        self._beside_running = False
        from ._qt import accept_calls

        accept_calls()

        self.frames: dict[int, Frame] = {}
        self.current = 1
        # IRAF's rimexam defaults; the panel shows these five.
        self.examine_params = {
            "radius": 5.0, "buffer": 5.0, "width": 5.0, "rplot": 8.0,
            "fittype": "moffat",
        }
        #: The rest of rimexam, set by the imexamine task; not in the panel.
        self.examine_settings = examine.Settings()
        #: Every measurement made in this window, as (image, Result).
        self.measurements: list[tuple[str, examine.Result]] = []
        self.examine_logfile = ""
        self._blink_timer = QtCore.QTimer(self)
        self._blink_timer.timeout.connect(self._blink_step)
        #: harwood gui's window keeps its session (viewer/session.py); a window a
        #: task opened from the terminal does not
        self.keeps_session = False
        self._autosave = QtCore.QTimer(self)
        self._autosave.timeout.connect(self._save_session)

        self._build_menus()
        self._build_toolbar()
        self._build_image()
        self._build_tasks()
        self._build_examine()
        self._build_keys()
        self._build_params()
        self._build_files()
        self._build_docs()
        self._build_session()
        self._build_status()
        self._build_panels_menu()

        # The Keys strip goes above the command line, the window's width,
        # rather than beside it at half.
        if hasattr(self, "session_dock"):
            self.splitDockWidget(self.keys_dock, self.session_dock,
                                 QtCore.Qt.Orientation.Vertical)
            self.resizeDocks([self.keys_dock], [self.key_guide.wanted_height()],
                             QtCore.Qt.Orientation.Vertical)
        self._build_shortcuts()
        self._default_state = self.saveState()

        from ._qt import set_window

        set_window(self)

        self.log(tr("harwood viewer. Hover for coordinates; the Keys panel under the "
                    "image lists what each key does (F2 hides it)."))
        self.log(tr("Ctrl+ and Ctrl- resize the text, Ctrl+0 resets it. "
                    "F11 full screen, Ctrl+M maximise, Ctrl+Shift+R puts the "
                    "panels back where they started."))

    # ------------------------------------------- size, both kinds

    def _build_shortcuts(self) -> None:
        """Text size, window size, and a way back from a mangled layout.

        Several bindings for one action on purpose: on many keyboards `+` is
        a shifted key, so Ctrl+= and Ctrl+Shift+= have to mean the same thing
        as Ctrl++ or the shortcut works for some people and not others.
        """
        def bind(sequences, slot):
            for sequence in sequences:
                shortcut = QtGui.QShortcut(QtGui.QKeySequence(sequence), self)
                shortcut.setContext(QtCore.Qt.ShortcutContext.ApplicationShortcut)
                shortcut.activated.connect(slot)

        bind(("Ctrl++", "Ctrl+=", "Ctrl+Shift+=", "Ctrl+Shift++"),
             lambda: self.zoom_text(+1))
        bind(("Ctrl+-", "Ctrl+_"), lambda: self.zoom_text(-1))
        bind(("Ctrl+0",), lambda: self.set_text_scale(1.0))
        bind(("F11",), self.toggle_full_screen)
        bind(("Ctrl+M",), self.toggle_maximised)
        bind(("Ctrl+Shift+R",), self.reset_layout)
        bind(("Ctrl+PgDown",), lambda: self._step_view(+1))
        bind(("Ctrl+PgUp",), lambda: self._step_view(-1))

    @property
    def text_scale(self) -> float:
        """The person's own text size (Ctrl+/Ctrl-); the window's size, when
        autoscale is on, multiplies it."""
        return theme.current().preferences.scale

    def zoom_text(self, direction: int) -> None:
        """One step up or down the scale, stopping at the ends."""
        current = min(range(len(SCALES)),
                      key=lambda index: abs(SCALES[index] - self.text_scale))
        index = max(0, min(len(SCALES) - 1, current + direction))
        if SCALES[index] != self.text_scale:
            self.set_text_scale(SCALES[index])
        else:
            self.log(f"text is already at its {'largest' if direction > 0 else 'smallest'}"
                     f" ({self.text_scale:.2f}x).")

    def set_text_scale(self, scale: float) -> None:
        """Resize every piece of text in the window together."""
        theme.update(scale=float(scale))
        self.log(f"text scale {self.text_scale:.2f}x"
                 + ("  (Ctrl+0 to reset)" if self.text_scale != 1.0 else ""))

    def _restyle(self) -> None:
        """The theme changed: colours, fonts or size. Everything that is not
        carried by the stylesheet is redone here -- plot colours, and any
        width fixed in pixels to line a column up, which has to move with
        the text or the text outgrows its box (the usual way a zoom feature
        half works)."""
        current = theme.current()
        self.setStyleSheet("")                    # the application's applies
        scale = current.scale
        metrics = QtGui.QFontMetrics(QtWidgets.QApplication.font())
        width = max(62, int(metrics.horizontalAdvance("fittype") * 1.7))
        for label in self._param_labels:
            label.setFixedWidth(width)
            label.setContentsMargins(0, 0, 0, 0)
        for widget, original in self._fixed_widths:
            widget.setFixedWidth(int(original * scale))
        for label, text in self._hints:
            _size_hint(label, text, width + 6)
        if hasattr(self, "params_dock"):
            self.params_dock.setMinimumWidth(int(220 * scale))
        if hasattr(self, "graphics"):
            self.graphics.setBackground(_c().ground)
        if hasattr(self, "plot"):
            theme.style_plot(self.plot)
            if self.measurements:
                last = self.measurements[-1][1]
                if last.plot is not None:
                    self._plot(last)
        if hasattr(self, "session"):
            _line_height(self.session, current.line_height)
        if self.frames:
            self._draw_overlay(self.frames[self.current])
        self._sync_menus()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_resize_timer"):
            self._resize_timer.start()

    def _follow_window_size(self) -> None:
        """autoscale: text grows and shrinks with the window, from 1.0 at the
        size it opens with, within 0.75x and 1.75x of the person's own."""
        if not theme.current().preferences.autoscale:
            return
        factor = min(self.width() / 1500, self.height() / 900)
        factor = round(max(0.75, min(1.75, factor)), 2)
        if abs(factor - theme.current().window_factor) >= 0.03:
            theme.update(window_factor=factor, save=False)

    def _follow_system_scheme(self) -> None:
        """theme=system: what the desktop says, now and when it changes."""
        hints = QtGui.QGuiApplication.styleHints()
        scheme = getattr(hints, "colorScheme", None)
        if scheme is None:
            return

        def read(*_):
            dark = hints.colorScheme() != QtCore.Qt.ColorScheme.Light
            if dark != theme.current().system_dark:
                theme.update(system_dark=dark, save=False)

        read()
        hints.colorSchemeChanged.connect(read)

    def toggle_full_screen(self) -> None:
        """F11. Leaves the window where it was, rather than maximised."""
        if self.isFullScreen():
            self.showNormal()
            self.log("left full screen.")
        else:
            self.showFullScreen()
            self.log("full screen -- F11 again to come back.")

    def toggle_maximised(self) -> None:
        """Ctrl+M, for when the window manager gives no button to click."""
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def reset_layout(self) -> None:
        """Put the docks back where they started.

        Dragging a dock somewhere unhelpful is easy and undoing it by hand is
        not. Qt remembers the arrangement; this remembers the one it began
        with, so there is always a way back.
        """
        self.restoreState(self._default_state)
        self.log("panels back where they started.")

    # ------------------------------------------------------------ building

    def _build_menus(self) -> None:
        """File (export) and View (the look). Every choice also has words and
        a check mark, never colour alone."""
        bar = self.menuBar()
        files = bar.addMenu(tr("&File"))
        for label, slot, shortcut in (
            (N_("Export image..."), self.export_image, "Ctrl+E"),
            (N_("Export view (with marks)..."), self.export_view, "Ctrl+Shift+E"),
            (N_("Export plot..."), self.export_plot, "Ctrl+Alt+E"),
        ):
            lang.action(files, label, slot, shortcut)
        files.addSeparator()
        lang.action(files, "Open text files...", self.choose_files, "Ctrl+O")
        files.addSeparator()
        lang.action(files, "New session", self.new_session)
        self._restore_action = lang.action(files, "Restore previous session",
                                           self.restore_previous)
        files.aboutToShow.connect(self._sync_session_menu)
        files.addSeparator()
        lang.action(files, "Close window", self.close)


        view = bar.addMenu(tr("&View"))
        self._theme_actions = {}
        group = QtGui.QActionGroup(self)
        for name, label in (("dark", N_("Dark")), ("light", N_("Light")),
                            ("system", N_("Follow the system")),
                            ("hours", N_("By the hour: dark at night"))):
            action = view.addAction(tr(label))
            action.setCheckable(True)
            action.triggered.connect(lambda _=False, n=name: self.set_look(theme=n))
            group.addAction(action)
            self._theme_actions[name] = action
        lang.action(view, "Night hours...", self.choose_night_hours)
        view.addSeparator()
        self._look_actions = {}
        for key, label, tip in (
            ("colorblind", N_("Colour-blind safe colours"),
             N_("Okabe-Ito colours for data and warnings; colour is never the only sign")),
            ("dyslexia", N_("Dyslexia-friendly text"),
             N_("Atkinson Hyperlegible, wider spacing, cream ground in the light theme")),
            ("autoscale", N_("Text follows the window size"),
             N_("Text grows and shrinks with the window, on top of Ctrl+ and Ctrl-")),
            ("reduce_motion", N_("Reduce motion"), N_("No animations; blink steps slower")),
        ):
            action = view.addAction(tr(label))
            action.setCheckable(True)
            action.setToolTip(tr(tip))
            action.triggered.connect(lambda checked, k=key: self.set_look(**{k: checked}))
            self._look_actions[key] = action
        fonts = view.addMenu(tr("Dyslexia font"))
        self._font_actions = {}
        group = QtGui.QActionGroup(self)
        for name, label in (("atkinson", "Atkinson Hyperlegible"),
                            ("opendyslexic", "OpenDyslexic")):
            action = fonts.addAction(label)
            action.setCheckable(True)
            action.triggered.connect(lambda _=False, n=name: self.set_look(dyslexia_font=n))
            group.addAction(action)
            self._font_actions[name] = action
        view.addSeparator()
        lang.action(view, "Larger text  (Ctrl+)", lambda: self.zoom_text(+1))
        lang.action(view, "Smaller text  (Ctrl-)", lambda: self.zoom_text(-1))
        lang.action(view, "Normal text  (Ctrl+0)", lambda: self.set_text_scale(1.0))
        view.addSeparator()
        # Each language in its own words: whoever cannot read the one shown
        # can still find theirs.
        languages = view.addMenu("🌐 " + tr("Language") + " · Idioma")
        self._language_actions = {}
        group = QtGui.QActionGroup(self)
        for code, label in (("system", tr("Follow the system")), *lang.NAMES.items()):
            action = languages.addAction(label)
            action.setCheckable(True)
            action.triggered.connect(lambda _=False, c=code: self.set_language(c))
            group.addAction(action)
            self._language_actions[code] = action
        view.addSeparator()
        lang.action(view, "Where these choices are kept", self._show_preferences_file)
        self._sync_menus()

    def _build_panels_menu(self) -> None:
        """Every panel by name, so a closed one can always be brought back,
        and the way to put them all where they started."""
        panels = self.menuBar().addMenu(tr("&Panels"))
        for dock in self.findChildren(QtWidgets.QDockWidget):
            action = dock.toggleViewAction()
            if dock is getattr(self, "tasks_dock", None):
                action.setText(tr("Tasks (the package tree)"))
                action.setShortcut(QtGui.QKeySequence("Ctrl+T"))
            if dock is getattr(self, "session_dock", None):
                action.setText(tr("Command line (the hw> prompt)"))
            if dock is getattr(self, "files_dock", None):
                action.setText(tr("Files (the text editor)"))
            if dock is getattr(self, "docs_dock", None):
                action.setText(tr("Documentation (F1)"))
            if dock is getattr(self, "keys_dock", None):
                action.setText(tr("Keys (what works on the image now)"))
                action.setShortcut(QtGui.QKeySequence("F2"))
            panels.addAction(action)
        lang.action(panels, "Go to the prompt", self.go_to_prompt, "Ctrl+L")
        panels.addSeparator()
        lang.action(panels, "Put the panels back  (Ctrl+Shift+R)", self.reset_layout)

        # Help last, where every application keeps it.
        helping = self.menuBar().addMenu(tr("&Help"))
        lang.action(helping, "Documentation", lambda: self.show_docs("index.html"), "F1")
        lang.action(helping, "Documentation in the browser",
                    lambda: self.docs.open_in_browser())
        lang.action(helping, "The sample night (try the examples)",
                    lambda: self.show_docs("start/sample.html"))

    def _sync_menus(self) -> None:
        if not hasattr(self, "_theme_actions"):
            return
        prefs = theme.current().preferences
        for name, action in self._theme_actions.items():
            action.setChecked(prefs.theme == name)
        for key, action in self._look_actions.items():
            action.setChecked(bool(getattr(prefs, key)))
        for name, action in self._font_actions.items():
            action.setChecked(prefs.dyslexia_font == name)
        for code, action in getattr(self, "_language_actions", {}).items():
            action.setChecked(prefs.language == code)

    def set_look(self, **changes) -> None:
        """Change the look (theme, colorblind, dyslexia, ...) and say so."""
        theme.update(**changes)
        words = ", ".join(f"{k} {'on' if v is True else 'off' if v is False else v}"
                          for k, v in changes.items())
        self.log(f"view: {words}  (saved in {theme.Preferences.path()})")

    def choose_night_hours(self) -> None:
        """When the theme 'by the hour' turns dark and light again."""
        prefs = theme.current().preferences
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(tr("Night hours"))
        form = QtWidgets.QFormLayout(dialog)
        edits = {}
        for name, label in (("night_from", N_("Dark from")), ("day_from", N_("Light from"))):
            edit = QtWidgets.QTimeEdit(QtCore.QTime.fromString(getattr(prefs, name), "HH:mm"))
            edit.setDisplayFormat("HH:mm")
            form.addRow(tr(label), edit)
            edits[name] = edit
        note = QtWidgets.QLabel(tr("Used when the theme is 'By the hour'; local time."))
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        self.set_look(**{name: edit.time().toString("HH:mm") for name, edit in edits.items()})
        theme.tick()

    def set_language(self, choice: str) -> None:
        """Speak another language: the menus made again, the bound texts set again,
        the keys and the documentation in it."""
        lang.switch(choice)
        self.retranslate()
        name = lang.NAMES.get(choice) or tr("the system's")
        self.log(lang.trf("language: {0}  (saved in {1})", name, theme.Preferences.path()))

    def retranslate(self) -> None:
        self.menuBar().clear()
        self._build_menus()
        self._build_panels_menu()
        self._refresh_keys()
        if hasattr(self, "docs"):
            self.docs.retranslate()
        if hasattr(self, "browser") and hasattr(self.browser, "retranslate"):
            self.browser.retranslate()

    def _show_preferences_file(self) -> None:
        path = theme.Preferences.path()
        self.log(f"view choices are kept in {path}"
                 + ("" if path.exists() else " (written the first time one changes)"))

    # ------------------------------------------------------------ export

    def rendered(self, frame: Frame | None = None) -> np.ndarray:
        """The current frame as shown -- scale, stretch, colours -- rows top
        down: what the window draws and what `harwood impicture` writes."""
        frame = frame or self.frames[self.current]
        kind, table = frame.stretch(self.stretch_box.currentText())
        return render.rgb(frame.data, kind=kind, colormap=self.cmap_box.currentText(),
                          window=frame.limits(self.scale_box.currentText()), table=table)

    def _save_dialog(self, title: str, stem: str, formats: list[tuple[str, str]]):
        filters = ";;".join(f"{label} (*.{ext})" for label, ext in formats)
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(
            self, title, f"{stem}.{formats[0][1]}", filters)
        if not path:
            return None
        from pathlib import Path

        target = Path(path)
        if not target.suffix:
            ext = next((e for label, e in formats if chosen.startswith(label)),
                       formats[0][1])
            target = target.with_suffix(f".{ext}")
        return target

    IMAGE_FORMATS = [("PNG", "png"), ("JPEG", "jpg"), ("TIFF", "tif"), ("WebP", "webp")]

    def export_image(self, path=None) -> object:
        """The whole frame at its own resolution, as stretched -- no marks."""
        frame = self.frames.get(self.current)
        if frame is None:
            self.log("  nothing to export: load an image first (display obj.fits)")
            return None
        from pathlib import Path

        stem = Path(frame.name).stem.split("[")[0] or "image"
        target = Path(path) if path else self._save_dialog("Export image", stem,
                                                          self.IMAGE_FORMATS)
        if target is None:
            return None
        from .png import save_rgb

        saved = save_rgb(self.rendered(frame), target)
        scale = self.scale_box.currentText()
        kind, _ = frame.stretch(self.stretch_box.currentText())
        low, high = frame.limits(scale)
        limits = f"--z1 {low:g} --z2 {high:g}" if scale == FIXED else f"--scale {scale}"
        lutfile = " --lutfile <the display's lutfile>" if kind == "user" else ""
        self.log(f"  exported {frame.name} -> {saved}  ({scale}, "
                 f"{kind}, {self.cmap_box.currentText()})"
                 f"  -- the same as: harwood impicture '{frame.name}' {saved.name} "
                 f"{limits} --stretch {kind}{lutfile} "
                 f"--colormap {self.cmap_box.currentText()}")
        return saved

    def export_view(self, path=None) -> object:
        """What is on screen: the visible region, with apertures and marks."""
        from pathlib import Path

        target = Path(path) if path else self._save_dialog("Export view", "view",
                                                          self.IMAGE_FORMATS)
        if target is None:
            return None
        picture = self.graphics.grab()
        if not picture.save(str(target)):
            self.log(f"  could not write {target}: is the folder writable?")
            return None
        self.log(f"  exported the view -> {target}")
        return target

    PLOT_FORMATS = [("PNG", "png"), ("SVG", "svg"), ("PDF", "pdf"), ("CSV data", "csv")]

    def export_plot(self, path=None, widget=None, stem: str = "plot") -> object:
        """The examine plot (or another), as a picture or as its numbers."""
        from pathlib import Path

        plot = widget or self.plot
        target = Path(path) if path else self._save_dialog("Export plot", stem,
                                                          self.PLOT_FORMATS)
        if target is None:
            return None
        save_plot(plot, target)
        self.log(f"  exported the plot -> {target}")
        return target

    def _build_toolbar(self) -> None:
        bar = QtWidgets.QToolBar()
        bar.setObjectName("tools")
        bar.setMovable(False)
        self.addToolBar(bar)

        self.frame_box = self._combo(bar, N_("frame"), [], self._frame_changed, width=230)
        # Beside it: the frame before and after, and the bin -- off the display, the
        # file untouched. Words in the tooltips; the signs are the usual ones.
        self.frame_buttons = {}
        for name, text, slot, tip in (
                ("prev", "◀", lambda: self._step_frame(-1),
                 N_("The frame before  (p over the image)")),
                ("next", "▶", lambda: self._step_frame(+1),
                 N_("The frame after  (n over the image)")),
                ("delete", "🗑", lambda: self.delete_frame(),
                 N_("Take this frame off the display (the file is not touched)"))):
            button = QtWidgets.QToolButton()
            button.setText(text)
            button.setObjectName(f"frame-{name}")
            lang.bind(button, "setToolTip", tip)
            lang.bind(button, "setAccessibleName", tip)
            button.clicked.connect(slot)
            bar.addWidget(button)
            self.frame_buttons[name] = button
        self._sync_frame_buttons()
        self.scale_box = self._combo(bar, N_("scale"), ["zscale", "minmax", "99.5%", FIXED],
                                     self._redraw)
        self.stretch_box = self._combo(bar, N_("stretch"), list(render.STRETCHES),
                                       self._redraw)
        self.cmap_box = self._combo(bar, N_("colours"), list(COLORMAPS), self._redraw)

        bar.addSeparator()
        for label, slot, tip in (
            (N_("blink"), self._toggle_blink, N_("Alternate between loaded frames")),
            (N_("tile"), self._tile, N_("Show every frame side by side")),
            (N_("header"), self._show_header, N_("Show this frame's FITS header")),
            (N_("regions"), self._clear_marks, N_("Clear the overlays on this frame")),
            ("A-", lambda: self.zoom_text(-1), N_("Smaller text  (Ctrl-)")),
            ("A+", lambda: self.zoom_text(+1), N_("Larger text  (Ctrl+)")),
            (N_("reset"), self.reset_layout,
             N_("Put the panels back where they started  (Ctrl+Shift+R)")),
        ):
            action = lang.bind(QtGui.QAction(self), "setText", label)
            lang.bind(action, "setToolTip", tip)
            action.triggered.connect(slot)
            bar.addAction(action)

    def _combo(self, bar, label, items, slot, width=110):
        name = lang.bind(QtWidgets.QLabel(), "setText", label)
        name.setContentsMargins(4, 0, 4, 0)
        bar.addWidget(name)
        box = QtWidgets.QComboBox()
        box.addItems(items)
        box.setFixedWidth(width)
        # Remembered with the width it was given, so a text scale multiplies
        # the original rather than compounding on the last scale.
        self._fixed_widths.append((box, width))
        box.currentTextChanged.connect(lambda *_: slot())
        bar.addWidget(box)
        return box

    def _build_image(self) -> None:
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground(_c().ground)
        self.view = self.graphics.addViewBox()
        self.view.setAspectLocked(True)
        self.view.setMenuEnabled(False)
        self.image_item = pg.ImageItem()
        self.view.addItem(self.image_item)
        # The DQ layer sits between the pixels and the marks; D hides it.
        self.dq_item = pg.ImageItem()
        self.dq_item.setZValue(1)
        self.view.addItem(self.dq_item)
        self.show_dq = True
        self.overlay = pg.ItemGroup()
        self.overlay.setZValue(2)
        self.view.addItem(self.overlay)

        self.graphics.scene().sigMouseMoved.connect(self._mouse_moved)
        self.graphics.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.graphics.installEventFilter(self)

        # The middle of the window holds the image and every graph, in tabs:
        # a new plot is a new tab, never a window of its own to lose behind
        # this one. The bar only appears once there is something to choose.
        from .views import Views

        self.views = Views()
        self.views.setDocumentMode(True)
        self.views.setTabsClosable(True)
        self.views.setTabBarAutoHide(True)
        self.views.addTab(self.graphics, tr("Image"))
        lang.bind(self.views, "setTabText", "Image", 0)
        bar = self.views.tabBar()
        for side in (QtWidgets.QTabBar.ButtonPosition.LeftSide,
                     QtWidgets.QTabBar.ButtonPosition.RightSide):
            bar.setTabButton(0, side, None)     # the image is always there
        self.views.tabCloseRequested.connect(self._close_tab)
        self.views.currentChanged.connect(self._view_changed)
        # Under the tabs, for the image and every graph: the cursor's helpers
        self.cursor_boxes: dict[str, Any] = {}
        for name, text, tip in CURSOR_HELPERS:
            box = lang.bind(QtWidgets.QCheckBox(), "setText", text)
            lang.bind(box, "setToolTip", tip)
            box.setChecked(crosshair.on(name))
            box.toggled.connect(lambda value, n=name: crosshair.set_option(n, value))
            self.views.add_option(box)
            self.cursor_boxes[name] = box
        self.cross_box = self.cursor_boxes["cross"]
        theme.on_change(self._cursor_boxes_follow, owner=self.cross_box)
        self._cursor_boxes_follow()
        crosshair.attach(self.graphics, image=self._cursor_image, image_box=self.view)
        self.save_button = QtWidgets.QToolButton()
        self.save_button.setObjectName("save")
        lang.bind(self.save_button, "setText", "💾  Save")
        lang.bind(self.save_button, "setToolTip",
                  "Save what is in view: the image (as displayed, or with its marks), "
                  "or the graph (PNG, SVG, PDF or its numbers as CSV)  (Ctrl+S)")
        self.save_button.clicked.connect(self.save_current)
        self.views.add_action(self.save_button)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+S"), self, activated=self.save_current)
        #: the panels a task is waiting on, and the tab each was opened from
        self._waiting: dict[Any, Any] = {}
        self._keys_were_shown = True
        self.setCentralWidget(self.views)

    def _build_tasks(self) -> None:
        """The click-only way in: IRAF's package tree and a form per task,
        on the left. Everything it runs goes through run_line, like the
        prompt, so the session shows it as if it had been typed."""
        from .browser import TaskBrowser

        self.browser = TaskBrowser(self.run_line, current_image=self._shown_file)
        self.browser.to_prompt.connect(self._to_prompt)
        self.browser.manual.connect(self._docs_for_task)
        self.tasks_dock = lang.bind(QtWidgets.QDockWidget(), "setWindowTitle", "Tasks")
        self.tasks_dock.setObjectName("tasks")
        self.tasks_dock.setWidget(self.browser)
        self.tasks_dock.setMinimumWidth(280)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.tasks_dock)
        self.resizeDocks([self.tasks_dock], [360], QtCore.Qt.Orientation.Horizontal)

    def _shown_file(self) -> str:
        """The frame on display, when it came from a file that is still there."""
        frame = self.frames.get(self.current)
        if frame is None or not frame.name:
            return ""
        if not (frame.folder / frame.name.split("[", 1)[0]).is_file():
            return ""
        # Its name is as it was typed; `cd` may have moved on since.
        return frame.name if frame.folder == Path.cwd() else str(frame.folder / frame.name)

    def _to_prompt(self, line: str) -> None:
        """A form's command, put at the prompt to be changed by hand."""
        if line.startswith("harwood "):
            line = line[len("harwood "):]
        self.prompt.setText(line)
        self.prompt.setFocus()

    def _build_examine(self) -> None:
        dock = lang.bind(QtWidgets.QDockWidget(), "setWindowTitle", "Examine")
        dock.setObjectName("examine")
        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(6)

        self.plot = pg.PlotWidget()
        self.plot.setBackground(_c().ground)
        self.plot.showGrid(x=False, y=False)
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).setPen(pg.mkPen(_c().line))
            self.plot.getAxis(axis).setTextPen(pg.mkPen(_c().muted))
        self.plot.setTitle(tr("nothing examined yet"), color=_c().muted, size="10pt")
        layout.addWidget(self.plot, stretch=1)

        self.readout = lang.bind(QtWidgets.QLabel(), "setText", "press r over a star")
        self.readout.setObjectName("readout")
        self.readout.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.readout)

        dock.setWidget(body)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.examine_dock = dock

    def _build_keys(self) -> None:
        """The keys that work on the image now, always in view (F2)."""
        dock = lang.bind(QtWidgets.QDockWidget(), "setWindowTitle", "Keys")
        dock.setObjectName("keys")
        self.key_guide = keyguide.KeyGuide()
        dock.setWidget(self.key_guide)
        # Under the image, the width of the window, above the command line:
        # a strip to glance down at, not a list to scroll.
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.keys_dock = dock
        #: (task, its keys) while a task holds the lower case ones
        self._task_keys: tuple[str, Any] | None = None
        self._refresh_keys()

    def set_task_keys(self, task: str | None, keys: Any = None) -> None:
        """A task takes the lower case keys (tvmark, phot's cursor mode), or
        gives them back with None; the Keys panel follows."""
        self._task_keys = (task, keys) if task else None
        self._refresh_keys()

    def _refresh_keys(self) -> None:
        if not hasattr(self, "key_guide"):
            return
        frame = self.frames.get(self.current)
        if self._task_keys is not None:
            task, keys = self._task_keys
            title = lang.trf("{0}: the keys at the cursor", task)
            first = (lang.trf("{0} (lower case)", task), keys)
        elif frame is not None:
            title = lang.trf("{0}: the keys at the cursor", "imexamine")
            first = (tr("measure (lower case)"),
                     {**examine.KEYS, "q": "end imexamine, when it runs as a task"})
        else:
            title = tr("Display an image to measure it")
            first = (tr("measure, once an image is shown"), examine.KEYS)
        legend = []
        if frame is not None and frame.quality is not None:
            bits = frame.quality.astype(np.int64)
            for bit, name in dq.NAMES.items():
                count = int(np.count_nonzero(bits & bit))
                if count:
                    legend.append((getattr(_c(), DQ_COLOURS[bit]), name,
                                   f"{count} px" + ("" if self.show_dq else tr(", hidden"))))
        changed = title != self.key_guide.title
        self.key_guide.show_keys(title, [first,
                                         (tr("the window (upper case)"), keyguide.WINDOW),
                                         (tr("the mouse"), keyguide.MOUSE)], legend)
        if changed and hasattr(self, "session_dock") and self.keys_dock.isVisible():
            # A new set of keys gets the height it needs; between changes the
            # strip keeps whatever height it was dragged to.
            self.resizeDocks([self.keys_dock], [self.key_guide.wanted_height()],
                             QtCore.Qt.Orientation.Vertical)

    def _build_params(self) -> None:
        """The parameter editor, section 5: it explains rather than just accepts."""
        dock = lang.bind(QtWidgets.QDockWidget(), "setWindowTitle", "Parameters · rimexam")
        dock.setObjectName("parameters")
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        body = QtWidgets.QWidget()
        form = QtWidgets.QVBoxLayout(body)
        form.setContentsMargins(8, 6, 8, 8)
        form.setSpacing(2)

        self.param_widgets: dict[str, QtWidgets.QWidget] = {}
        fields = [
            ("radius", "5", "Aperture radius: summed for the flux, used for "
                            "centring, and fitted for the FWHM. r and a widen "
                            "it to three times the direct FWHM, as IRAF does."),
            ("buffer", "5", "Gap between the aperture and the sky annulus, so "
                            "the star's own wings stay out of its sky."),
            ("width", "5", "Width of the annulus used to estimate the sky."),
            ("rplot", "8", "How far out the radial profile is drawn. Drawing "
                           "only; the measurement uses the radius."),
        ]
        for name, default, explanation in fields:
            row = QtWidgets.QHBoxLayout()
            label = QtWidgets.QLabel(name)
            label.setObjectName("param")
            label.setFixedWidth(62)
            self._param_labels.append(label)
            edit = QtWidgets.QLineEdit(default)
            edit.setValidator(QtGui.QDoubleValidator(0.1, 500.0, 2))
            edit.editingFinished.connect(self._params_changed)
            row.addWidget(label)
            row.addWidget(edit)
            form.addLayout(row)
            hint = _hint(explanation)
            self._hints.append((hint, explanation))
            form.addWidget(hint)
            self.param_widgets[name] = edit

        row = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel("fittype")
        label.setObjectName("param")
        label.setFixedWidth(62)
        self._param_labels.append(label)
        box = QtWidgets.QComboBox()
        box.addItems(["gaussian", "moffat"])
        box.setCurrentText("moffat")
        box.currentTextChanged.connect(lambda *_: self._params_changed())
        row.addWidget(label)
        row.addWidget(box)
        form.addLayout(row)
        explanation = ("Profile fitted to measure the FWHM. Moffat has wings; "
                       "it fits real seeing better than a gaussian.")
        hint = _hint(explanation)
        self._hints.append((hint, explanation))
        form.addWidget(hint)
        self.param_widgets["fittype"] = box
        form.addStretch(1)

        scroll.setWidget(body)
        dock.setWidget(scroll)
        # A minimum, not a fixed width: 300 was wide enough that the image
        # could not be given the room on a small screen. The scroll area
        # handles the rest.
        dock.setMinimumWidth(220)
        self.params_dock = dock
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.resizeDocks([self.examine_dock, dock], [420, 300], QtCore.Qt.Orientation.Vertical)

    def open_panel(self, panel, title: str) -> None:
        """A panel a task opens: a new tab beside the image, brought forward."""
        self._waiting[panel] = self.views.currentWidget()
        index = self.views.addTab(panel, title)
        crosshair.attach_all(panel)
        self._route_export(panel)
        self.views.setTabToolTip(index, title)
        self.views.setCurrentIndex(index)
        panel.setFocus()
        self.log(lang.trf("  {0} opened; press q there when you are done", title))

    # ------------------------------------------------------------ saving

    def _plot_of(self, panel):
        """The graph a tab shows: its pyqtgraph view (the first, if several)."""
        if isinstance(panel, pg.GraphicsView):
            return panel
        found = panel.findChildren(pg.PlotWidget) or panel.findChildren(pg.GraphicsView)
        return found[0] if found else None

    def save_current(self) -> None:
        """The save button: what the current tab shows. The image asks which of
        its two pictures; a graph is saved at once. The dialog is the desktop's,
        and closes; what was written is said in the strip, which clears itself."""
        panel = self.views.currentWidget()
        if panel is self.graphics:
            if not self.frames:
                self.views.notice(tr("nothing to save: load an image first"))
                return
            menu = QtWidgets.QMenu(self)
            lang.action(menu, "Image as displayed (its own pixels)...",
                        lambda: self._saved(self.export_image()))
            lang.action(menu, "The view, with its marks...",
                        lambda: self._saved(self.export_view()))
            menu.exec(self.save_button.mapToGlobal(
                QtCore.QPoint(0, self.save_button.height())))
            return
        if hasattr(panel, "save_picture"):
            self._saved(panel.save_picture(self))
            return
        plot = self._plot_of(panel)
        if plot is None:
            self.views.notice(tr("nothing here to save"))
            return
        title = self.views.tabText(self.views.currentIndex())
        stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in title).strip("_")
        self._saved(self.export_plot(widget=plot, stem=stem or "plot"))

    def _saved(self, path) -> None:
        if path:
            self.views.notice("✓  " + lang.trf("saved: {0}", Path(path).name))

    def _route_export(self, panel) -> None:
        """pyqtgraph's own right-click "Export..." opens a dialog of its own that
        stays open and is not the window's look: it saves through the window's
        instead."""
        views = [panel] if isinstance(panel, pg.GraphicsView) else \
            panel.findChildren(pg.GraphicsView)
        for view in views:
            actions = getattr(view.scene(), "contextMenu", None)
            if not actions:
                continue
            action = actions[0]
            with contextlib.suppress(RuntimeError, TypeError):
                action.triggered.disconnect()
            action.setText(tr("Save..."))
            action.triggered.connect(lambda _=False, v=view: self._saved(
                self.export_plot(widget=v, stem="plot")))

    def show_figure(self, path) -> Any:
        """A picture (.eps, .ps, .pdf, .png, .svg...) in a tab of its own, brought
        forward; the same file again is the same tab, drawn afresh."""
        from .figure_panel import FigurePanel

        path = Path(path)
        panel = FigurePanel(path)
        for index in range(1, self.views.count()):
            old = self.views.widget(index)
            if isinstance(old, FigurePanel) and old.path.resolve() == path.resolve():
                self.close_panel(old)
                break
        self.add_kept_panel(panel, path.name)
        self.views.setCurrentWidget(panel)
        panel.setFocus()
        self.log(lang.trf("  {0} opened in a tab of its own", path.name))
        return panel

    def add_kept_panel(self, panel, title: str) -> None:
        """A tab no task waits on (a session's graph, put back)."""
        index = self.views.addTab(panel, title)
        crosshair.attach_all(panel)
        self._route_export(panel)
        self.views.setTabToolTip(index, title)

    # ------------------------------------------------------------ the session

    def begin_session(self) -> None:
        """harwood gui: the session is kept when the window closes, and every two
        minutes meanwhile."""
        from . import session

        self.keeps_session = True
        self._autosave.start(session.AUTOSAVE_MS)

    def _save_session(self) -> None:
        if not self.keeps_session:
            return
        from . import session

        try:
            session.save(self)
        except Exception as error:  # noqa: BLE001 -- the window goes on regardless
            self.statusBar().showMessage(
                lang.trf("the session could not be kept: {0}", error), 8000)

    def _sync_session_menu(self) -> None:
        from . import session

        self._restore_action.setEnabled(
            session.summary(session.previous_folder()) is not None)

    def _clear_session(self) -> bool:
        """Everything closed: frames, graph tabs, text files, measurements, the
        record. False when a task is still waiting on a tab."""
        if self._waiting or self._beside_running:
            self.log(tr("  a task is still running; finish it first (q in its tab)"))
            return False
        for index in range(self.views.count() - 1, 0, -1):
            self.close_panel(self.views.widget(index))
        for tab in list(self.files.files()):
            tab.document().setModified(False)
        self.files.close_all()
        self.frames.clear()
        self._session_frames = {}
        self.frame_box.clear()
        self.image_item.clear()
        self.dq_item.clear()
        for item in list(self.overlay.childItems()):
            self.view.scene().removeItem(item)
        self.measurements.clear()
        self.plot.clear()
        self.session.clear()
        self.prompt.clear()
        return True

    def new_session(self) -> None:
        """File > New session: this one kept as the previous, and a clean window."""
        from . import session

        if self.keeps_session:
            self._save_session()
        if not self._clear_session():
            return
        if self.keeps_session:
            session.set_aside()
        self.log(tr("New session. File > Restore previous session brings the last one "
                    "back."))

    def restore_previous(self) -> None:
        """File > Restore previous session: the session set aside, put back."""
        from . import session

        where = session.previous_folder()
        if session.summary(where) is None:
            self.log(tr("  there is no previous session to restore"))
            return
        if not self._clear_session():
            return
        self.restore_from(where)

    def restore_from(self, where=None) -> None:
        from . import session

        meta = session.summary(where)
        notes = session.restore(self, where)
        self.log(lang.trf("Session of {0} restored, in {1}", meta.get("when", "?"),
                          Path.cwd()))
        for note in notes:
            self.log("  " + note)

    def finish_panel(self, panel) -> None:
        """The task has what it wanted from the panel. A graph stays as a tab
        to look back at, closed with its x. A fit that was a step in a task
        goes, and the view returns to where it was, or a run with one fit per
        aperture would leave a row of finished dialogues behind."""
        came_from = self._waiting.pop(panel, None)
        if getattr(panel, "keep_after_quit", False):
            return
        self.close_panel(panel)
        if came_from is not None and self.views.indexOf(came_from) >= 0:
            self.views.setCurrentWidget(came_from)

    def _close_tab(self, index: int) -> None:
        panel = self.views.widget(index)
        if panel is self.graphics:
            return
        if panel in self._waiting:
            # Closing what a task is waiting on is the same as q there.
            panel.keep_after_quit = False
            panel.finished.emit()
            return
        self.close_panel(panel)

    def _cursor_boxes_follow(self) -> None:
        """The boxes as the preferences are; the image's helpers only over the
        image, the values on the axes only with the cross."""
        on_image = self.views.currentWidget() is self.graphics
        for name, box in self.cursor_boxes.items():
            if box.isChecked() != crosshair.on(name):
                box.setChecked(crosshair.on(name))
            if name in crosshair.IMAGE_ONLY:
                box.setVisible(on_image)
        self.cursor_boxes["axes"].setEnabled(crosshair.on("cross"))

    def _cursor_image(self):
        """What the image's cursor helpers need: the pixels shown and imexamine's
        radius, buffer and width as the panel has them."""
        frame = self.frames.get(self.current)
        if frame is None or frame.data is None or np.ndim(frame.data) != 2:
            return None
        params = self._read_params()
        return frame.data, params["radius"], params["buffer"], params["width"]

    def _view_changed(self, index: int) -> None:
        """Focus goes with the tab, so its keys work at once. The Keys strip
        speaks of the image, and each panel lists its own: it steps aside."""
        panel = self.views.widget(index)
        if panel is None:
            return
        if hasattr(self, "cursor_boxes"):
            self._cursor_boxes_follow()
        panel.setFocus()
        if not hasattr(self, "keys_dock"):
            return
        # The command line keeps its height either way: what the Keys strip
        # gives up goes to the graph, which is what wanted the room.
        session = getattr(self, "session_dock", None)
        height = session.height() if session is not None else 0
        if panel is self.graphics:
            self.keys_dock.setVisible(self._keys_were_shown)
            self._refresh_keys()
        elif not self.keys_dock.isHidden():
            self._keys_were_shown = True
            self.keys_dock.hide()
        if session is not None and not session.isHidden():
            self.resizeDocks([session], [height], QtCore.Qt.Orientation.Vertical)

    def _step_view(self, step: int) -> None:
        count = self.views.count()
        self.views.setCurrentIndex((self.views.currentIndex() + step) % count)

    def _build_files(self) -> None:
        """The text editor: lists, coordinates, tables, several in tabs. Beside
        the panels at the bottom, out of sight until a file is opened."""
        from .files import FileEditor

        self.files = FileEditor(open_shortcut=False)    # Ctrl+O is the File menu's
        self.files.said.connect(self.log)
        self.files_dock = lang.bind(QtWidgets.QDockWidget(), "setWindowTitle", "Files")
        self.files_dock.setObjectName("files")
        self.files_dock.setWidget(self.files)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self.files_dock)
        self.files_dock.hide()

    def _build_docs(self) -> None:
        """The documentation: the built site, beside the panels at the bottom,
        out of sight until asked for (F1, Help, `docs` at the prompt)."""
        from .docs import DocsPanel

        self.docs = DocsPanel()
        self.docs_dock = lang.bind(QtWidgets.QDockWidget(), "setWindowTitle", "Documentation")
        self.docs_dock.setObjectName("docs")
        self.docs_dock.setWidget(self.docs)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self.docs_dock)
        self.tabifyDockWidget(self.files_dock, self.docs_dock)
        self.docs_dock.hide()
        self._docs_placed = False

    def show_docs(self, url: str = "index.html") -> None:
        """A page of the documentation, in the window (or the browser, if this
        installation cannot show web pages)."""
        from .docs import available

        if available():
            if not self.docs_dock.isVisible() and not self._docs_placed:
                # The first time, a window of its own beside this one, big enough
                # to read: squeezed into a corner of the panels it is no use. It
                # is still a panel -- drag it back in, or onto another to tab it.
                self._docs_placed = True
                self.docs_dock.setFloating(True)
                frame = self.frameGeometry()
                self.docs_dock.resize(int(frame.width() * 0.62), int(frame.height() * 0.85))
                self.docs_dock.move(frame.x() + int(frame.width() * 0.34),
                                    frame.y() + int(frame.height() * 0.08))
            self.docs_dock.show()
            self.docs_dock.raise_()
        self.docs.show_page(url)

    def _docs_for_task(self, name: str) -> None:
        from ..docsite import url_for

        self.show_docs(url_for(name))

    def edit_files(self, paths: list[str]) -> None:
        """`edit a.coo b.coo` at the prompt, or File > Open text files."""
        self.files_dock.show()
        self.files_dock.raise_()
        self.resizeDocks([self.files_dock], [420], QtCore.Qt.Orientation.Vertical)
        if paths:
            self.files.open(paths)
        self.files.setFocus()

    def choose_files(self) -> None:
        self.edit_files([])
        self.files.choose()

    def close_panel(self, panel) -> None:
        """The tab goes, and the widget with it, here on the window's thread.
        Let go to Python, a panel caught in a cycle of its own references would
        be taken down whenever the garbage collector came round, from whichever
        thread it ran on, and Qt crashes taking a graph down off its thread.
        What the panel answered stays readable: that is Python's, not Qt's."""
        self._waiting.pop(panel, None)
        index = self.views.indexOf(panel)
        if index >= 0:
            self.views.removeTab(index)
        panel.setParent(None)
        panel.deleteLater()

    def _build_session(self) -> None:
        dock = lang.bind(QtWidgets.QDockWidget(), "setWindowTitle", "Command line")
        dock.setObjectName("session")
        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.session = QtWidgets.QPlainTextEdit()
        self.session.setReadOnly(True)
        self.session.setMaximumBlockCount(4000)
        layout.addWidget(self.session, stretch=1)

        self.clock = QtWidgets.QWidget()
        clock_row = QtWidgets.QHBoxLayout(self.clock)
        clock_row.setContentsMargins(6, 3, 6, 3)
        self.clock_label = QtWidgets.QLabel("")
        self.clock_label.setObjectName("clock")
        self.clock_bar = QtWidgets.QProgressBar()
        self.clock_bar.setTextVisible(False)
        self.clock_bar.setMaximumWidth(220)
        self.clock_bar.setMaximumHeight(10)
        clock_row.addWidget(self.clock_label, stretch=1)
        clock_row.addWidget(self.clock_bar)
        self.clock.hide()
        layout.addWidget(self.clock)

        from .prompt import CommandLine

        self.prompt = CommandLine()
        lang.bind(self.prompt, "setPlaceholderText",
                  "hw>  display obj.fits · imexamine · ccdproc --plan · help phot")
        self.prompt.returnPressed.connect(self._run_command)
        self.prompt.said.connect(lambda text: self.statusBar().showMessage(text, 4000))
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.prompt, stretch=1)
        recall = lang.bind(QtWidgets.QPushButton(), "setText", "🕘 History")
        recall.setObjectName("history")
        lang.bind(recall, "setToolTip", "Search what was typed before, here and in the "
                                        "terminal (Ctrl+R at the prompt)")
        recall.clicked.connect(self._search_history)
        row.addWidget(recall)
        layout.addLayout(row)
        keys = lang.bind(QtWidgets.QLabel(), "setText",
                         "Tab completes · ↑ ↓ walk the history, Ctrl+R searches it · ; "
                         "runs the next command anyway, && only if this one worked")
        keys.setObjectName("hint")
        keys.setWordWrap(True)
        keys.setContentsMargins(4, 2, 4, 2)
        layout.addWidget(keys)

        self.session_dock = dock
        dock.setWidget(body)
        dock.setMinimumHeight(170)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)

    def _build_status(self) -> None:
        self.status = QtWidgets.QLabel("")
        self.statusBar().addWidget(self.status)
        self.statusBar().setSizeGripEnabled(False)

    # ------------------------------------------------------------- frames

    def load(self, data, header=None, frame: int = 1, name: str = "",
             scale: str = "zscale", window: tuple[float, float] | None = None,
             stretch: str | None = None, table: Any = None, quality: Any = None) -> None:
        """Show an image in a frame. With `window`, the limits are those z1
        and z2 (the display task's), listed as "z1 z2" in the scale box;
        with `quality`, its DQ, drawn as a layer D shows and hides."""
        if not self._waiting:
            self.views.setCurrentWidget(self.graphics)
        self.frames[frame] = Frame(data, header, name, window=window, table=table,
                                   quality=quality)
        self.current = frame
        labels = [f"{n}  {f.name}" for n, f in sorted(self.frames.items())]
        self.frame_box.blockSignals(True)
        self.frame_box.clear()
        self.frame_box.addItems(labels)
        self.frame_box.setCurrentText(f"{frame}  {self.frames[frame].name}")
        self.frame_box.blockSignals(False)
        if window is not None:
            scale = FIXED
        for box, value in ((self.scale_box, scale), (self.stretch_box, stretch)):
            if value and value != box.currentText():
                box.blockSignals(True)
                box.setCurrentText(value)
                box.blockSignals(False)

        self._sync_frame_buttons()
        low, high = self.frames[frame].limits(scale)
        how = "" if window is not None else f" --{scale}"
        self.log(f"display '{name}' --frame {frame}{how}", prompt=True)
        self.log(f"  frame {frame} <- {name}   z1={low:g} z2={high:g}")
        self._redraw(reset_view=True)

    def add_markers(self, markers: list[Marker], frame: int | None = None) -> None:
        target = self.frames.get(frame or self.current)
        if target is None:
            return
        target.markers.extend(markers)
        self._redraw()

    def select_frame(self, frame: int) -> None:
        """Show a loaded frame, as if it had been picked in the toolbar."""
        if frame not in self.frames:
            return
        self.current = frame
        self.frame_box.blockSignals(True)
        self.frame_box.setCurrentText(f"{frame}  {self.frames[frame].name}")
        self.frame_box.blockSignals(False)
        self._sync_frame_buttons()
        self._redraw(reset_view=True)

    def _sync_frame_buttons(self) -> None:
        """The arrows with somewhere to go; the bin with something to take off."""
        if not hasattr(self, "frame_buttons"):
            return
        n = len(getattr(self, "frames", {}))
        self.frame_buttons["prev"].setEnabled(n > 1)
        self.frame_buttons["next"].setEnabled(n > 1)
        self.frame_buttons["delete"].setEnabled(n > 0)

    def delete_frame(self, frame: int | None = None) -> None:
        """The bin: the frame off the display -- its file is not touched -- and the
        one beside it shown instead."""
        frame = self.current if frame is None else frame
        if frame not in self.frames:
            return
        name = self.frames.pop(frame).name
        getattr(self, "_session_frames", {}).pop(frame, None)
        self.frame_box.blockSignals(True)
        self.frame_box.clear()
        self.frame_box.addItems([f"{n}  {f.name}" for n, f in sorted(self.frames.items())])
        self.frame_box.blockSignals(False)
        self.log(lang.trf("  frame {0} ({1}) taken off the display; its file is untouched",
                          frame, name))
        if self.frames:
            later = [n for n in sorted(self.frames) if n > frame]
            self.select_frame(later[0] if later else max(self.frames))
        else:
            self.image_item.clear()
            self.dq_item.clear()
            for item in list(self.overlay.childItems()):
                self.view.scene().removeItem(item)
            self._sync_frame_buttons()
            self._refresh_keys()

    def _step_frame(self, direction: int) -> None:
        numbers = sorted(self.frames)
        if len(numbers) < 2:
            self.log("  only one frame is loaded")
            return
        position = numbers.index(self.current) if self.current in numbers else 0
        self.select_frame(numbers[(position + direction) % len(numbers)])
        self.log(f"  frame {self.current}  {self.frames[self.current].name}")

    def _frame_changed(self) -> None:
        text = self.frame_box.currentText()
        if text:
            self.current = int(text.split()[0])
            self._redraw(reset_view=True)

    # ------------------------------------------------------------ drawing

    def _redraw(self, reset_view: bool = False) -> None:
        frame = self.frames.get(self.current)
        if frame is None:
            return
        # The pixels the export writes: render.rgb, turned back bottom up.
        shown = self.rendered(frame)[::-1]
        self.image_item.setImage(shown, autoLevels=False, levels=(0, 255))

        self._draw_dq(frame)
        self._draw_overlay(frame)
        self._refresh_keys()
        if reset_view:
            self.view.autoRange(padding=0.02)

    def _draw_dq(self, frame: Frame) -> None:
        """The flagged pixels in their reason's colour, half transparent; a
        pixel with several reasons takes the first, and the hover text names
        them all."""
        if frame.quality is None or not self.show_dq:
            self.dq_item.clear()
            return
        bits = frame.quality.astype(np.int64)
        rgba = np.zeros(bits.shape + (4,), dtype=np.ubyte)
        for bit in reversed(list(dq.NAMES)):
            hit = (bits & bit) != 0
            if hit.any():
                colour = QtGui.QColor(getattr(_c(), DQ_COLOURS[bit]))
                rgba[hit] = (colour.red(), colour.green(), colour.blue(), 150)
        self.dq_item.setImage(rgba[::-1], autoLevels=False)

    def _draw_overlay(self, frame: Frame) -> None:
        for item in list(self.overlay.childItems()):
            self.view.scene().removeItem(item)
        for marker in frame.markers:
            sx, sy = pixels.to_scene(marker.x, marker.y)
            # A theme token ("accent", "sky") follows the theme; anything
            # else is a colour a task chose and is drawn as given.
            colour = getattr(_c(), marker.colour, marker.colour)
            pen = pg.mkPen(colour, width=1.4)
            r = marker.radius
            if marker.shape == "text":
                text = pg.TextItem(marker.label, color=colour,
                                   anchor=marker.anchor or (0, 1), angle=marker.angle)
                if marker.size:
                    font = QtGui.QFontDatabase.systemFont(
                        QtGui.QFontDatabase.SystemFont.FixedFont)
                    text.setFont(font)
                text.setPos(sx, sy)
                text.setParentItem(self.overlay)
                continue
            if marker.shape == "path":
                path = QtGui.QPainterPath()
                points = [pixels.to_scene(px, py) for px, py in marker.points or ()]
                if points:
                    path.moveTo(float(points[0][0]), float(points[0][1]))
                    for px, py in points[1:]:
                        path.lineTo(float(px), float(py))
                dashed = pg.mkPen(colour, width=1.0)
                style = {2: QtCore.Qt.PenStyle.DashLine, 3: QtCore.Qt.PenStyle.DotLine,
                         4: QtCore.Qt.PenStyle.DashDotLine}.get(marker.ltype)
                if style is not None:
                    dashed.setStyle(style)
                item = QtWidgets.QGraphicsPathItem(path)
                item.setPen(dashed)
                item.setParentItem(self.overlay)
                continue
            if marker.shape == "circle":
                item = QtWidgets.QGraphicsEllipseItem(sx - r, sy - r, 2 * r, 2 * r)
            elif marker.shape in ("plus", "cross", "line"):
                path = QtGui.QPainterPath()
                if marker.shape == "line":
                    ex, ey = pixels.to_scene(marker.x2, marker.y2)
                    path.moveTo(sx, sy)
                    path.lineTo(float(ex), float(ey))
                elif marker.shape == "plus":
                    path.moveTo(sx - r, sy)
                    path.lineTo(sx + r, sy)
                    path.moveTo(sx, sy - r)
                    path.lineTo(sx, sy + r)
                else:
                    path.moveTo(sx - r, sy - r)
                    path.lineTo(sx + r, sy + r)
                    path.moveTo(sx - r, sy + r)
                    path.lineTo(sx + r, sy - r)
                item = QtWidgets.QGraphicsPathItem(path)
            else:
                # rectangle, box, fill, point: radius is half the width, and
                # width the height over the width
                hy = r * (marker.width or 1.0)
                item = QtWidgets.QGraphicsRectItem(sx - r, sy - hy, 2 * r, 2 * hy)
                if marker.shape in ("fill", "point"):
                    item.setBrush(pg.mkBrush(colour))
            item.setPen(pen)
            item.setParentItem(self.overlay)
            if marker.label:
                text = pg.TextItem(marker.label, color=colour, anchor=(0, 1))
                text.setPos(sx + marker.radius, sy + marker.radius)
                text.setParentItem(self.overlay)

    # ------------------------------------------------------------- cursor

    def _mouse_moved(self, position) -> None:
        frame = self.frames.get(self.current)
        if frame is None or not self.view.sceneBoundingRect().contains(position):
            return
        point = self.view.mapSceneToView(position)
        x, y = pixels.from_scene(point.x(), point.y())
        row, col = int(round(y)) - 1, int(round(x)) - 1
        inside = 0 <= row < frame.data.shape[0] and 0 <= col < frame.data.shape[1]
        value = f"{frame.data[row, col]:.1f}" if inside else "-"
        reason = ""
        if inside and frame.quality is not None and frame.quality[row, col]:
            reason = f"    DQ = {dq.describe(int(frame.quality[row, col]))}"

        sky = ""
        if frame.wcs is not None and inside:
            try:
                coord = frame.wcs.pixel_to_world(col, row)
                sky = (f"   a = {coord.ra.to_string(unit='hour', sep=':', precision=2)}"
                       f"   d = {coord.dec.to_string(sep=':', precision=1)}  [ICRS]")
            except Exception:
                sky = ""
        self.status.setText(
            f"  x = {x:8.2f}   y = {y:8.2f}   (1-based)    value = {value:>10}{sky}{reason}"
        )
        self._cursor = (x, y)

    def _key(self, key: str) -> bool:
        """Section 8.4: lower case is the task's, upper case is the window's."""
        frame = self.frames.get(self.current)
        position = getattr(self, "_cursor", None)
        if not key:
            return False

        if key == ":":
            # imexamine's colon commands: typed at the prompt, answered there.
            self.prompt.setFocus()
            self.prompt.setText(":")
            return True
        if self.key_hook is not None and key in self.hook_capitals and position is not None:
            return self.key_hook(key, *position)
        if key.isupper():
            if key == "Z":
                self.view.autoRange(padding=0.02)
                self.log("  [Z] view reset")
                return True
            if key == "D":
                self.show_dq = not self.show_dq
                if frame is not None:
                    self._draw_dq(frame)
                self._refresh_keys()
                self.log(f"  [D] DQ layer {'shown' if self.show_dq else 'hidden'}"
                         + ("" if frame is not None and frame.quality is not None
                            else " -- this frame has no flagged pixel"))
                return True
            return False

        if self.key_hook is not None:
            # A task that owns the keys for now (tvmark): it answers every
            # lower-case key, q included, at the cursor.
            if position is None:
                return False
            return self.key_hook(key, *position)
        if key == "?":
            for name, what in self.key_guide.entries():
                self.log(f"  [{name}] {what}")
            return True
        if key == "q":
            self.examine_done.emit()
            return True
        if key in ("n", "p"):
            self._step_frame(+1 if key == "n" else -1)
            return True
        if frame is None or position is None:
            return False
        if key in examine.KEYS:
            self.examine_at(key, *position)
            return True
        return False

    # ------------------------------------------------------ examine keys

    def configure_examine(self, settings: examine.Settings, logfile_name: str = "") -> None:
        """Take the imexamine task's parameters: the panel shows the four it
        has room for, and the rest are kept here."""
        self.examine_settings = settings
        self.examine_logfile = logfile_name
        for name in ("radius", "buffer", "width", "rplot"):
            self.param_widgets[name].setText(f"{getattr(settings, name):g}")
        self.param_widgets["fittype"].setCurrentText(settings.fittype)
        self._read_params()

    def wait_for_examine(self) -> None:
        """Keep the keys answering until q, or until the window is closed.

        A local event loop rather than the application's: inside `harwood gui`
        the application loop is already running, and the prompt has to come
        back when the task ends rather than when the window does.
        """
        loop = QtCore.QEventLoop()
        self.examine_done.connect(loop.quit)
        try:
            if self.isVisible():
                loop.exec()
        finally:
            self.examine_done.disconnect(loop.quit)

    def closeEvent(self, event) -> None:
        if self._beside_running:
            # The task's thread would be cut off halfway through writing.
            event.ignore()
            self.statusBar().showMessage(f"{self._busy} is still running; close the "
                                         "window when it has finished", 6000)
            return
        if self.keeps_session:
            # kept whole, unsaved text with it: nothing to ask
            self._autosave.stop()
            self._save_session()
        elif not self.files.close_all():        # it asked, and was told to wait
            event.ignore()
            return
        self.examine_done.emit()
        super().closeEvent(event)

    def examine_at(self, key: str, x: float, y: float) -> examine.Result | None:
        """Answer one key at one 1-based position on the current frame."""
        frame = self.frames.get(self.current)
        if frame is None:
            return None
        params = self._read_params()
        settings = self.examine_settings
        for name in ("radius", "buffer", "width", "rplot", "fittype"):
            setattr(settings, name, params[name])
        settings.image, settings.header = frame.name, frame.header
        settings.logname = self.examine_logfile or ""

        if key == "d":
            self._load_another()
            return None
        result = examine.examine(examine.native(frame.data, frame.header), key, x, y,
                                 settings)
        self.measurements.append((frame.name, result))
        for number, text in enumerate(result.line.splitlines()):
            self.log(("  " if number == 0 else "    ") + text)
        if settings.keeplog:
            logfile.write(self.examine_logfile, "imexamine", frame.name,
                          result.line.splitlines())

        if result.plot is not None:
            self._plot(result)
        self._readout(frame, result)
        if result.ok and key in ("r", "a"):
            self._mark_star(frame, result.x, result.y, result.values["radius"], params)
        return result

    def _redraw_examine(self) -> None:
        """A colon command that changes what the last graph shows redraws it, as IRAF's
        autoredraw does."""
        settings = self.examine_settings
        if settings.redraw and settings.graph and settings.last_position:
            settings.redraw = False
            self.examine_at("f", *settings.last_position)

    def _load_another(self) -> None:
        """The d key: IRAF's prompts for an image and a frame, in a dialog."""
        name, chosen = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load the image display", "",
            "Images (*.fits *.fit *.fts *.fits.fz *.fz *.fits.gz *.pl);;"
            "Figures (*.eps *.ps *.pdf *.png *.jpg *.svg);;All (*)")
        if not chosen or not name:
            return
        from ..core.display import is_figure

        if is_figure(name):
            self.show_figure(name)
            return
        frame, accepted = QtWidgets.QInputDialog.getInt(
            self, "Load the image display", "Frame", self.current, 1, 999)
        if not accepted:
            return
        from ..core import display, images

        data, header = images.read(name)
        display.get().show(data, header, frame=frame, name=name)
        self.select_frame(frame)

    def _plot(self, result: examine.Result) -> None:
        plot = result.plot
        if not plot.get("append"):
            self.plot.clear()
        self.plot.setAspectLocked(False)
        self.plot.setTitle(f"imexamine · {result.key} ({plot['title']})", color=_c().ink,
                           size="10pt")
        self.plot.setLabel("bottom", plot["xlabel"], color=_c().muted)
        self.plot.setLabel("left", plot["ylabel"], color=_c().muted)
        if plot["kind"] == "profile":
            self.plot.plot(plot["x"], plot["y"], pen=None, symbol="o", symbolSize=4.5,
                           symbolBrush=pg.mkBrush(_translucent(_c().sky, 200)),
                           symbolPen=pg.mkPen(None))
        elif plot["kind"] == "histogram":
            self.plot.plot(plot["x"], plot["y"], stepMode="center", fillLevel=0,
                           brush=pg.mkBrush(_translucent(_c().sky, 90)),
                           pen=pg.mkPen(_c().sky))
        elif plot["kind"] == "contour":
            z = plot["z"]
            for number, level in enumerate(plot["levels"]):
                curve = pg.IsocurveItem(data=z, level=level,
                                        pen=pg.mkPen(_c().sky if number % 2 else _c().accent))
                curve.setTransform(QtGui.QTransform.fromTranslate(
                    float(plot["x"][0]), float(plot["y"][0])))
                self.plot.addItem(curve)
            self.plot.setAspectLocked(True)
        elif plot["kind"] == "surface":
            for xs, ys in _wireframe(plot):
                self.plot.plot(xs, ys, pen=pg.mkPen(_c().sky, width=1))
        else:
            self.plot.plot(plot["x"], plot["y"], pen=pg.mkPen(_c().sky, width=1))
        if "fit_x" in plot:
            self.plot.plot(plot["fit_x"], plot["fit_y"], pen=pg.mkPen(_c().accent, width=2))

    def _readout(self, frame: Frame, result: examine.Result) -> None:
        v = result.values
        if not result.ok:
            self.readout.setText(result.line.split("  ", 1)[-1])
        elif result.key in ("r", "a"):
            scale = _arcsec_per_pixel(frame)
            seeing = f"  ({v['fwhm'] * scale:.2f}\")" if scale else ""
            fit = self.examine_settings.fittype
            beta = f"   beta {v['beta']:.2f}" if fit == "moffat" else ""
            self.readout.setText(
                f"centre   x= {v['x']:.2f}   y= {v['y']:.2f}   r= {v['radius']:.2f}\n"
                f"FWHM     {v['fwhm']:.2f} px{seeing}   {fit}{beta}\n"
                f"enclosed {v['enclosed']:.2f}   direct {v['direct']:.2f} px\n"
                f"e        {v['e']:.2f}   pa "
                + ("INDEF" if v['pa'] != v['pa'] else f"{v['pa']:.0f}") + "\n"
                f"mag      {v['mag']:.3f}   flux {v['flux']:.1f}\n"
                f"peak     {v['peak']:.1f}   sky {v['sky']:.2f}")
        else:
            self.readout.setText(result.line.split("  ", 1)[-1].replace("  ", "\n", 2))

    def _mark_star(self, frame: Frame, x: float, y: float, radius: float,
                   params: dict) -> None:
        """The aperture actually used -- after the a key widened it -- and the
        sky annulus beyond it."""
        frame.markers = [m for m in frame.markers if m.tag != "examine"]
        frame.markers += [
            Marker(x, y, radius=radius, colour="accent", tag="examine"),
            Marker(x, y, radius=radius + params["buffer"], colour="sky", tag="examine"),
            Marker(x, y, radius=radius + params["buffer"] + params["width"],
                   colour="sky", tag="examine"),
        ]
        self._draw_overlay(frame)

    # ------------------------------------------------------------ toolbar

    def _toggle_blink(self) -> None:
        if self._blink_timer.isActive():
            self._blink_timer.stop()
            self.log("  blink off")
        elif len(self.frames) > 1:
            self._blink_timer.start(700)
            self.log(f"  blink on, {len(self.frames)} frames")
        else:
            self.log("  blink needs more than one frame")

    def _blink_step(self) -> None:
        numbers = sorted(self.frames)
        self.current = numbers[(numbers.index(self.current) + 1) % len(numbers)]
        self.frame_box.blockSignals(True)
        self.frame_box.setCurrentText(f"{self.current}  {self.frames[self.current].name}")
        self.frame_box.blockSignals(False)
        self._redraw()

    def _tile(self) -> None:
        self.log("  tile is not built yet")

    def _show_header(self) -> None:
        frame = self.frames.get(self.current)
        if frame is None or frame.header is None:
            self.log("  no header on this frame")
            return
        self.log(f"  header of {frame.name}:")
        for card in repr(frame.header).splitlines():
            if card.strip():
                self.log(f"    {card}")

    def _clear_marks(self) -> None:
        frame = self.frames.get(self.current)
        if frame is not None:
            frame.markers.clear()
            self._draw_overlay(frame)
            self.log("  overlays cleared")

    # ------------------------------------------------------------ helpers

    def _read_params(self) -> dict:
        values = {}
        for name, widget in self.param_widgets.items():
            if isinstance(widget, QtWidgets.QComboBox):
                values[name] = widget.currentText()
            else:
                try:
                    values[name] = float(widget.text())
                except ValueError:
                    values[name] = self.examine_params[name]
        self.examine_params.update(values)
        return values

    def _params_changed(self) -> None:
        self._read_params()

    def _run_command(self) -> None:
        """Enter at the prompt."""
        if self._busy:
            self.statusBar().showMessage(f"still running {self._busy}; the line "
                                         "stays here until it finishes", 5000)
            return
        line = self.prompt.take()
        if line:
            self.run_line(line)

    def go_to_prompt(self) -> None:
        """Ctrl+L: the command line, open and with the cursor in it."""
        self.session_dock.show()
        self.session_dock.raise_()
        self.prompt.setFocus()

    def _search_history(self) -> None:
        self.prompt.setFocus()
        self.prompt.search_history()

    def run_line(self, line: str) -> tuple[bool, str]:
        """Run a harwood command line in this process; (ok, what it printed).

        The same commands as the shell, because they are the same commands --
        the CLI is invoked directly rather than through a subprocess, so a task
        that opens a panel opens it *here*, and `display` loads into the frame
        you are looking at. The prompt and the task forms both come through
        here, and both show up in the session the same way.

        Several commands on one line (`;`, `&&`, `||`; cli/line.py) run one
        after the other, each shown as it starts, and a command skipped says
        why. ok is the last one's that ran, as in the shell.
        """
        line = line.strip()
        if self._busy:
            # Only reachable from the window while a command runs beside it: a
            # second Run, or Enter at the prompt. One at a time, said plainly.
            self.statusBar().showMessage(f"still running {self._busy}; this waits "
                                         "for it to finish", 5000)
            return False, f"still running {self._busy}\n"
        self._busy = line.split()[0] if line else "a command"
        try:
            return self._run_line(line)
        finally:
            self._busy = ""

    def _run_line(self, line: str) -> tuple[bool, str]:
        import re

        from ..cli import line as command_line

        if re.fullmatch(r"!\s*cd(\s+[^;&|]+)?", line):
            line = line[1:].strip()
        if line.startswith("!"):
            return self._run_shell(line, line[1:])

        try:
            steps = command_line.split(line)
        except ValueError as error:
            self.log(line, prompt=True)
            answer = f"{error} -- {error.fix}" if getattr(error, "fix", "") else str(error)
            self.log("  " + answer)
            return False, answer
        if len(steps) <= 1:
            return self._run_one(steps[0].command) if steps else (True, "")

        self.log(line, prompt=True)
        printed: list[str] = []

        def one(command: str) -> bool:
            if command in ("exit", "quit", "bye"):
                raise _Leave
            ok, text = self._run_one(command, echo="  ▸ ")
            printed.append(text)
            QtWidgets.QApplication.processEvents()   # show each as it finishes
            return ok

        def skipped(note: str) -> None:
            self.log("  ▹ " + note)
            printed.append(note + "\n")

        try:
            ok = command_line.run(line, one, skipped)
        except _Leave:
            self.close()
            return True, "".join(printed)
        return ok, "".join(printed)

    def _run_shell(self, shown: str, cmd: str, echo: str = "") -> tuple[bool, str]:
        import os
        import subprocess

        if echo:
            self.log(echo + shown)
        else:
            self.log(shown, prompt=True)
        proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, "PAGER": "cat"})
        out = proc.stdout or ""
        for text in out.splitlines():
            self.log(text)
        return proc.returncode == 0, out

    def _run_one(self, line: str, echo: str = "") -> tuple[bool, str]:
        """One command, shown in the session as typed (or after `echo`, when
        it is one of several on a line)."""
        import shlex

        from ..cli import line as command_line

        line = line.strip()
        if line.startswith("harwood "):
            line = line[len("harwood "):].lstrip()
        if not line:
            return True, ""
        if command_line.is_shell(line):
            cmd = line[1:] if line.startswith("!") else line
            return self._run_shell(line, cmd, echo=echo)
        if echo:
            self.log(echo + line)
        else:
            self.log(line, prompt=True)

        if line in ("exit", "quit", "bye"):
            self.close()
            return True, ""

        if line.startswith(":") and self.colon_hook is not None:
            answer = self.colon_hook(line)
            if answer:
                self.log("  " + answer)
            self._redraw_examine()
            return True, answer
        if line.startswith(":"):
            try:
                answer = examine.colon(self.examine_settings, line)
            except ValueError as error:
                fix = getattr(error, "fix", "")
                answer = f"{error}" + (f" -- {fix}" if fix else "")
                self.log("  " + answer)
                return False, answer
            self.log("  " + answer)
            return True, answer

        clean_line, out_path, append = command_line.split_redirection(line)
        try:
            arguments = shlex.split(clean_line)
        except ValueError as error:
            self.log(f"  {error} -- unbalanced quotes?")
            return False, f"{error} -- unbalanced quotes?"

        stream = _Stream()
        if _on_window_thread(arguments):
            ok = _invoke(arguments, stream)
        else:
            ok = self._beside(arguments, stream)
        if out_path is not None and ok:
            with open(out_path, "a" if append else "w", encoding="utf-8") as handle:
                handle.write(stream.everything())
            return ok, stream.everything()
        self._flush(stream, final=True)
        return ok, stream.everything()

    def _beside(self, arguments: list[str], stream: _Stream) -> bool:
        """Run a command on a thread of its own and keep the window alive
        meanwhile: drawing, showing what the task prints as it prints it, and
        a clock. The caller still gets the answer only when it is done -- the
        form and a chain of commands wait, exactly as before; the window does
        not.

        The garbage collector runs on whichever thread happens to allocate when
        it is due, and what it finds can be a widget that died in a cycle: taken
        down on the task's thread, Qt crashes. So while the task runs it does not
        start by itself, and the window's clock runs it here instead."""
        import gc
        import threading
        import time

        outcome: dict[str, bool] = {}
        thread = threading.Thread(
            target=lambda: outcome.update(ok=_invoke(arguments, stream)),
            name=f"harwood {arguments[0]}", daemon=True)
        loop = QtCore.QEventLoop()
        tick = QtCore.QTimer()
        tick.setInterval(200)
        started = time.monotonic()

        def check() -> None:
            self._flush(stream)
            self._show_clock(arguments, started)
            _collect_when_due()
            if not thread.is_alive():
                loop.quit()

        tick.timeout.connect(check)
        self._beside_running = True
        collecting = gc.isenabled()
        gc.disable()
        thread.start()
        tick.start()
        try:
            loop.exec()
        finally:
            tick.stop()
            thread.join()
            if collecting:
                gc.enable()
            self._beside_running = False
            self.clock.hide()
        return outcome.get("ok", False)

    def _flush(self, stream: _Stream, final: bool = False) -> None:
        for each in stream.take(final):
            if each.strip():
                self.log(f"  {each}")

    def _show_clock(self, arguments: list[str], started: float) -> None:
        """⏳ ccdproc · 0:12 · about 0:28 left (from 5 earlier runs on this computer)"""
        import time

        from ..core import timing

        elapsed = time.monotonic() - started
        if elapsed < 0.6:              # a quick command never flashes a clock
            return
        running = timing.current
        name = running.task if running else arguments[0]
        expected = running.estimate if running else None
        bar = self.clock_bar
        if self._waiting:
            # A panel is open and the task is waiting for a person: counting
            # that as the task being slow would be the clock telling a lie.
            panel = self.views.tabText(self.views.indexOf(list(self._waiting)[-1]))
            self.clock_label.setText(f"⏸ {name} is waiting for you in {panel}; "
                                     "press q there when you are done")
            bar.hide()
            self.clock.show()
            return
        still = theme.current().preferences.reduce_motion
        if expected and elapsed <= expected.seconds * 1.25 + 2:
            left = max(expected.seconds - elapsed, 0)
            text = (f"⏳ {name} · {timing.clock(elapsed)} · about {timing.clock(left)} "
                    f"left ({expected.basis()})")
            bar.setRange(0, 1000)
            bar.setValue(int(1000 * min(elapsed / max(expected.seconds, 1e-6), 0.99)))
            bar.show()
        else:
            if expected:
                text = (f"⏳ {name} · {timing.clock(elapsed)} · longer than the "
                        f"{timing.about(expected.seconds).removeprefix('about ')} "
                        "it usually takes here")
            elif running:
                text = (f"⏳ {name} · {timing.clock(elapsed)} · no estimate yet: "
                        f"{name} has not finished a run on this computer before")
            else:
                text = f"⏳ {name} · {timing.clock(elapsed)}"
            bar.setRange(0, 0)         # moving, because there is no fraction to show
            bar.setVisible(not still)
        self.clock_label.setText(text)
        self.clock.show()

    def eventFilter(self, obj, event) -> bool:
        """Keys over the image are the examine keys."""
        if event.type() == QtCore.QEvent.Type.KeyPress:
            return self._key(event.text())
        return super().eventFilter(obj, event)

    def log(self, text: str, prompt: bool = False) -> None:
        self.session.appendPlainText(("hw> " if prompt else "") + text)
        height = theme.current().line_height
        if height != 100.0:
            cursor = QtGui.QTextCursor(self.session.document().lastBlock())
            block = QtGui.QTextBlockFormat()
            block.setLineHeight(
                height, QtGui.QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
            cursor.mergeBlockFormat(block)
        self.session.verticalScrollBar().setValue(
            self.session.verticalScrollBar().maximum())


class _Leave(Exception):
    """`exit` among several commands on a line."""


class _Stream:
    """What a command prints, collected from whichever thread prints it and
    handed to the session a line at a time."""

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self._pending = ""
        self._all: list[str] = []

    def write(self, text: str) -> int:
        from ..cli.line import strip_ansi

        shown = strip_ansi(text)        # a console opened in a terminal still colours
        with self._lock:
            self._pending += shown
            self._all.append(shown)
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def take(self, final: bool = False) -> list[str]:
        """The complete lines so far; with `final`, the unfinished one too."""
        with self._lock:
            text, self._pending = self._pending, ""
            if not final and "\n" in text:
                text, self._pending = text.rsplit("\n", 1)
            elif not final:
                text, self._pending = "", text
        return text.splitlines()

    def everything(self) -> str:
        with self._lock:
            return "".join(self._all)


def _collect_when_due() -> None:
    """What the garbage collector would have done by itself by now, done on this
    thread: the older young generation whose count is past its threshold. The
    oldest waits for the task to end, as it mostly would anyway: a full
    collection on a clock tick would be a pause in the window for nothing."""
    import gc

    counts, limits = gc.get_count(), gc.get_threshold()
    for generation in (1, 0):
        if limits[generation] and counts[generation] > limits[generation]:
            gc.collect(generation)
            return


def _on_window_thread(arguments: list[str]) -> bool:
    """Whether a command has to run on the window's thread: one that works in
    the window itself, rather than doing its sums and reporting."""
    from ..core.registry import exists, get_class

    name = next((word for word in arguments if not word.startswith("-")), "")
    if name in ("gui", "edit", "docs", "cd", "pwd"):
        return True
    return exists(name) and get_class(name).needs_window


def _invoke(arguments: list[str], stream: _Stream) -> bool:
    """One command through the CLI itself, its output into `stream`."""
    import contextlib
    import warnings

    import click

    from ..cli.main import SESSION, app

    try:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream), \
                warnings.catch_warnings():
            # A 1987 header writes its date as 01/09/87 and astropy says so
            # every time it is read. It is true and it is not actionable, and
            # a session log full of it is a session log nobody reads.
            warnings.filterwarnings("ignore", message=".*datfix.*")
            warnings.filterwarnings("ignore", message=".*FITSFixedWarning.*")
            app.main(args=arguments, prog_name="harwood", standalone_mode=False,
                     obj=SESSION)
    except click.ClickException as error:
        stream.write(f"{error.format_message()}\n")
        return False
    except click.exceptions.Exit as error:
        return not error.exit_code
    except SystemExit as error:
        return error.code in (None, 0)
    except Exception as error:               # a failure must not end the session
        stream.write(f"{type(error).__name__}: {error}\n")
        return False
    return True


def _hint(text: str) -> QtWidgets.QLabel:
    """An explanation under a field -- section 5: the editor explains, it does
    not merely accept. Sized so it can never be clipped, because a truncated
    explanation is worse than none: it looks like the whole answer."""
    label = QtWidgets.QLabel(text)
    label.setObjectName("hint")
    label.setWordWrap(True)
    policy = QtWidgets.QSizePolicy.Policy
    label.setSizePolicy(policy.Preferred, policy.Minimum)
    _size_hint(label, text, 68)
    return label


def _size_hint(label, text: str, indent: int) -> None:
    """Give a wrapped explanation room for the height it will actually take.

    Recomputed whenever the text scale changes: a height worked out at one
    font size clips the same words at a larger one, and a truncated
    explanation is worse than none because it looks like the whole answer.
    """
    from PySide6 import QtWidgets as _widgets

    label.setContentsMargins(indent, 0, 0, 8)
    available = max(120, label.width() - indent) if label.width() else 240
    metrics = label.fontMetrics()
    rectangle = metrics.boundingRect(
        0, 0, available, 10000,
        int(_widgets.QLabel().alignment()) | 0x1000,      # TextWordWrap
        text)
    label.setMinimumHeight(rectangle.height() + 10)


def _arcsec_per_pixel(frame: Frame) -> float | None:
    if frame.wcs is None:
        return None
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales

        return float(np.mean(proj_plane_pixel_scales(frame.wcs.celestial)) * 3600)
    except Exception:
        return None


def _line_height(edit, percent: float) -> None:
    """Space between the lines of a text pane (wider for the dyslexia mode)."""
    cursor = QtGui.QTextCursor(edit.document())
    cursor.select(QtGui.QTextCursor.SelectionType.Document)
    block = QtGui.QTextBlockFormat()
    proportional = QtGui.QTextBlockFormat.LineHeightTypes.ProportionalHeight.value
    block.setLineHeight(percent, proportional)
    cursor.mergeBlockFormat(block)


def _translucent(colour: str, alpha: int) -> QtGui.QColor:
    value = QtGui.QColor(colour)
    value.setAlpha(alpha)
    return value


def save_plot(plot, path) -> Any:
    """A pyqtgraph plot widget to PNG (at twice its size on screen), SVG or
    PDF (vectors, as drawn), or CSV (its numbers)."""
    from pathlib import Path

    import pyqtgraph.exporters as exporters

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    item = plot.getPlotItem() if hasattr(plot, "getPlotItem") else plot
    suffix = path.suffix.lower()
    if suffix == ".csv":
        exporters.CSVExporter(item).export(str(path))
    elif suffix in (".svg", ".pdf"):
        # The widget drawn onto Qt's own vector devices, at the screen's
        # resolution: at any other one the axes (in points) and the data (in
        # pixels) come apart. pyqtgraph's SVG exporter cannot parse the paths
        # of the Qt it runs on.
        size, dpi = plot.size(), plot.logicalDpiX()
        if suffix == ".svg":
            from PySide6 import QtSvg

            device = QtSvg.QSvgGenerator()
            device.setFileName(str(path))
            device.setSize(size)
            device.setViewBox(QtCore.QRect(QtCore.QPoint(0, 0), size))
            device.setResolution(dpi)
            device.setTitle(path.stem)
        else:
            device = QtGui.QPdfWriter(str(path))
            device.setResolution(dpi)
            inches = QtCore.QSizeF(size.width() / dpi, size.height() / dpi)
            device.setPageSize(QtGui.QPageSize(inches, QtGui.QPageSize.Unit.Inch))
            device.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0))
        painter = QtGui.QPainter(device)
        plot.render(painter)
        painter.end()
    else:
        exporter = exporters.ImageExporter(item)
        exporter.parameters()["width"] = int(item.sceneBoundingRect().width() * 2)
        exporter.export(str(path))
    return path
