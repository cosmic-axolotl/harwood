"""The interactive half of icfit: the keys, the plot, the colon commands.

This is the interaction that the IRAF inventory says is "reused by dozens of tasks",
and it is the single strongest reason a long-time IRAF user can sit down in front of
harwood and work. The keys are IRAF's, w and the /commands too: the graph is drawn
as gtools leaves it (`viewer.gtplot`), and the mouse zooms it besides. `:.` commands
are cursor mode's, which the panel takes (`:.snap file.png` saves the graph).

Nothing is computed here. Every number and every line of text comes from
`core.icfitsession`, held to IRAF's by files of cursor commands and to what IRAF draws
by its graphics metacode. As in IRAF a deletion or a new parameter changes nothing
until f, and q takes the last fit: the line under the plot says when it is out of date.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core import icfit, icfitsession
from . import gtplot, keyguide, theme
from ._qt import on_main
from .theme import palette as _c

HELP = icfitsession.HELP


class IcfitPanel(QtWidgets.QWidget):
    """The fit, the points, and the keys that change them."""

    finished = QtCore.Signal()

    @classmethod
    def on(cls, session: icfitsession.IcfitSession, parent=None) -> IcfitPanel:
        """The panel of a session another has started, as identify's f."""
        return cls(session.x, session.y, parent=parent, session=session)

    def __init__(self, x, y, spec: icfit.FitSpec | None = None, title: str = "icfit",
                 xlabel: str = "x", ylabel: str = "y", parent=None, kind: str = "line",
                 xrange=None, weights=None, session=None) -> None:
        super().__init__(parent)
        self.session = session or icfitsession.IcfitSession(x, y, spec, weights, title, xlabel,
                                                            ylabel, kind, xrange)
        self.help = getattr(self.session, "help", HELP)
        self._cursor = (float(np.mean(x)), float(np.mean(y))) if len(x) else (0.0, 0.0)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.plot = pg.PlotWidget()
        self.plot.setBackground(_c().ground)
        theme.follow(self, [self.plot], lambda: self.redraw())
        for name in ("left", "bottom"):
            axis = self.plot.getAxis(name)
            axis.setPen(pg.mkPen(_c().line))
            axis.setTextPen(pg.mkPen(_c().muted))
            # Without this pyqtgraph factors a power of ten out of the tick
            # labels and appends it to the axis title, which then no longer
            # fits and is cut -- leaving a residual axis labelled "(x0.0".
            axis.enableAutoSIPrefix(False)
        self.plot.scene().sigMouseMoved.connect(self._mouse_moved)
        layout.addWidget(self.plot, stretch=1)

        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.keys = keyguide.strip(self.help)
        layout.addWidget(self.keys)

        self.command = QtWidgets.QLineEdit()
        self.command.setObjectName("command")
        self.command.returnPressed.connect(self._run_command)
        layout.addWidget(self.command)

        self.plot.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.plot.installEventFilter(self)
        self.setFocusProxy(self.plot)

        self._curves: list = []
        self.redraw(rescale=True)
        self._offer()

    # ---------------------------------------------------------------- fit

    @property
    def fit(self) -> icfit.Fit:
        return self.session.result()

    @property
    def said(self) -> str:
        return self.session.stdout + self.session.stderr

    def redraw(self, rescale: bool = False) -> None:
        graph = self.session.graph()
        if graph.overplot:
            self._draw_fit(graph)
            self._draw_sample(graph)
            self.status.setText(self._status_text(graph))
            return
        self.plot.clear()
        self._curves = []
        self.plot.setLabel("bottom", graph.xlabel, color=_c().muted)
        self.plot.setLabel("left", graph.ylabel, color=_c().muted)
        self.plot.setTitle(graph.title.strip().replace("\n", "<br>"), color=_c().ink,
                           size="10pt")
        # Marks that differ in shape, so that colour is never the only channel.
        x, y = graph.kept
        if graph.kind == "line":
            self.plot.plot(*self._on_axes(x, y), pen=pg.mkPen(_c().sky, width=1.2))
        elif graph.kind == "histogram":
            self.plot.plot(*self._on_axes(*gtplot.steps(x, y)),
                           pen=pg.mkPen(_c().sky, width=1.2))
        else:
            self._mark(x, y, _c().sky, gtplot.SYMBOLS.get(graph.mark, "+"),
                       11 * max(graph.size) / 2)
        self._mark(*graph.deleted, _c().muted, "x")
        self._mark(*graph.averaged, _c().sky, "+")
        self._mark(*graph.rejected, _c().drop, "d")
        self._draw_fit(graph)
        self._draw_sample(graph)
        if rescale:
            gtplot.set_window(self.plot, graph.window, graph.logs)
        self.status.setText(self._status_text(graph))

    def _on_axes(self, x, y):
        return gtplot.on_axes(self.session.gt.logs(), x, y)

    def _draw_fit(self, graph) -> None:
        x, y = graph.fit
        if len(x):
            self.plot.plot(*self._on_axes(x, y), pen=pg.mkPen(
                _c().accent, width=2, style=QtCore.Qt.PenStyle.DashLine))

    def _draw_sample(self, graph) -> None:
        for x1, y1, x2, y2 in graph.sample:
            self.plot.plot(*self._on_axes([x1, x2], [y1, y2]),
                           pen=pg.mkPen(_c().line, width=1.4))

    def _mark(self, x, y, colour, symbol, size=9) -> None:
        if len(x):
            self.plot.plot(*self._on_axes(x, y), pen=None, symbol=symbol, symbolSize=size,
                           symbolBrush=None, symbolPen=pg.mkPen(colour, width=1.4))

    def _status_text(self, graph) -> str:
        lines = list(graph.params)
        if self.session.stale:
            lines.append("Changed since the last fit: f fits again, q keeps the last fit.")
        return "\n".join(lines)

    # ------------------------------------------------------------- input

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QtCore.QEvent.Type.KeyPress and self.key(event.text()):
            return True
        return super().eventFilter(obj, event)

    def _mouse_moved(self, position) -> None:
        box = self.plot.getPlotItem().vb
        if box.sceneBoundingRect().contains(position):
            point = box.mapSceneToView(position)
            self._cursor = gtplot.world(self.session.gt.logs(), point.x(), point.y())

    def _scale(self) -> tuple[tuple, tuple[float, float]]:
        return gtplot.scale(self.plot, self.session.gt.logs())

    def key(self, key: str) -> bool:
        """Handle one keystroke. Returns True if it was ours."""
        if not key:
            return False
        session = self.session
        if key == ":":
            self.command.setFocus()
            self.command.setText(":")
            return True
        if not (key in dict(self.help) or session.state == "second"
                or (session.pending and key.isprintable())):
            return False
        session.key(key, *self._cursor, scale=self._scale())
        self._after()
        if session.done:
            self.finished.emit()
        return True

    def _after(self) -> None:
        """What the session said, and the graph, if it has changed."""
        said = self.session.take()
        if self.session.newgraph:
            self.redraw(rescale=True)
        else:
            self.redraw()
        if said.strip():
            self.status.setText(self.status.text() + "\n" + said.strip().splitlines()[-1])
        self._offer()

    def _offer(self) -> None:
        session = self.session
        asking = session.state not in ("fit", "second")
        if session.pending:
            text = ("the window: a key, as w ? lists them" if session.pending == "window"
                    else "the other corner: e again")
        elif session.state == "second":
            text = "the other end of the range: s again"
        elif asking:
            text = session.prompt
        else:
            text = ":order 3   ·   press a key over the plot, or type a colon command here"
        self.command.setPlaceholderText(text)
        (self.command if asking else self.plot).setFocus()

    def _run_command(self) -> None:
        text = self.command.text().strip()
        self.command.clear()
        rest = text.lstrip(":")
        if self.session.state not in ("fit", "second"):
            self.session.answer(text)
        elif rest.startswith("."):
            said = gtplot.cursor_mode(self.plot, rest[1:], "icfit.png")
            self.status.setText(self.status.text() + "\n" + said.strip())
            self.plot.setFocus()
            return
        elif rest:
            self.session.key(":", rest=rest)
        self.plot.setFocus()
        self._after()

    def result(self) -> icfit.Fit:
        return self.fit


def apply_command(spec: icfit.FitSpec, text: str) -> icfit.FitSpec:
    """Apply one colon command to a fit specification.

    Kept out of the widget so it can be tested, and so the same strings work
    from a script, from a recipe, and from the keyboard.
    """
    parts = text.split(None, 1)
    name = parts[0].lower()
    value = parts[1].strip() if len(parts) > 1 else ""

    aliases = {"low": "low_reject", "high": "high_reject", "lowreject": "low_reject",
               "highreject": "high_reject", "func": "function", "ord": "order"}
    name = aliases.get(name, name)

    if name == "function":
        if value not in icfit.FUNCTIONS:
            raise ValueError(f"function must be one of {', '.join(icfit.FUNCTIONS)}")
        return replace(spec, function=value)
    if name == "sample":
        return replace(spec, sample=value or "*")
    if name in ("order", "niterate", "naverage"):
        try:
            number = int(float(value))
        except ValueError:
            raise ValueError(f"{name} takes a whole number") from None
        if name == "order" and number < 1:
            raise ValueError("order must be 1 or more")
        return replace(spec, **{name: number})
    if name in ("low_reject", "high_reject", "grow"):
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{name} takes a number") from None
        return replace(spec, **{name: number})
    raise ValueError(f"no parameter called '{name}'")


@on_main
def run(x, y, spec: icfit.FitSpec | None = None, title: str = "icfit",
        xlabel: str = "x", ylabel: str = "y", kind: str = "line", xrange=None) -> icfit.Fit:
    """Open the panel, wait for `q`, and hand back the fit that was accepted."""
    from .dock import application, show

    application()   # before the panel: a widget made with no QApplication aborts Qt

    panel = IcfitPanel(x, y, spec, title=title, xlabel=xlabel, ylabel=ylabel, kind=kind,
                       xrange=xrange)
    show(panel, title, size=(980, 620))
    return panel.result()


@on_main
def make(x, y, spec: icfit.FitSpec | None = None, title: str = "icfit", weights=None,
         xlabel: str = "x", ylabel: str = "y", xrange=None):
    """The same, for a task that wants the session after it: the points and the weights.

    The session, not the panel: a task running beside the window would hold the
    widget on its own thread, and a widget let go there is taken down off the
    window's thread, which crashes Qt."""
    from .dock import application, show

    application()   # before the panel: a widget made with no QApplication aborts Qt

    panel = IcfitPanel(x, y, spec, title=title, weights=weights, xlabel=xlabel,
                       ylabel=ylabel, xrange=xrange)
    show(panel, title, size=(980, 620))
    return panel.session
