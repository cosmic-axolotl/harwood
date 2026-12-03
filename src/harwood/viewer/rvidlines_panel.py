"""Velocities from lines marked by hand: IRAF's rvidlines, with its keys.

The spectrum, a tick over each line marked. Mark a line with m and give its rest
wavelength, f fits the redshift; l then finds the line list's other lines where that
redshift puts them, y every peak. Once there is a redshift the subtitle gives the
velocity and the top axis is in rest wavelengths, as IRAF draws them.

Nothing is computed here: every number and every line of text comes from
`core.rvidlines`, held to IRAF's by files of cursor commands and to what IRAF draws
by its graphics metacode.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core import rvidlines
from . import gtplot, keyguide, theme
from ._qt import on_main
from .theme import palette as _c

#: id_mark's gap and tick, of the screen; here of the plot's height
_GAP, _TICK = 0.02 / 0.74, 0.03 / 0.74


class RestAxis(pg.AxisItem):
    """The top axis: round rest coordinates where the redshift puts them."""

    def __init__(self, session: rvidlines.RvidlinesSession) -> None:
        super().__init__("top")
        self.session = session

    def _on(self) -> bool:
        return self.session.redshift != 0.

    def tickValues(self, minVal, maxVal, size):  # noqa: N802 (Qt's name)
        if not self._on():
            return []
        lo, hi = self.session.zshift(minVal, 0), self.session.zshift(maxVal, 0)
        out = []
        for spacing, values in super().tickValues(min(lo, hi), max(lo, hi), size):
            out.append((spacing, [self.session.zshift(v, 1) for v in values]))
        return out

    def tickStrings(self, values, scale, spacing):  # noqa: N802 (Qt's name)
        rest = [self.session.zshift(v, 0) for v in values]
        return super().tickStrings(rest, scale, spacing)


class RvidlinesPanel(QtWidgets.QWidget):
    """The spectrum and its features."""

    finished = QtCore.Signal()

    def __init__(self, session: rvidlines.RvidlinesSession, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        self.said = ""
        self._cursor = (0.0, 0.0)
        self._frames = -1
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.plot = pg.PlotWidget(axisItems={"top": RestAxis(session)})
        self.plot.showAxis("top")
        self.plot.setBackground(_c().ground)
        theme.follow(self, [self.plot], lambda: self.redraw())
        for name in ("left", "bottom", "top"):
            self.plot.getAxis(name).setPen(pg.mkPen(_c().line))
            self.plot.getAxis(name).setTextPen(pg.mkPen(_c().muted))
            self.plot.getAxis(name).enableAutoSIPrefix(False)
        self.plot.scene().sigMouseMoved.connect(self._mouse_moved)
        self.plot.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.plot.installEventFilter(self)
        layout.addWidget(self.plot, stretch=1)
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(keyguide.strip(rvidlines.KEYS))
        self.command = QtWidgets.QLineEdit()
        self.command.setObjectName("command")
        self.command.returnPressed.connect(self._run_command)
        layout.addWidget(self.command)
        self.setFocusProxy(self.plot)
        session.start()
        self._after()

    # -------------------------------------------------------------- the plot

    def redraw(self, rescale: bool = False) -> None:
        session = self.session
        graph = session.graph()
        self.plot.clear()
        title = graph.title + (f"\n{graph.subtitle}" if graph.subtitle else "")
        self.plot.setTitle(title.replace("\n", "<br>"), color=_c().ink, size="10pt")
        self.plot.setLabel("bottom", graph.xlabel or "pixel", color=_c().muted)
        self.plot.setLabel("left", graph.ylabel, color=_c().muted)
        self.plot.plot(np.asarray(graph.x), np.asarray(graph.y),
                       pen=pg.mkPen(_c().sky, width=1.2))
        y0, y1 = graph.window[2:]
        current = (session.features[session.current - 1].fit
                   if 0 < session.current <= len(session.features) else None)
        for tick in graph.ticks:
            sign = 1 if tick.upward else -1
            start = tick.y + sign * _GAP * (y1 - y0)
            end = start + sign * _TICK * (y1 - y0)
            width = 2.4 if tick.x == current else 1.2
            self.plot.plot([tick.x, tick.x], [start, end],
                           pen=pg.mkPen(_c().accent, width=width))
            if tick.label:
                text = pg.TextItem(tick.label, color=_c().ink, angle=90,
                                   anchor=(0, 0.5) if tick.upward else (1, 0.5))
                text.setPos(tick.x, end)
                self.plot.addItem(text)
        for x, y, kind in session.overlays:
            style = QtCore.Qt.PenStyle.DashLine if kind == "fit" else \
                QtCore.Qt.PenStyle.DotLine
            self.plot.plot(x, y, pen=pg.mkPen(_c().accent, width=1.2, style=style))
        if rescale:
            gtplot.set_window(self.plot, graph.window, graph.logs)

    # ------------------------------------------------------------- the keys

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt's name)
        if event.type() == QtCore.QEvent.Type.KeyPress and self.key(event.text()):
            return True
        return super().eventFilter(obj, event)

    def _mouse_moved(self, position) -> None:
        box = self.plot.getPlotItem().vb
        if box.sceneBoundingRect().contains(position):
            point = box.mapSceneToView(position)
            self._cursor = (point.x(), point.y())

    def key(self, key: str) -> bool:
        if not key or not key.isprintable():
            return False
        session = self.session
        if key == ":" and session.state == "keys" and not session.pending:
            self.command.setFocus()
            self.command.setText(":")
            return True
        if session.state not in ("keys", "blend", "background1", "background2"):
            return False
        session.key(key, *self._cursor)
        self._after()
        return True

    def _run_command(self) -> None:
        text = self.command.text().strip()
        self.command.clear()
        rest = text.lstrip(":")
        session = self.session
        if session.state not in ("keys", "blend", "background1", "background2"):
            session.answer(text)
        elif rest.startswith("."):
            said = gtplot.cursor_mode(self.plot, rest[1:], "rvidlines.png")
            self.status.setText(said.strip())
            self.plot.setFocus()
            return
        elif rest:
            session.key(":", rest=rest)
        self.plot.setFocus()
        self._after()

    def _after(self) -> None:
        session = self.session
        said = session.take()
        self.said += said
        if session.done:
            self.finished.emit()
            return
        rescale = session.nframes != self._frames
        self._frames = session.nframes
        self.redraw(rescale=rescale)
        lines = [line for line in said.replace("\a", "").splitlines() if line.strip()]
        if lines:
            self.status.setText("\n".join(lines[-4:]))
        asking = session.state not in ("keys", "blend", "background1", "background2")
        self.command.setPlaceholderText(
            session.prompt if asking else
            ":features   ·   press a key over the plot, or type a colon command here")
        (self.command if asking else self.plot).setFocus()


@on_main
def run(session: rvidlines.RvidlinesSession, title: str = "rvidlines") -> str:
    """Open the panel, wait for q and its questions, and give back all that was said."""
    from .dock import application, show

    application()
    panel = show(RvidlinesPanel(session), title, size=(1150, 780))
    return panel.said
