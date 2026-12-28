"""pexamine's window: the plot and the image side by side, and IRAF's keys over either.

IRAF has one cursor at a time, and g and i to go from the graph to the image; here the key
belongs to whichever of the two the mouse is over. Everything a key does is
`core.pexamine.Session`'s, which the cursor files drive too. The stars are drawn on the image,
those marked with a cross. The mouse zooms both, and marking a star leaves the zoom as it is.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core import pexamine, pixels, render
from ..core.gtools import unelog
from . import gtplot, keyguide, theme
from ._qt import on_main
from .graph_panel import GraphPanel
from .lang import tr
from .theme import palette as _c


class PexaminePanel(QtWidgets.QWidget):
    """The session's last plot, the image, what the keys printed and the command line."""

    finished = QtCore.Signal()
    keep_after_quit = False

    def __init__(self, session: pexamine.Session, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        self.graph: GraphPanel | None = None
        self._at = {"g": (0.0, 0.0), "i": (1.0, 1.0)}
        self._frame = None
        self._seen = 0
        self._over = "g"
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.sides = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.place = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(self.place).setContentsMargins(0, 0, 0, 0)
        self.sides.addWidget(self.place)
        self.image = None
        if session.data is not None:
            self._build_image()
        layout.addWidget(self.sides, stretch=3)
        self.text = QtWidgets.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setObjectName("listing")
        from PySide6 import QtGui

        self.text.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.FixedFont))
        self.text.setMaximumHeight(130)
        layout.addWidget(self.text)
        layout.addWidget(keyguide.strip(pexamine.HELP))
        self.command = QtWidgets.QLineEdit()
        self.command.setObjectName("command")
        self.command.setPlaceholderText(
            ":nbins 20   ·   press a key over the plot or the image, or type a colon "
            "command here")
        self.command.returnPressed.connect(self._run_command)
        layout.addWidget(self.command)
        theme.follow(self, [], self._restyle)
        self._show()

    # ---- the two pictures
    def _build_image(self) -> None:
        data = np.asarray(self.session.data, float)
        self.image = pg.PlotWidget()
        self.image.setBackground(_c().ground)
        self.image.hideAxis("left")
        self.image.hideAxis("bottom")
        box = self.image.getViewBox()
        box.setAspectLocked(True)
        box.setMenuEnabled(False)
        shown = render.rgb(data, kind="linear", window=render.limits(data, "zscale"))
        picture = pg.ImageItem()
        picture.setImage(shown[::-1], autoLevels=False, levels=(0, 255), axisOrder="row-major")
        self.image.addItem(picture)
        self.stars = pg.ScatterPlotItem()
        self.crosses = pg.ScatterPlotItem()
        self.image.addItem(self.stars)
        self.image.addItem(self.crosses)
        box.autoRange(padding=0.02)
        self.image.scene().sigMouseMoved.connect(lambda p: self._moved("i", p))
        self.image.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.image.installEventFilter(self)
        self.sides.addWidget(self.image)

    def _logs(self) -> tuple[str, str]:
        return (self._frame.xtran, self._frame.ytran) if self._frame else ("linear", "linear")

    def _world(self, x: float, y: float) -> tuple[float, float]:
        return tuple(_back(v, tran) for v, tran in zip((x, y), self._logs(), strict=True))

    def _show(self) -> None:
        """The plot as the session has it now; the zoom stays when it is the same plot."""
        session = self.session
        frame = session.frames[-1] if session.frames else None
        kept = None
        if frame is not None:
            if self.graph is not None and frame is self._frame:
                kept = self.graph.plot.getViewBox().viewRange()
            old, self.graph = self.graph, GraphPanel(frame.graph())
            self._frame = frame
            self.graph.layout().itemAt(1).widget().hide()       # its own "q when done"
            self.graph.plot.removeEventFilter(self.graph)
            self.graph.plot.installEventFilter(self)
            self.graph.plot.scene().sigMouseMoved.connect(lambda p: self._moved("g", p))
            self.place.layout().addWidget(self.graph)
            self.setFocusProxy(self.graph.plot)
            if old is not None:
                had = old.plot.hasFocus()
                self.place.layout().removeWidget(old)
                old.hide()
                old.deleteLater()
                if had:
                    self.graph.plot.setFocus()
            if kept is not None:
                self.graph.plot.setRange(xRange=kept[0], yRange=kept[1], padding=0)
        self._show_stars()
        if len(session.out) > self._seen:
            self.text.appendPlainText(session.out[self._seen:].replace("\a", "").rstrip("\n"))
            self._seen = len(session.out)

    def _show_stars(self) -> None:
        if self.image is None:
            return
        self.stars.clear()
        self.crosses.clear()
        if self.session.positions is None:
            return
        x, y = self.session.positions
        flags = self.session.flags
        there = (x < pexamine.INDEF) & (y < pexamine.INDEF) & (flags != pexamine.DELETE)
        marked = there & (flags == pexamine.MARK)
        for item, which, symbol, colour, size in (
                (self.stars, there, "o", _c().sky, 11),
                (self.crosses, marked, "x", _c().drop, 13)):
            if which.any():
                item.setData(*pixels.to_scene(x[which], y[which]), symbol=symbol, size=size,
                             brush=None, pen=pg.mkPen(colour, width=1.5))

    def _restyle(self) -> None:
        if self.image is not None:
            self.image.setBackground(_c().ground)
        self._show()

    # ---- the mouse and the keys
    def _moved(self, cursor: str, position) -> None:
        plot = self.image if cursor == "i" else self.graph.plot
        box = plot.getViewBox()
        if not box.sceneBoundingRect().contains(position):
            return
        point = box.mapSceneToView(position)
        self._over = cursor
        if cursor == "i":
            self._at["i"] = tuple(float(v) for v in pixels.from_scene(point.x(), point.y()))
        else:
            self._at["g"] = self._world(point.x(), point.y())

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt's name)
        kind = event.type()
        if kind == QtCore.QEvent.Type.Enter and obj in (self.image, self.graph.plot):
            self._over = "i" if obj is self.image else "g"
            obj.setFocus()
        elif kind == QtCore.QEvent.Type.KeyPress and self.key(event.text()):
            return True
        return super().eventFilter(obj, event)

    def key(self, key: str, cursor: str = "") -> bool:
        """One key, over the plot (g) or the image (i). Returns True if it was ours."""
        if not key or not key.isprintable():
            return False
        if key == ":":
            self.command.setFocus()
            self.command.setText(":")
            return True
        cursor = cursor or self._over
        waiting = self.session.waiting
        if waiting and waiting[0] == "b" and cursor != self.session.cursor:
            self.text.appendPlainText(tr("the other corner goes on the same picture"))
            return True
        if waiting and waiting[0] == "q":
            cursor = self.session.cursor
        self._feed(key, cursor)
        return True

    def _feed(self, key: str, cursor: str, text: str = "") -> None:
        session = self.session
        if self._frame is not None:
            box = self.graph.plot.getViewBox()
            (x1, x2), (y1, y2) = box.viewRange()
            low, high = self._world(x1, y1), self._world(x2, y2)
            session.view = ((low[0], high[0], low[1], high[1]),
                            max(box.width(), 1.0), max(box.height(), 1.0))
        session.feed(key, *self._at[cursor], text=text, cursor=cursor)
        if session.ended:
            self.finished.emit()
        else:
            self._show()

    def _run_command(self) -> None:
        text = self.command.text().strip().lstrip(":")
        self.command.clear()
        (self.image if self._over == "i" and self.image is not None
         else self.graph.plot if self.graph else self).setFocus()
        if text.startswith(".") and self.graph is not None:
            self.text.appendPlainText(
                gtplot.cursor_mode(self.graph.plot, text[1:], "pexamine.png").strip())
        elif text:
            self._feed(":", self.session.cursor, text)


def _back(value: float, tran: str) -> float:
    """From what the axis has to the plot's own units."""
    if tran == "linear":
        return float(value)
    if tran == "log":
        return float(10.0 ** min(value, 300.0))
    return unelog(max(-300.0, min(300.0, float(value))))


@on_main
def run(session: pexamine.Session, title: str = "pexamine") -> None:
    """Open the panel and wait for e or q q."""
    from .dock import application, show

    application()   # before the panel: a widget made with no QApplication aborts Qt

    show(PexaminePanel(session), title, size=(1180, 760))
