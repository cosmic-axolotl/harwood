"""pdm by hand -- IRAF's graph of the light curve, of theta and of the phase curve -- and
its keys.

Nothing is decided here: every key goes to `core.pdm.Session`, which is held to IRAF's by
files of cursor reads; f opens icfit in this same window and its q comes back. The graph
is always the present one: a point deleted, a range marked or the magnitudes turned over
are seen at once, where IRAF waits for r.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core import pdm
from ..core.i18n import N_, tr
from . import gtplot, keyguide, theme
from ._qt import on_main
from .icfit_panel import IcfitPanel
from .theme import palette as _c

PLACEHOLDER = N_(":minp 0.5   ·   :ntheta 400   ·   :phase   ·   press a key over the plot, "
                 "or type a colon command here")
_LINEAR = (False, False)


class PdmPanel(QtWidgets.QWidget):
    """The graph, what was said, and the keys; or, while f lasts, the fit."""

    finished = QtCore.Signal()

    def __init__(self, session: pdm.Session, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        self._cursor = (0.0, 0.0)
        self._seen = len(session.out)
        self._shown = None
        self.fit_panel: IcfitPanel | None = None

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.stack = QtWidgets.QStackedWidget()
        outer.addWidget(self.stack)
        self.page = QtWidgets.QWidget()
        self.stack.addWidget(self.page)
        layout = QtWidgets.QVBoxLayout(self.page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.plot = pg.PlotWidget()
        self.plot.setBackground(_c().ground)
        theme.follow(self, [self.plot], lambda: self.redraw())
        for name in ("left", "bottom"):
            axis = self.plot.getAxis(name)
            axis.setPen(pg.mkPen(_c().line))
            axis.setTextPen(pg.mkPen(_c().muted))
            axis.enableAutoSIPrefix(False)
        self.plot.scene().sigMouseMoved.connect(self._mouse_moved)
        layout.addWidget(self.plot, stretch=1)
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        layout.addWidget(keyguide.strip(pdm.KEYS))
        self.command = QtWidgets.QLineEdit()
        self.command.setObjectName("command")
        self.command.setPlaceholderText(tr(PLACEHOLDER))
        self.command.returnPressed.connect(self._run_command)
        layout.addWidget(self.command)
        self.plot.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.plot.installEventFilter(self)
        self.setFocusProxy(self.plot)
        self.redraw()
        self._say()

    # ------------------------------------------------------------ drawing

    def redraw(self) -> None:
        frame = self.session.frame()
        self.plot.clear()
        self.plot.setLabel("bottom", frame.xlabel, color=_c().muted)
        self.plot.setLabel("left", frame.ylabel, color=_c().muted)
        title = [frame.title[0], " · ".join(frame.title[1:])]       # two lines fit, not three
        self.plot.setTitle("<br>".join(title), color=_c().ink, size="10pt")
        x, y = np.asarray(frame.x, float), np.asarray(frame.y, float)
        if frame.kind in (pdm.PERIOD, pdm.FREQUENCY):
            self.plot.plot(x, y, pen=pg.mkPen(_c().sky, width=1.3))
            self.plot.addItem(pg.InfiniteLine(frame.minimum, 90, pen=pg.mkPen(
                _c().accent, style=QtCore.Qt.PenStyle.DashLine)))
        else:
            if frame.errors is not None:
                self.plot.addItem(pg.ErrorBarItem(
                    x=x, y=y, height=2.0 * np.asarray(frame.errors, float),
                    pen=pg.mkPen(_c().sky)))
            kept, gone = ~frame.deleted, frame.deleted
            symbol = "+" if frame.plus and frame.errors is None else "o"
            size = 10 if symbol == "+" else 4
            # + and x: the shape says it, not the colour alone
            for use, colour, mark, wide in ((kept, _c().sky, symbol, size),
                                            (gone, _c().drop, "x", 10)):
                if use.any():
                    self.plot.plot(x[use], y[use], pen=None, symbol=mark, symbolSize=wide,
                                   symbolBrush=colour if mark == "o" else None,
                                   symbolPen=pg.mkPen(colour, width=1.5))
            for x1, y1, x2, y2 in frame.bars:
                self.plot.plot([x1, x2], [y1, y2], pen=pg.mkPen(_c().accent, width=1.5))
        # the zoom stays until the graph is another
        now = (frame.kind, frame.window, frame.title[0])
        if now != self._shown:
            self._shown = now
            gtplot.set_window(self.plot, frame.window, _LINEAR)

    def _say(self) -> None:
        """What IRAF would print: the last lines of it, and the prompt waiting."""
        session = self.session
        text = session.out[self._seen:].replace("\a", "")
        lines = [line for line in text.splitlines() if line.strip()]
        if session.state:
            lines.append(tr(N_("now the same key, or any other, at the other end")))
        summary = f"minp = {session.pmin:.6g}, maxp = {session.pmax:.6g}, " \
                  f"ntheta = {session.ntheta}, sample = {session.sample.strip()}"
        if session.minr:
            summary += f", period = {session.minr:.8g}"
        self.status.setText("\n".join([*lines[-24:], summary]))

    # ------------------------------------------------------------ the keys

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QtCore.QEvent.Type.KeyPress and self.key(event.text()):
            return True
        return super().eventFilter(obj, event)

    def _mouse_moved(self, position) -> None:
        box = self.plot.getPlotItem().vb
        if box.sceneBoundingRect().contains(position):
            point = box.mapSceneToView(position)
            self._cursor = (point.x(), point.y())

    def key(self, key: str, rest: str = "") -> bool:
        """Handle one keystroke (or, with ':', a colon command). True if it was ours."""
        session = self.session
        if not key or not key.isprintable():
            return False
        if key == ":" and not rest and not session.state:
            self.command.setFocus()
            self.command.setText(":")
            return True
        if not session.state:
            self._seen = len(session.out)
        session.key(key, *self._cursor, rest=rest, scale=gtplot.scale(self.plot, _LINEAR))
        if session.done:
            self.finished.emit()
            return True
        if session.sub is not None:
            self._open_fit()
            return True
        self.redraw()
        self._say()
        return True

    def _open_fit(self) -> None:
        self.fit_panel = IcfitPanel.on(self.session.sub)
        self.fit_panel.finished.connect(self._fit_finished)
        self.stack.addWidget(self.fit_panel)
        self.stack.setCurrentWidget(self.fit_panel)
        self.fit_panel.plot.setFocus()

    def _fit_finished(self) -> None:
        panel, self.fit_panel = self.fit_panel, None
        self.stack.setCurrentWidget(self.page)
        self.stack.removeWidget(panel)
        panel.deleteLater()
        self.session.fit_finished()
        self.plot.setFocus()
        self.redraw()
        self._say()

    def _run_command(self) -> None:
        text = self.command.text().strip().lstrip(":")
        self.command.clear()
        self.plot.setFocus()
        if text.startswith("."):
            self.session.out += gtplot.cursor_mode(self.plot, text[1:], "pdm.png")
            self._say()
        elif text:
            self.key(":", rest=text)


@on_main
def run(session: pdm.Session, title: str = "pdm") -> None:
    """Open the panel and wait for q."""
    from .dock import application, show

    application()   # before the panel: a widget made with no QApplication aborts Qt

    session.done = False
    show(PdmPanel(session), title, size=(1000, 660))
