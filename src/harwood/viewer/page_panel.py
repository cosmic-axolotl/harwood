"""A page of graphs with keys, in a tab: what specfocus draws.

Nothing is decided here. The session keeps the page (`core.gpage.Page`), says what goes in
the status line, and takes every key with the cursor in the coordinates of the graph it is
on, as IRAF's cursor gives them.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.gpage import Page, pieces
from . import keyguide, theme
from ._qt import on_main
from .theme import palette as _c

_STYLES = {2: QtCore.Qt.PenStyle.DashLine, 3: QtCore.Qt.PenStyle.DotLine,
           4: QtCore.Qt.PenStyle.DashDotLine}


class Canvas(QtWidgets.QWidget):
    """The page, as big as the tab."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.page = Page()
        self.cursor_at = (0.5, 0.5)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)

    def show_page(self, page: Page) -> None:
        self.page = page
        self.update()

    def mouseMoveEvent(self, event) -> None:
        where = event.position()
        self.cursor_at = (where.x() / max(1, self.width()),
                          1 - where.y() / max(1, self.height()))
        self.setFocus()

    def paintEvent(self, event) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        paint(painter, self.page, self.width(), self.height())
        painter.end()


def paint(painter: QtGui.QPainter, page: Page, width: float, height: float) -> None:
    colours = _c()
    ground, ink = QtGui.QColor(colours.ground), QtGui.QColor(colours.ink)
    painter.fillRect(QtCore.QRectF(0, 0, width, height), ground)
    font = painter.font()
    font.setPixelSize(max(9, min(15, round(height / 55))))
    painter.setFont(font)
    letters = QtGui.QFontMetricsF(font)
    for item in page.items:
        x, y = item.x * width, (1 - item.y) * height
        if item.kind == "fill":
            painter.fillRect(QtCore.QRectF(x[0], y[1], x[1] - x[0], y[0] - y[1]), ground)
            continue
        painter.save()
        if item.kind == "text":
            painter.setPen(ink)
            painter.translate(x[0], y[0])
            painter.rotate(-item.angle)
            across, up = item.anchor
            painter.drawText(QtCore.QPointF(
                -across * letters.horizontalAdvance(item.text),
                up * letters.ascent() - (1 - up) * letters.descent() * (up > 0)), item.text)
        elif item.ltype:
            if item.clip is not None:
                x1, x2, y1, y2 = item.clip
                painter.setClipRect(QtCore.QRectF(x1 * width, (1 - y2) * height,
                                                  (x2 - x1) * width, (y2 - y1) * height))
            pen = QtGui.QPen(QtGui.QColor(
                {2: colours.drop, 3: colours.accent}.get(item.color, colours.sky)))
            pen.setWidthF(0.6 + 0.6 * item.width)
            pen.setStyle(_STYLES.get(item.ltype, QtCore.Qt.PenStyle.SolidLine))
            painter.setPen(pen)
            for a, b in pieces(x, y):
                painter.drawPolyline(QtGui.QPolygonF(
                    [QtCore.QPointF(p, q) for p, q in zip(a, b, strict=True)]))
        painter.restore()


class PagePanel(QtWidgets.QWidget):
    """The page, what the session says, and its keys."""

    finished = QtCore.Signal()

    def __init__(self, session, keys, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = Canvas()
        self.canvas.installEventFilter(self)
        layout.addWidget(self.canvas, stretch=1)
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.colon = None
        if any(name == ":" for name, _ in keys):
            self.colon = QtWidgets.QLineEdit()
            self.colon.setPlaceholderText(next(what for name, what in keys if name == ":"))
            self.colon.returnPressed.connect(self._command)
            self.colon.hide()
            layout.addWidget(self.colon)
        layout.addWidget(keyguide.strip(keys))
        self.setFocusProxy(self.canvas)
        theme.follow(self, [], self.canvas.update)
        self.canvas.show_page(session.page)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QtCore.QEvent.Type.KeyPress and self.key(event.text()):
            return True
        return super().eventFilter(obj, event)

    def key(self, key: str) -> bool:
        """Handle one keystroke. True if it was ours."""
        if not key or not key.isprintable():
            return False
        if key == ":" and self.colon is not None:
            self.colon.show()
            self.colon.setFocus()
            return True
        self._press(key)
        return True

    def _command(self) -> None:
        """The line after ':' is what was typed there."""
        text = self.colon.text().strip()
        self.colon.clear()
        self.colon.hide()
        self.canvas.setFocus()
        if text:
            self._press(":", text.lstrip(":"))

    def _press(self, key: str, *command: str) -> None:
        self.session.key(key, *self.session.page.read(*self.canvas.cursor_at), *command)
        self.status.setText(self.session.said)
        if self.session.done:
            self.finished.emit()
        else:
            self.canvas.show_page(self.session.page)


@on_main
def run(session, keys, title: str) -> None:
    """Open the panel and wait for q."""
    from .dock import application, show

    application()
    show(PagePanel(session, keys), title, size=(1000, 800))
