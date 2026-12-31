"""sptime's tables: text files with parameters and a column of values against one or two
others, or a number instead of a file.

    # title = "Slit with Gaussian profile"
    # fl = 0.8 metres
    3500  0.61
    4000  0.72

From iraf-community 2.18, noao/obsutil/src/sptime/tabinterp.x. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

f32 = np.float32
BIG = 1.7e38
_NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?$")
#: The apertures and the zero points IRAF brings with the task.
LIBRARY = Path(__file__).resolve().parent.parent / "data" / "iraf" / "sptime"


class TableError(ValueError):
    """What a table does not have, or cannot be read."""


def number(text: str) -> float | None:
    text = text.strip()
    if not _NUMBER.match(text):
        return None
    return float(re.sub("[dD]", "e", text))


def _word(text: str) -> list[str]:
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return text.split()


@dataclass
class Table:
    """ndim is 1 or 2, 0 for a file with only parameters and -1 for a number."""

    name: str
    ndim: int = 0
    value: float = 0.0
    params: list[tuple[str, str]] = field(default_factory=list)
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    data: np.ndarray | None = None        # [y, x]

    def range(self, axis: int = 0) -> tuple[float, float] | None:
        if self.ndim == -1:
            return -BIG, BIG
        if self.ndim <= axis:
            return None
        values = (self.x, self.y)[axis]
        return float(values[0]), float(values[-1])


def read(path: Path | str, name: str) -> Table:
    table = Table(name)
    rows: list[list[float]] = []
    scale = None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        values = []
        for token in line.split()[:4]:
            value = number(token)
            if value is None:
                break
            values.append(value)
        if not values:
            head = line.split(None, 3)
            if len(head) < 4 or head[0] != "#" or head[2] != "=":
                continue
            words = _word(head[3])
            word = words[0] if words else ""
            if head[1] == "tablescale":
                scale = number(word)
                if scale is None:
                    raise TableError(f"Syntax error in table scale factor ({name})")
            table.params.append((head[1], word))
        elif len(values) > 1:
            rows.append(values)
    if not rows:
        return table
    table.ndim = len(rows[0]) - 1
    if table.ndim > 2:
        raise TableError(f"Table dimension is too high ({name})")
    if any(len(row) != table.ndim + 1 for row in rows):
        raise TableError(f"Table has variable number of columns ({name})")
    array = np.array(rows, f32)
    axes = [list(dict.fromkeys(array[:, k].tolist())) for k in range(table.ndim)]
    if table.ndim == 1:
        axes.append([0.0])
    if len(axes[0]) * len(axes[1]) != len(rows):
        raise TableError(f"Table is not regular ({name})")
    for axis in axes:
        if sorted(axis) != axis:
            raise TableError(f"Table is not in increasing order ({name})")
    table.x, table.y = (np.array(axis, f32) for axis in axes)
    table.data = np.zeros((len(axes[1]), len(axes[0])), f32)
    # IRAF counts on the first column running faster; here either may.
    at_x = {v: k for k, v in enumerate(axes[0])}
    at_y = {v: k for k, v in enumerate(axes[1])}
    for row in array.tolist():
        table.data[at_y[row[1]] if table.ndim == 2 else 0, at_x[row[0]]] = row[-1]
    if scale is not None:
        table.data = table.data * f32(scale)
    return table


def _place(axis: np.ndarray, value) -> tuple[int, np.float32]:
    """The point before the value and how far past it, held at the ends."""
    n = axis.size
    if n == 1:
        return 0, f32(0)
    value = f32(value)
    k = min(int(np.searchsorted(axis[1:n - 1], value, side="right")), n - 2)
    at = f32(f32(k + 1) + (value - axis[k]) / (axis[k + 1] - axis[k]))
    at = max(f32(1), min(f32(n), at))
    k = min(int(at), n) - 1
    return k, f32(at - f32(k + 1))


class Tables:
    """The loaded ones, by what they are for."""

    def __init__(self, search: list[str]) -> None:
        self.search = search
        self.all: dict[str, Table] = {}

    def __contains__(self, name: str) -> bool:
        return name in self.all

    def find(self, name: str) -> Path | None:
        for folder in [Path(), *(Path(s) for s in self.search), LIBRARY]:
            if (folder / name).is_file():
                return folder / name
        return None

    def load(self, what: str, name: str) -> None:
        value = number(name)
        if value is not None:
            self.all[what] = Table(name, -1, f32(value))
            return
        path = self.find(name)
        if path is None:
            raise TableError(f"Table `{name}' not found")
        table = read(path, what)
        table.name = str(path) if Path(name) != path else name
        self.all[what] = table

    def _of(self, what: str, other: str) -> list[Table]:
        found = [self.all[n] for n in (what, other) if n in self.all]
        if not found:
            raise TableError(f"Table `{what}' not found")
        return found

    def text(self, what: str, other: str, param: str) -> str:
        """A parameter of the first of the two tables to have it. Given again, it goes on
        in another line."""
        for table in self._of(what, other):
            found = "\n".join(v for k, v in table.params if k == param)
            if found:
                return found
        raise TableError(f"Table parameter `{param}' not found ({what})")

    def real(self, what: str, other: str, param: str) -> np.float32:
        for table in self._of(what, other):
            for key, text in table.params:
                value = number(text.split()[0]) if key == param and text.split() else None
                if value is not None:
                    return f32(value)
        raise TableError(f"Table parameter `{param}' not found ({what})")

    def at(self, what: str, x) -> np.float32:
        table = self._of(what, "")[0]
        if table.ndim == -1:
            return table.value
        if table.ndim != 1:
            raise TableError(f"Table is not one dimensional ({what})")
        k, dx = _place(table.x, x)
        row = table.data[0]
        if dx == 0:
            return row[k]
        return f32(dx * row[k + 1] + (f32(1) - dx) * row[k])

    def at2(self, what: str, x, y) -> np.float32:
        table = self._of(what, "")[0]
        if table.ndim == -1:
            return table.value
        if table.ndim != 2:
            raise TableError(f"Table is not two dimensional ({what})")
        i, dx = _place(table.x, x)
        # IRAF holds the second at the number of points of the first.
        j, dy = _place(table.y, y)
        i1, j1 = min(i + 1, table.x.size - 1), min(j + 1, table.y.size - 1)
        one, d = f32(1), table.data
        return f32((one - dx) * (one - dy) * d[j, i] + dx * (one - dy) * d[j, i1]
                   + (one - dx) * dy * d[j1, i] + dx * dy * d[j1, i1])
