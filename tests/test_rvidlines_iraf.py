"""rvidlines against IRAF 2.18's (noao.rv).

tests/data/iraf_rvidlines holds what IRAF did with the cursor files and answers of
rvid_cases.py on the spectra rvid_inputs.py writes: what it printed and warned of, the log
and the database records, character for character (the time stamps and the system's
name aside), and from the graphics metacode each frame's window, its titles, the
redshift's subtitle, the ticks over the features and their labels, the spectrum and
the Gaussian fits drawn over it.
"""

from __future__ import annotations

import base64
import functools
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from harwood.core import rvidlines as rv

HERE = Path(__file__).parent / "data" / "iraf_rvidlines"
sys.path.insert(0, str(HERE))
from rvid_cases import CASES  # noqa: E402
from rvid_inputs import write  # noqa: E402

GOLD = json.loads((HERE / "rvidlines.json").read_text(encoding="utf-8"))
NOW = re.compile(r"^(# )?\w{3} \d\d:\d\d:\d\d \d\d-\w{3}-\d{4}$")
SYSID = re.compile(r"Community IRAF[^\n]*")
GKI = 4
OPEN, CLEAR, LINE, TEXT, PLSET, WCS = 1, 6, 9, 11, 15, 26


@functools.cache
def _inputs(where: str) -> Path:
    path = Path(where) / "inputs"
    write(path)
    return path


@functools.cache
def _run(case: str, scratch: str):
    """Each run of the case in one folder, as IRAF's were: the sessions."""
    work = Path(scratch) / case
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(_inputs(scratch), work)
    here = os.getcwd()
    sessions = []
    try:
        os.chdir(work)
        for image, params, cursor, answers in CASES[case]:
            p = {"coordlist": "", "logfile": "rvid.log", "autowrite": "yes", **params}
            source = rv.Source(f"{image}.fits", "middle line", p.get("nsum", "10"))
            session = rv.RvidlinesSession(
                source, coordlist=p["coordlist"], ftype=p.get("ftype", "absorption"),
                logfile=p["logfile"], autowrite=p["autowrite"] == "yes",
                observatory="kpno", sysid="Community IRAF")
            session.run_commands("\n".join(cursor), "\n".join(answers))
            sessions.append(session)
    finally:
        os.chdir(here)
    return sessions, work


@pytest.fixture(scope="module")
def scratch(tmp_path_factory):
    return str(tmp_path_factory.mktemp("rvidlines"))


def _lines(text: str | None) -> list[str]:
    text = SYSID.sub("(system)", text or "")
    return [line for line in text.splitlines() if not NOW.match(line.strip())]


@pytest.mark.parametrize("case", list(CASES))
def test_it_says_warns_logs_and_records_what_iraf_does(case, scratch):
    sessions, work = _run(case, scratch)
    gold = GOLD[case]
    for number, (session, run) in enumerate(zip(sessions, gold["runs"], strict=True)):
        assert _lines(session.stdout) == _lines(run["out"]), f"run {number}"
        assert _lines(session.stderr.replace("\\", "/")) == _lines(run["err"]), f"run {number}"
    log = work / "rvid.log"
    assert _lines(log.read_text(encoding="utf-8") if log.exists() else None) == \
        _lines(gold["log"])
    database = work / "database"
    written = {p.name: p.read_text(encoding="utf-8") for p in sorted(database.glob("*"))} \
        if database.exists() else {}
    assert sorted(written) == sorted(gold["database"])
    for name, text in written.items():
        assert _lines(text) == _lines(gold["database"][name]), name


# ------------------------------------------------------------------ the graphs

def _frames(vdm: str) -> list[dict]:
    """The metacode's frames: the last WCS, the texts and the polylines (style first)."""
    words = np.frombuffer(base64.b64decode(vdm), dtype="<i2")
    out, frame, style, windows = [], None, 1, []
    i = 0
    while i < len(words):
        opcode, length = int(words[i + 1]), int(words[i + 2])
        data = words[i + 3:i + length]
        i += length
        if opcode in (OPEN, CLEAR):
            if frame is None or frame["lines"] or frame["texts"]:
                frame = {"windows": windows, "lines": [], "texts": []}
                out.append(frame)
            style = 1
        elif opcode == WCS:
            values = np.frombuffer(data[1:].tobytes(), dtype="<f4")[::2]
            windows = [[float(v) for v in values[k:k + 8]]
                       for k in range(0, len(values), 12)
                       if values[k] != values[k + 1]
                       and list(values[k:k + 8]) != [0, 1, 0, 1, 0, 1, 0, 1]]
            if frame is not None:
                frame["windows"] = windows
        elif frame is None:
            continue
        elif opcode == PLSET:
            style = int(data[0])
        elif opcode == TEXT:
            frame["texts"].append("".join(chr(c) for c in data[3:3 + int(data[2])]))
        elif opcode == LINE:
            points = data[1:1 + 2 * int(data[0])].astype(int) & 0xffff
            frame["lines"].append((style, points.reshape(-1, 2)))
    return [f for f in out if f["lines"] or f["texts"]]


def _gki(window, x, y):
    wx1, wx2, wy1, wy2, sx1, sx2, sy1, sy2 = window
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return np.c_[(sx1 + (x - wx1) / (wx2 - wx1) * (sx2 - sx1)) * 32767,
                 (sy1 + (y - wy1) / (wy2 - wy1) * (sy2 - sy1)) * 32767]


def _inside(window, points, margin):
    sx1, sx2, sy1, sy2 = np.array(window[4:8]) * 32767
    return points[(points[:, 0] > sx1 + margin) & (points[:, 0] < sx2 - margin)
                  & (points[:, 1] > sy1 + margin) & (points[:, 1] < sy2 - margin)]


@pytest.mark.parametrize("case", list(CASES))
def test_the_graphs_are_what_iraf_draws(case, scratch):
    sessions, _ = _run(case, scratch)
    for number, (session, run) in enumerate(zip(sessions, GOLD[case]["runs"], strict=True)):
        frames = _frames(run["vdm"])
        assert len(frames) == len(session.graphs), f"run {number}"
        for k, (frame, graph) in enumerate(zip(frames, session.graphs, strict=True)):
            where = f"run {number} frame {k}"
            if graph.differs:
                continue
            window = frame["windows"][0]
            width, height = window[1] - window[0], window[3] - window[2]
            assert graph.window[:2] == pytest.approx(window[:2], abs=1e-5 * abs(width)), where
            assert graph.window[2:] == pytest.approx(window[2:4], abs=1e-5 * abs(height)), \
                where
            said = [*graph.title.split("\n"), graph.xlabel, graph.subtitle,
                    *(t.label for t in graph.ticks)]
            for text in said:
                assert not text or text in frame["texts"], (where, text)
            assert bool(graph.subtitle) == any(t.startswith(("Vobs", "Vhelio"))
                                               for t in frame["texts"]), where
            solid = np.concatenate([p for s, p in frame["lines"] if s == 1])
            for tick in graph.ticks:
                base = _gki(window, [tick.x], [tick.y])[0]
                top = base[1] + (1 if tick.upward else -1) * 0.05 * 32767
                if window[6] * 32767 < top < window[7] * 32767:
                    gap = np.abs(solid - [base[0], top]).max(axis=1).min()
                    assert gap <= GKI, (where, tick)
            mine = _gki(window, graph.x, graph.y)
            spectrum = np.concatenate([p[1:-1] for s, p in frame["lines"]
                                       if s == 1 and len(p) >= 3])
            inside = _inside(window, spectrum, 1000)
            assert len(inside), where
            for point in inside[::25]:
                assert np.abs(mine - point).max(axis=1).min() <= GKI, where
            dashed = [p for s, p in frame["lines"] if s == 2]
            fits = [o for o in graph.overlays if o[2] == "fit"]
            assert len(fits) == len(dashed), where
            for (x, y, _), drawn in zip(fits, dashed, strict=True):
                ours = _gki(window, x, y)
                for point in _inside(window, drawn.astype(float), 10)[::7]:
                    assert np.abs(ours - point).max(axis=1).min() <= GKI, where


# ------------------------------------------------------------ the pieces alone

def test_the_redshift_of_a_wavelength_and_back():
    source = rv.Source.__new__(rv.Source)
    session = rv.RvidlinesSession.__new__(rv.RvidlinesSession)
    from harwood.core import units

    session.sh = type("Sh", (), {"un": units.decode("angstroms")})()
    session.redshift = 0.0026
    session._zval = 0.0
    del source
    assert session.zval(6579.88, 6562.82) == pytest.approx((6579.88 - 6562.82) / 6562.82)
    assert session.zshift(session.zshift(6562.82, 1), 0) == pytest.approx(6562.82)


def test_the_fork_s_peaks_find_minima_with_a_negative_contrast():
    data = np.array([5, 4, 3, 4, 5, 6, 5, 2, 5, 6], np.float32)
    # the first pixel is held to its right alone; one short of the end, IRAF's test
    # for the end looks only left; the last runs past the data, and is none
    assert rv.find_peaks(data, 0., 1, 0, 10, float(data.min())) == [1.0, 6.0, 9.0]
    assert rv.find_peaks(data, -1., 1, 0, 10, float(data.max())) == [3.0, 8.0]
