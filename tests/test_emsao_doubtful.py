"""harwood's own warnings on an emsao velocity the lines do not bear out (not RVSAO's:
its log and stdout stay as they were). The spectra are tests/data/iraf_emsao's: the
synthetic NGC 660 nucleus measured right, and from a guess far off (RVSAO's own
guess_off case: H-alpha and [N II] taken for each other's neighbours)."""

from __future__ import annotations

import sys
from pathlib import Path

from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_emsao"
sys.path.insert(0, str(HERE))
from em_cases import CASES  # noqa: E402
from em_inputs import write  # noqa: E402


def _warnings(tmp_path, monkeypatch, case):
    write(tmp_path)
    monkeypatch.chdir(tmp_path)
    spectra, params, cont = CASES[case]
    result = get_task("emsao").run(spectra=spectra.split(","), displot=False,
                                   logfiles="", **params, **cont)
    return [w for w in result.warnings if "taken" in w.message
            or "not a measurement" in w.message]


def test_a_velocity_the_lines_agree_on_brings_no_warning(tmp_path, monkeypatch):
    assert _warnings(tmp_path, monkeypatch, "ngc") == []


def test_a_velocity_on_one_line_of_several_is_flagged(tmp_path, monkeypatch):
    found = _warnings(tmp_path, monkeypatch, "guess_off")
    assert len(found) == 1
    assert found[0].level == "warning"
    assert "one line (S1) of 3" in found[0].message
    assert "--czguess" in found[0].fix
