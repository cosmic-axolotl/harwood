"""apfile against IRAF 2.18's: what it says, the corrections, the best magnitudes and the
log, line for line, on photometry in columns of one's own.

When an image's stars are not together in the files IRAF sorts them, and its sort swaps
magnitudes with errors (phsort.x, ph_5r3isort: `swapr (d4[l,i], d5[l,j])`), after which its
fit does not converge; harwood's does, and gives what the same stars give in order.

tests/data/iraf_apfile holds the cases (af_cases.py), what writes their files
(af_inputs.py) and IRAF's answers (run.py -> apfile.json).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_apfile"
GOLD = json.loads((HERE / "apfile.json").read_text(encoding="utf-8"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"apfile_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("af_cases").CASES
SORTED = ("other", "two")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    _load("af_inputs").write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case: str, **more):
    files, columns, params = CASES[case]
    return get_task("apfile").run(photfiles=files.split(","), incolumns=columns, naperts=20,
                                  apercors="o.apercors", magfile="o.mags", logfile="o.log",
                                  **params, **more)


@pytest.mark.parametrize("case", [c for c in CASES if c not in (*SORTED, "few", "many")])
def test_apfile_writes_what_iraf_writes(folder, case):
    result = _run(case)
    notes = [str(w).splitlines()[0] for w in result.warnings if "airmass" in str(w)]
    assert len(notes) == sum("Setting airmass" in line for line in GOLD[case]["out.txt"])
    for name in ("o.apercors", "o.mags", "o.log"):
        ours = (folder / name).read_text(encoding="utf-8").splitlines()
        iraf = GOLD[case][name]
        if name == "o.log":                         # the time it was run
            assert ours[0].startswith("NEW LOGFILE ENTRY AT")
            ours, iraf = ours[1:], iraf[1:]
        assert ours == iraf, name


@pytest.mark.parametrize("case", SORTED)
def test_stars_that_are_not_together_are_sorted_as_iraf_meant(folder, case):
    assert GOLD[case]["out.txt"] == ["Error: The cog model fit did not converge"]
    result = _run(case)
    assert result.data["converged"]
    want = [line.split() for line in GOLD["plain"]["o.apercors"][2:]]
    got = [line.split() for line in
           (folder / "o.apercors").read_text(encoding="utf-8").splitlines()[2:]]
    assert {row[0] for row in got} == {row[0] for row in want}
    for name, value, error in got:
        _, there, there_error = next(row for row in want if row[0] == name)
        assert float(value) == pytest.approx(float(there), abs=2e-5)
        assert float(error) == pytest.approx(float(there_error), abs=2e-5)


@pytest.mark.parametrize("case, said", [("few", "Too few fields"),
                                        ("many", "Too many fields")])
def test_incolumns_must_name_ten_columns(folder, case, said):
    assert any(said in line for line in GOLD[case]["err.txt"])
    with pytest.raises(ValueError, match=said):
        _run(case)
    assert not (folder / "o.apercors").exists()


def test_apfile_and_mkapfile_agree_on_the_same_photometry(folder):
    """The columns txdump writes for mkapfile, read by apfile."""
    source = _load("af_inputs").SOURCE
    names = (source / "all.lis").read_text(encoding="utf-8").split()[:6]
    get_task("mkapfile").run(photfiles=[str(source / n) for n in names], naperts=20,
                             apercors="m.apercors")
    _run("plain")
    assert (folder / "m.apercors").read_text(encoding="utf-8") == (
        folder / "o.apercors").read_text(encoding="utf-8")


def test_it_runs_from_the_command_line(folder):
    from click.testing import CliRunner

    from harwood.cli.main import app

    done = CliRunner().invoke(app, ["apfile", "plain.txt", CASES["plain"][1], "20",
                                    "o.apercors"])
    assert done.exit_code == 0, done.output
    assert (folder / "o.apercors").read_text(encoding="utf-8").splitlines() == \
        GOLD["plain"]["o.apercors"]
