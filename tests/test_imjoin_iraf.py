"""imjoin and im3dtran against IRAF 2.18's: what they print, and the type, the pixels and
the world system of what they write.

tests/data/iraf_imjoin holds the images (ij_inputs.py), the cases (ij_cases.py) and IRAF's
answers (run.py -> imjoin.json). One thing differs on purpose: for the two orders that are
not their own inverse, 231 and 312, IRAF's Lterm is the inverse permutation.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_imjoin"
GOLD = json.loads((HERE / "imjoin.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"imjoin_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("ij_cases").CASES
stored = _load("run").stored


@pytest.fixture
def folder(tmp_path, monkeypatch):
    _load("ij_inputs").write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case: str):
    task, params = CASES[case]
    params = {k: v for k, v in params.items() if k != "len_blk"}      # IRAF's memory
    if task == "imjoin":
        params["input"] = params["input"].replace("[*,*,1],", "[*,*,1]|").replace(
            "[2:4,*],", "[2:4,*]|").replace("fits,", "fits|")
        params["input"] = [params["input"].replace("|", ",")]
    return get_task(task).run(**params)


def _ltm(header: dict) -> np.ndarray:
    return np.array([[header.get(f"LTM{i}_{j}", 0.0) for i in (1, 2, 3)] for j in (1, 2, 3)])


@pytest.mark.parametrize("case", [c for c in CASES if GOLD[c]["images"]])
def test_the_image_is_irafs(folder, case):
    result = _run(case)
    gold = GOLD[case]
    assert result.data.get("text", []) == gold["out"]
    for name, wanted in gold["images"].items():
        got = stored(folder / f"{name}.fits")
        ours, theirs = got.pop("header"), dict(wanted["header"])
        assert got == {k: v for k, v in wanted.items() if k != "header"}
        params = CASES[case][1]
        order = [params.get(f"new_{k}", d) - 1 for k, d in zip("xyz", (3, 2, 1), strict=True)]
        if order in ([1, 2, 0], [2, 0, 1]):
            source = stored(folder / f"{params['input']}.fits")["header"]
            before = _ltm(source) if "LTM1_1" in source else np.eye(3)
            np.testing.assert_allclose(_ltm(ours), before[order], atol=1e-15)
            for head in (ours, theirs):
                for key in [k for k in head if k.startswith(("LTM", "LTV"))]:
                    del head[key]
        if case in ("section", "sections_same"):
            # harwood's images.read moves the header with a section and leaves out what is
            # its default, and the axis a section drops; IRAF's mwcs writes both
            theirs = {k: v for k, v in theirs.items() if k in ours}
            assert {"CRVAL1", "CRPIX1", "CD1_1", "CRPIX2"} <= set(theirs)
        else:
            assert set(ours) == set(theirs)
        for key, value in theirs.items():
            if isinstance(value, float):
                assert ours[key] == pytest.approx(value, rel=1e-14, abs=1e-15), key
            else:
                assert ours[key] == value, key


@pytest.mark.parametrize("case, said", [
    ("bad_size", "unequal sizes in the non-join dimension"),
    ("bad_dims", "different dimensions"), ("bad_join", "cannot be joined along axis 3"),
    ("t_repeated", "Invalid mapping"), ("t_same_twice", "Invalid mapping"),
    ("t_counts", "Number of input and output images not the same")])
def test_what_iraf_refuses_is_refused_with_a_reason(folder, case, said):
    assert not GOLD[case]["images"]
    with pytest.raises(ValueError, match=said):
        _run(case)
    assert not (folder / "o.fits").exists()


def test_an_image_that_is_not_a_cube_is_left_out(folder):
    result = get_task("im3dtran").run(input="a,cube1", output="o,o2")
    assert [p.name for p in result.outputs] == ["o2.fits"]
    assert "not 3D" in str(result.warnings[0])


@pytest.mark.parametrize("order", [(2, 3, 1), (3, 1, 2)])
def test_the_physical_pixel_is_the_inputs(folder, order):
    """What IRAF gets wrong: logical axis k must be the input's axis order[k]."""
    get_task("im3dtran").run(input="cube1", output="o", new_x=order[0], new_y=order[1],
                             new_z=order[2])
    ltm = _ltm(stored(folder / "o.fits")["header"])
    assert [int(np.argmax(row)) + 1 for row in ltm] == list(order)


def test_the_inverse_order_brings_the_cube_back(folder):
    get_task("im3dtran").run(input="tilt", output="o", new_x=2, new_y=3, new_z=1)
    get_task("im3dtran").run(input="o", output="back", new_x=3, new_y=1, new_z=2)
    before, after = stored(folder / "tilt.fits"), stored(folder / "back.fits")
    assert before["data"] == after["data"]
    for key in ("CRPIX1", "CRPIX2", "CRPIX3", "CD1_2", "CD2_3", "CRVAL3"):
        assert after["header"][key] == pytest.approx(before["header"][key])


def _shell(*words: str):
    from click.testing import CliRunner

    from harwood.cli.main import app

    return CliRunner().invoke(app, list(words))


def test_both_run_from_the_command_line(folder):
    done = _shell("imjoin", "a.fits,b.fits", "wide.fits", "1")
    assert done.exit_code == 0, done.output
    assert "Join: b.fits size: 5 X 6  ->  wide.fits[9:13,1:6]" in done.output
    done = _shell("im3dtran", "cube1.fits", "turned.fits", "--new-x", "3", "--new-y", "1",
                  "--new-z", "2")
    assert done.exit_code == 0, done.output
    assert stored(folder / "turned.fits")["shape"] == [4, 5, 3]
