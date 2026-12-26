"""colbias, linebias, lineclean and imsurfit against IRAF 2.18's: the type, the pixels and
the world system of what they write, what they print and the bias tasks' log.

tests/data/iraf_imfit holds the images (if_inputs.py), the cases (if_cases.py) and IRAF's
answers (run.py -> imfit.json). One thing differs on purpose: for a Legendre surface of
order 1 in y, IRAF evaluates the fit as if it were a Chebyshev one.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_imfit"
GOLD = json.loads((HERE / "imfit.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"imfit_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("if_cases").CASES
stored = _load("run").stored
DIFFERS = {"is_leg_x"}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    _load("if_inputs").write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case: str, **more):
    task, image, output, params = CASES[case]
    params = {**params, **more}
    cursor, answers = params.pop("_cursor", None), params.pop("_answers", "")
    if cursor is not None:
        Path("cursor").write_text(cursor, encoding="utf-8")
        params |= {"interactive": True, "cursor": "cursor"}
        if task == "lineclean":
            params["lines"] = answers.splitlines()
    if task.endswith("bias"):
        params["logfiles"] = "log"
    root, bracket, section = image.partition("[")
    names = [f"{name}.fits{bracket}{section}" for name in root.split(",")]
    return get_task(task).run(input=names, output=[f"{o}.fits" for o in output.split(",")],
                              **params)


def _pixels(image: dict) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(image["data"]))
    kind = {16: ">i2", -32: ">f4"}[image["bitpix"]]
    return np.frombuffer(raw, kind).reshape(image["shape"])


@pytest.mark.parametrize("case", [c for c in CASES if c not in DIFFERS | {"is_singular"}])
def test_the_image_is_irafs(folder, case):
    result = _run(case)
    for name, wanted in GOLD[case]["images"].items():
        got = stored(folder / f"{name}.fits")
        assert (got["bitpix"], got["bzero"], got["shape"]) == (
            wanted["bitpix"], wanted["bzero"], wanted["shape"])
        ours, theirs = got["data"], _pixels(wanted)
        off = ours != theirs
        assert not off.any(), (int(off.sum()), float(np.abs(ours.astype(float)
                                                            - theirs).max()))
        for key in set(got["header"]) | set(wanted["header"]):
            default = 1.0 if key[:3] == "LTM" and key[3] == key[5] else 0.0
            mine, his = got["header"].get(key, default), wanted["header"].get(key, default)
            if isinstance(his, str) or isinstance(mine, str):
                assert mine == his, key
            else:
                assert mine == pytest.approx(his, rel=1e-9), key
    if CASES[case][0] == "imsurfit":
        assert result.data.get("text", []) == GOLD[case]["err"]


@pytest.mark.parametrize("case", [c for c in CASES if GOLD[c]["log"]])
def test_the_log_is_irafs(folder, case):
    _run(case)

    def said(lines):
        """The log without its dates, nor the .fits harwood writes in the names."""
        out = []
        for line in lines:
            if line.startswith(("COLBIAS:", "LINEBIAS:")):
                line = line.split(":")[0]
            elif line.startswith("# ") and line.count(":") == 2 and "sample" not in line:
                line = "# date"
            out.append(line.replace(".fits", "").replace("[]", ""))
        return out

    assert said((folder / "log").read_text(encoding="utf-8").splitlines()) == \
        said(GOLD[case]["log"])


def test_a_legendre_surface_of_order_1_in_y_is_evaluated_as_legendre(folder):
    """IRAF's own iseval, which imsurfit cleans with, says which of the two is right."""
    from numpy.polynomial import legendre

    _run("is_leg_x")
    ours = stored(folder / "o.fits")["data"].astype(float)
    pixels = stored(folder / "surf.fits")["data"].astype(float)
    x = (np.arange(1, 51) - 25.5) / 25.5
    best = np.polynomial.Legendre(legendre.legfit(x, pixels.mean(axis=0), 3), [-1, 1])(x)
    assert np.abs(ours - best).max() < 0.01
    theirs = _pixels(GOLD["is_leg_x"]["images"]["o"])
    assert np.abs(theirs - best).max() > 30


def test_a_surface_with_too_few_columns_is_refused(folder):
    with pytest.raises(ValueError, match="Cannot fit surface"):
        _run("is_singular")
    assert "Cannot fit surface" in GOLD["is_singular"]["err"][-1]
    assert not (folder / "o.fits").exists()


def test_a_ratio_in_integers_warns_and_pixtype_keeps_it(folder):
    assert any("--pixtype real" in w.fix for w in _run("is_response_int").warnings)
    result = _run("is_response_int", pixtype="real")
    assert not any("--pixtype real" in w.fix for w in result.warnings)
    ratio = stored(folder / "o.fits")["data"]
    assert ratio.dtype.kind == "f" and 0.5 < np.median(ratio) < 1.5


def test_cleaning_needs_a_limit_and_iterations(folder):
    task = get_task("imsurfit")
    base = {"input": ["surf.fits"], "output": ["o.fits"], "xorder": 2, "yorder": 2,
            "type_output": "clean"}
    for more, said in (({}, "niter"), ({"niter": 2}, "sigma"),
                       ({"niter": 2, "upper": 3.0, "xmedian": 3}, "exclusive")):
        with pytest.raises(ValueError, match=said):
            task.run(**base, **more)


@pytest.mark.parametrize("region, key, text", [
    ("rows", "rows", "1-a"), ("circle", "circle", "3 4"), ("border", "border", "0"),
    ("circle", "circle", "200 200 5"), ("sections", "sections", "nofile")])
def test_regions_that_say_nothing_are_refused(folder, region, key, text):
    with pytest.raises((ValueError, FileNotFoundError)):
        get_task("imsurfit").run(input=["surf.fits"], output=["o.fits"], xorder=2, yorder=2,
                                 regions=region, **{key: text})


def test_the_bias_tasks_replace_their_input_and_refuse_a_section(folder):
    params = {"bias": "[65:80,*]", "trim": "[1:64,1:50]"}
    get_task("colbias").run(input=["over.fits"], output=["new.fits"], **params)
    get_task("colbias").run(input=["over.fits"], output=["over.fits"], **params)
    assert np.array_equal(stored(folder / "over.fits")["data"],
                          stored(folder / "new.fits")["data"])
    with pytest.raises(ValueError, match="sections are not allowed"):
        get_task("colbias").run(input=["overr.fits[1:64,*]"], output=["o.fits"])
    with pytest.raises(ValueError, match="asks for 1:90"):
        get_task("linebias").run(input=["overr.fits"], output=["o.fits"], bias="[1:90,*]")


@pytest.mark.parametrize("words, case", [
    (["colbias", "over.fits", "o.fits", "--bias", "[65:80,*]", "--trim", "[1:64,1:50]"],
     "cb_average"),
    (["linebias", "over.fits", "o.fits", "--bias", "[*,51:60]", "--trim", "[1:64,1:50]"],
     "lb_average"),
    (["lineclean", "surf.fits", "o.fits"], "lc_default"),
    (["imsurfit", "surf.fits", "o.fits", "2", "2"], "is_plane")])
def test_each_runs_from_the_command_line(folder, words, case):
    from click.testing import CliRunner

    from harwood.cli.main import app

    done = CliRunner().invoke(app, words)
    assert done.exit_code == 0, done.output
    assert np.array_equal(stored(folder / "o.fits")["data"],
                          _pixels(GOLD[case]["images"]["o"]))
