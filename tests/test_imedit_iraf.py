"""imedit and bpmedit against IRAF 2.18's: the type and the pixels of what they write, the
lines they print and their log.

tests/data/iraf_imedit holds the images (ed_inputs.py), the cursor files (ed_cases.py) and
IRAF's answers (run.py -> imedit.json). What differs on purpose is in DIFFERS, each with a
test of its own below.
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

HERE = Path(__file__).parent / "data" / "iraf_imedit"
GOLD = json.loads((HERE / "imedit.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"imedit_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("ed_cases").CASES
stored = _load("run").stored

DIFFERS = {
    "eq": "IRAF's = needs maxvalue",
    "bp_eq": "the same", "bp_pl": "IRAF loses part of a .pl",
    "bp_asis": "IRAF's bpmedit stops with display=no",
    "gt_i": "IRAF compares the lowest 18 bits",
    "c_last": "IRAF: out of bounds",
    "b_few_sigma": "IRAF adds the noise to what it did not replace",
    "m_edge": "IRAF: the rasters do not match", "n_edge_other": "IRAF: misplaced",
    "init": "IRAF does not write what i began again", "init_none": "the same",
    "two": "IRAF's cursor file is spent on the first image", "two_quit": "the same",
    "log_two": "the same", "place": "written over the input", "place_s": "the same",
    "place_named": "refused by IRAF", "two_there": "written over", "colon_input": "in place",
    "count": "refused", "missing": "refused", "incomplete": "", "incomplete_m": "",
    "bp_none": "tested below", "edit_space": "IRAF reads the pixels from before",
    "fix_one": "IRAF wants four numbers", "comments": "blank lines",
    "f_point": "IRAF does not say that there is no background",
    "colon_show": "", "colon_odd": "", "unknown": "",
    "default_space": "IRAF reads no key", "colon_write_none": "",
}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    _load("ed_inputs").write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case: str, **more):
    task, params, cursor = CASES[case]
    params = {**params, **more}
    Path("cur").write_text("\n".join(cursor) + "\n", encoding="utf-8")
    if task == "imedit":
        one = "[" in params["input"]
        params["input"] = [_fits(n) for n in
                           ([params["input"]] if one else params["input"].split(","))]
        params["output"] = ",".join(_fits(n) for n in params["output"].split(","))
        params["format"] = "iraf"
    else:
        params.setdefault("images", "im2")
        params["images"] = [_fits(n) for n in params["images"].split(",")]
    return get_task(task).run(cursor="cur", **params)


def _fits(name: str) -> str:
    root, bracket, section = name.partition("[")
    return f"{root}.fits{bracket}{section}" if root else ""


def _pixels(image: dict) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(image["data"]))
    kind = {16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}[image["bitpix"]]
    return np.frombuffer(raw, kind).reshape(image["shape"])


def _said(lines) -> list[str]:
    out = []
    for line in lines:
        line = line.replace("\a", "").replace(".fits", "")
        if line.strip() not in ("", "again:"):
            out.append(line.rstrip())
    return out


@pytest.mark.parametrize("case", [c for c in CASES if c not in DIFFERS])
def test_the_pixels_are_irafs(folder, case):
    fresh = {p.name: stored(p) for p in folder.iterdir() if p.suffix in (".fits", ".pl")}
    result = _run(case)
    for name, wanted in GOLD[case]["images"].items():
        got, theirs = stored(folder / name) if (folder / name).exists() else None, \
            _pixels(wanted)
        if got is None:                 # nothing changed: IRAF writes a copy
            np.testing.assert_array_equal(theirs, fresh[f"{CASES[case][1]['input']}.fits"]
                                          ["data"])
            continue
        assert (got["bitpix"], got["bzero"], got["shape"]) == (
            wanted["bitpix"], wanted["bzero"], wanted["shape"])
        ours = got["data"]
        if case == "b_d":
            # IRAF rounds the whole box to single precision; harwood leaves what it does
            # not replace as it was.
            before = fresh["d.fits"]["data"]
            same = ours == before
            # The input is computed here, and another processor's last bit may differ.
            left = np.isclose(theirs[same], before[same], rtol=1e-15, atol=0)
            np.testing.assert_array_equal(theirs[same], np.where(
                left, theirs[same], before[same].astype(np.float32)))
            ours, theirs = ours[~same], theirs[~same]
        np.testing.assert_array_equal(ours, theirs, err_msg=name)
    written = {p.name for p in folder.iterdir() if p.suffix in (".fits", ".pl")
               and not p.name.endswith(".bpm.fits")}          # harwood's DQ, for IRAF
    assert written - set(fresh) <= set(GOLD[case]["images"])
    text = _said(result.data.get("text", []))
    assert sorted(text) == sorted(_said(GOLD[case]["out"] + GOLD[case]["err"]))


@pytest.mark.parametrize("case", ["log", "colon_set"])
def test_the_log_is_irafs_and_says_more(folder, case):
    _run(case)
    ours = (folder / "log").read_text(encoding="utf-8").replace(".fits", "").splitlines()
    theirs = GOLD[case]["log"]
    more = [line for line in ours if line not in theirs]
    assert [line for line in ours if line in theirs] == theirs
    assert more == ({"log": [":maxvalue 100000.", ":search -2.", ":radius 4.", "20 5 1 ="],
                     "colon_set": []}[case])


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("bp_")
                                  and (c not in DIFFERS or c == "bp_none")])
def test_a_pl_is_edited_as_a_fits_mask_is(folder, case):
    """IRAF's answers are for the mask in FITS: in a .pl it loses part of the regions."""
    images = CASES[case][1]["images"].replace("im2", "im")
    result = _run(case, images=images)
    np.testing.assert_array_equal(stored(folder / "m.pl")["data"],
                                  _pixels(GOLD[case]["images"]["mf.fits"]))
    if result.data["rows"][-1]["changed"]:      # the mask as it was, kept
        assert result.outputs[0].name == "m.pl" and result.outputs[0].parent != Path(".")


def test_iraf_loses_part_of_a_pl(folder):
    before = stored(folder / "m.pl")["data"]
    _run("bp_pl")
    np.testing.assert_array_equal(stored(folder / "m.pl")["data"], before)
    theirs = _pixels(GOLD["bp_pl"]["images"]["m.pl"])
    assert (theirs[4:9, 5:12] == 1).sum() < (before[4:9, 5:12] == 1).sum()


def test_images_without_a_mask_are_said_and_passed_over(folder):
    result = _run("bp_none")
    said = [w.message for w in result.warnings]
    assert said[0].startswith("No BPM keyword (none") and "nowhere.pl" in said[1]


@pytest.mark.parametrize("case, name", [("eq", "r"), ("bp_eq", "mf")])
def test_equal_works_without_maxvalue(folder, case, name):
    before = stored(folder / f"{name}.fits")["data"]
    _run(case)
    after = stored(folder / ("o.fits" if case == "eq" else "mf.fits"))["data"]
    x, y = (20, 5) if case == "eq" else (10, 7)
    value = CASES[case][1].get("value", 0)
    np.testing.assert_array_equal(after, np.where(before == before[y - 1, x - 1], value,
                                                  before))
    assert not GOLD[case]["images"]


def test_a_long_integer_is_compared_whole(folder):
    before = stored(folder / "i.fits")["data"]
    _run("gt_i")
    after = stored(folder / "o.fits")["data"]
    np.testing.assert_array_equal(after, np.where(before >= before[21, 27], 1, before))
    theirs = _pixels(GOLD["gt_i"]["images"]["o.fits"])
    assert theirs[24, 9] == before[24, 9] > before[21, 27]      # the hot pixel, left alone


def test_the_last_line_can_be_interpolated(folder):
    before = stored(folder / "r.fits")["data"]
    _run("c_last")
    after = stored(folder / "o.fits")["data"]
    changed = np.argwhere(after != before)
    assert changed[:, 0].tolist() == [33] and changed[0, 1] in (17, 18, 19, 20)


def test_no_noise_where_nothing_was_replaced(folder):
    result = _run("b_few_sigma")
    assert not (folder / "o.fits").exists()
    assert "Insufficient background" in result.data["text"][0]


@pytest.mark.parametrize("case", ["m_edge", "n_edge_other"])
def test_a_copy_near_an_edge_is_the_star_in_its_place(folder, case):
    before = stored(folder / "r.fits")["data"].astype(float)
    _run(case)
    after = stored(folder / "o.fits")["data"].astype(float)
    changed = np.argwhere(np.abs(after - before) > 0) + 1
    x, y = (2, 3) if case == "m_edge" else (38, 22)
    assert changed[:, 1].min() >= x - 2 and changed[:, 1].max() <= x + 2
    assert changed[:, 0].min() >= y - 2 and changed[:, 0].max() <= y + 2
    if case == "m_edge":
        assert after[2, 1] - before[2, 1] == pytest.approx(4000, rel=0.05)


def test_what_is_measured_is_the_edited_image(folder):
    result = _run("edit_space")
    assert "z=926" in result.data["text"][0]
    assert "z=9000" in GOLD["edit_space"]["out"][0]     # the pixel that is gone


def test_starting_over_leaves_only_what_came_after(folder):
    before = stored(folder / "r.fits")["data"]
    _run("init")
    after = stored(folder / "o.fits")["data"]
    assert after[24, 9] == before[24, 9] and after[10, 11] != before[10, 11]
    assert not _run("init_none").outputs


def test_each_image_has_the_whole_cursor_file(folder):
    _run("two")
    for name, source in (("o", "r"), ("o2", "s")):
        changed = stored(folder / f"{name}.fits")["data"] != stored(
            folder / f"{source}.fits")["data"]
        assert changed[24, 9] and changed[21, 27]


def test_q_leaves_the_rest_of_the_file_to_the_next_image(folder):
    _run("two_quit")
    for name in ("o", "o2"):
        np.testing.assert_array_equal(
            stored(folder / f"{name}.fits")["data"],
            _pixels(GOLD["two_quit"]["images"][f"{name}.fits"]))


@pytest.mark.parametrize("case", ["place", "place_s"])
def test_naming_the_input_writes_over_it_with_irafs_pixels(folder, case):
    name = CASES[case][1]["input"]
    _run(case, output=name)
    np.testing.assert_array_equal(stored(folder / f"{name}.fits")["data"],
                                  _pixels(GOLD[case]["images"][f"{name}.fits"]))


def test_without_output_the_input_is_left_alone(folder):
    before = (folder / "r.fits").read_bytes()
    result = _run("place")
    assert (folder / "r.fits").read_bytes() == before
    assert result.outputs[0].parent.parent.name == "output"


def test_input_at_the_cursor_goes_on_with_another_image(folder):
    result = _run("colon_input")
    np.testing.assert_array_equal(stored(folder / "o.fits")["data"],
                                  _pixels(GOLD["colon_input"]["images"]["o.fits"]))
    other = next(p for p in result.outputs if p.name == "s.fits")
    np.testing.assert_array_equal(stored(other)["data"],
                                  _pixels(GOLD["colon_input"]["images"]["s.fits"]))


def _session(folder, case: str, **more):
    """The core's session, driven as the task drives it."""
    from harwood.core import images, imedit

    data = images.read("r.fits")[0].astype(np.float32)
    session = imedit.Session(data, "r", settings=imedit.Settings(**more),
                             store=lambda v: v.astype(np.float32))
    return session, data


def test_what_was_typed_repeats_the_session(folder):
    """The log has the positions the search moved to, as IRAF's; what was typed gives the
    same pixels again."""
    from harwood.core import imedit

    Path("cur").write_text("\n".join(CASES["log"][2]) + "\n", encoding="utf-8")
    first, once = _session(folder, "log", maxvalue=1e5)
    for event in imedit.read_cursor("cur"):
        first.feed(event)
    Path("again").write_text("\n".join(first.typed) + "\n", encoding="utf-8")
    second, twice = _session(folder, "log")
    for event in imedit.read_cursor("again"):
        second.feed(event)
    np.testing.assert_array_equal(twice, once)
    assert first.changes == second.changes > 10


def test_a_log_without_a_search_repeats_the_edits(folder):
    _run("log", search=0.0, sigma=0.0)
    lines = (folder / "log").read_text(encoding="utf-8").splitlines()
    assert "t" not in lines and ":search 0." in lines
    Path("again").write_text("\n".join(lines), encoding="utf-8")
    get_task("imedit").run(input=["r.fits"], output="p.fits", cursor="again", format="iraf")
    np.testing.assert_array_equal(stored(folder / "p.fits")["data"],
                                  stored(folder / "o.fits")["data"])


def test_what_was_changed_is_flagged_and_the_variance_kept(folder):
    from astropy.io import fits

    before = fits.getdata("r.fits")

    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(before, name="SCI"),
                  fits.ImageHDU(before / 2, name="VAR"),
                  fits.ImageHDU(np.zeros(before.shape, np.int16), name="DQ")]).writeto(
                      "w.fits")
    Path("c").write_text("10 25 1 b\n", encoding="utf-8")
    get_task("imedit").run(input=["w.fits"], output="x.fits", cursor="c")
    with fits.open("x.fits") as hdul:
        changed = hdul["SCI"].data != before
        assert changed.any() and np.array_equal(hdul["DQ"].data != 0, changed)
        np.testing.assert_array_equal(hdul["VAR"].data, before / 2)


def test_an_unfinished_pair_is_said(folder):
    assert any("second position" in w.message for w in _run("incomplete").warnings)


def test_a_bare_colon_shows_and_a_value_sets(folder):
    text = _run("colon_show").data["text"]
    assert text[:4] == ["angh -33.", "angv 25.", "aperture circular", "autodisplay yes"]
    text = _run("colon_odd").data["text"]
    assert "Unknown aperture type" in text and "xorder 0" in text and "angh 20." in text


# ------------------------------------------------------------------ the window

@pytest.fixture
def in_window(folder, monkeypatch):
    """Runs a task with these keys pressed in its window: (key, x, y) or ':command'."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore

    from harwood.core import display
    from harwood.viewer._qt import application
    from harwood.viewer.window import HarwoodWindow

    display.reset()
    monkeypatch.setenv("HARWOOD_DISPLAY", "native")
    application()
    window = HarwoodWindow()
    window.show()

    def run(task: str, keys: list, **params):
        def press():
            for key in keys:
                if isinstance(key, str):
                    window.run_line(key)
                else:
                    window._cursor = key[1:]
                    assert window._key(key[0])

        waiting = window.wait_for_examine

        def wait_then_press():
            QtCore.QTimer.singleShot(0, press)
            waiting()

        monkeypatch.setattr(window, "wait_for_examine", wait_then_press)
        return get_task(task).run(**params)

    run.window = window
    yield run
    display.reset()


def test_the_window_gives_the_pixels_of_the_cursor_file(folder, in_window):
    result = in_window("imedit", [
        ("b", 10, 25), (" ", 12, 11), ("a", 26, 20), ("a", 30, 24), ("g", 1, 1), ("E", 5, 5),
        ("E", 15, 12), ("6", 1, 1), ("P", 1, 1), ("0", 1, 1), ":radius 3", ("b", 12, 11),
        ("q", 1, 1)], input=["r.fits"], output="w.fits", format="iraf")
    keys = next(p for p in result.outputs if p.suffix == ".cur")
    get_task("imedit").run(input=["r.fits"], output="f.fits", cursor=str(keys), format="iraf")
    ours = stored(folder / "w.fits")["data"]
    np.testing.assert_array_equal(ours, stored(folder / "f.fits")["data"])
    np.testing.assert_array_equal(in_window.window.frames[1].data.astype(np.float32), ours)
    assert in_window.window.key_hook is None and in_window.window.hook_capitals == ""


def test_capital_q_throws_the_changes_away(folder, in_window):
    result = in_window("imedit", [("b", 10, 25), ("Q", 1, 1)], input=["r.fits"],
                       output="w.fits")
    assert not result.outputs and not (folder / "w.fits").exists()
    assert "threw the changes away" in result.warnings[0].message


def test_a_mask_is_edited_over_its_image(folder, in_window):
    result = in_window("bpmedit", [":value 1", ("e", 30, 10), ("q", 1, 1)], images=["im.fits"])
    mask = stored(folder / "m.pl")["data"]
    assert mask[9, 29] == 1 and mask[6, 8] == 1
    frame = in_window.window.frames[1]
    assert frame.quality[9, 29] == 1 and frame.data.max() > 1000    # the image, not the mask
    assert result.data["rows"][0]["changed"] == 13
