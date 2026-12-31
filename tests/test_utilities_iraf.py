"""IRAF's utilities package against IRAF 2.18: bases, detab, entab, lcase, polyfit, split,
surfit, translit, ucase and urand. tests/data/iraf_utilities has the cases (ut_cases.py), and
what IRAF's cl said and wrote (run.py -> utilities.json)."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import polyfit, texttools
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_utilities"
GOLD = json.loads((HERE / "utilities.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE))
from ut_cases import BINARY, CASES, FILES  # noqa: E402

POSITIONAL = {"bases": ["i"], "urand": ["nlines", "ncols"], "polyfit": ["input", "order"],
              "surfit": ["input"], "split": ["input", "output"],
              "translit": ["infile", "from_string", "to_string"]}
SHORT = {"scale": "scale_factor"}
#: Where IRAF is wrong; each has its own test below.
OTHERWISE = {
    "ba_m200", "ba_m256", "ba_m40000", "ba_m65537", "ba_m2147483647", "ba_m4",
    "de_past", "de_bad",
    "tr_order", "tr_rev", "tr_dash", "tr_sp",
    "sp_odd", "sp_bin", "sp_even",
    "po_few", "po_flat", "po_eight", "po_ten", "po_order12", "po_bigthree", "po_many",
    "po_manytwo", "su_inst", "su_few", "su_sing"}


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    for name, text in FILES.items():
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    for name, data in BINARY.items():
        (tmp_path / name).write_bytes(data)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case):
    task, args = CASES[case]
    params, names = {}, list(POSITIONAL.get(task, ["files"]))
    for word in shlex.split(args.replace("\\n", "\\\\n").replace("@", case)):
        key, equals, value = word.partition("=")
        if equals:
            params[SHORT.get(key, key)] = value.replace("\\\\", "\\")
        elif word[-1] in "+-" and len(word) > 3:
            params[word[:-1]] = word[-1] == "+"
        else:
            name = names.pop(0)
            word = word.replace("\\\\", "\\")
            params[name] = [word] if (task, name) == ("polyfit", "input") or name == "files" \
                else word
    return get_task(task).run(**params)


def _said(case) -> list[str]:
    """IRAF's lines but the complaints about lines of the input, and the piece that split
    makes and deletes."""
    lines = (GOLD[case]["out"] or "").split("\n")
    return [x for x in (lines[:-1] if lines[-1] == "" else lines)
            if not x.endswith(("item ignored", "[deleted; exit]"))]


@pytest.mark.parametrize("case", [c for c in CASES if c not in OTHERWISE])
def test_the_lines_and_files_are_irafs(case, folder):
    result = _run(case)
    assert result.stdout == _said(case)
    for suffix, text in GOLD[case].get("files", {}).items():
        assert (folder / f"{case}.{suffix}").read_bytes() == text.encode("latin-1")
    if "pixels" in GOLD[case]:
        with fits.open(folder / f"{case}.fits", memmap=False) as hdus:
            np.testing.assert_array_equal(
                hdus[0].data.ravel(), np.array(GOLD[case]["pixels"], dtype=np.float32))
            for key, value in GOLD[case]["header"].items():
                assert hdus[0].header[key] == pytest.approx(value, rel=1e-14), key


# ------------------------------------------------------------- bases

def test_bits_of_negative_numbers():
    """IRAF writes zeros for 32 bits, and takes -256 to -129 as a byte, which ends in 127."""
    assert _run("ba_m4").stdout[1] == (
        "         -3  FFFFFFFDx  37777777775b  1111 1111 1111 1111 1111 1111 1111 1101"
        "  4294967293")
    assert _run("ba_m65537").stdout[1].endswith("1111 1111 1111 1111  4294901759")
    assert "1111 1111 0011 1000" in _run("ba_m200").stdout[1]
    assert "FF00x" in _run("ba_m256").stdout[1]
    assert "FFFF63C0x" in _run("ba_m40000").stdout[1]
    assert _run("ba_m2147483647").stdout[1].startswith("-2147483647  80000001x")


@pytest.mark.parametrize("text", ["-200", "-256", "-40000", "-65537", "-2147483648",
                                  "4294967295", "77", "-1"])
def test_bases_are_the_number(text):
    result = get_task("bases").run(i=text, verbose=False)
    bits = 8 * result.data["bytes"]
    fields = result.stdout[0].split()
    low = int(text) % 2 ** bits
    assert int(fields[1][:-1], 16) == int(fields[2][:-1], 8) == low
    assert int("".join(fields[3:3 + bits // 4]), 2) == low


def test_integers_as_the_cl_and_others_write_them():
    for text, value in {"0x1F": 31, "1fx": 31, "0ffx": 255, "0b101": 5, "17b": 15, "0o17": 15,
                        "-10x": -16, "+3": 3}.items():
        assert texttools.integer(text) == value
    assert texttools.integer("18b") is None and texttools.integer("abcx") is None


def test_bases_that_do_not_fit():
    assert "8 bits" in str(get_task("bases").run(i="300", nbyte="1").warnings[0])
    for text, said in (("4294967296", "32 bits"), ("one", "not an integer")):
        with pytest.raises(ValueError, match=said):
            get_task("bases").run(i=text)


# ------------------------------------------------------------- tabs and characters

def test_a_tab_past_the_last_stop():
    """IRAF fills the line to 1023 characters, and loses what came after the tab."""
    assert _run("de_past").stdout[:2] == ["a b c", "  x"]
    assert _run("de_past").stdout[2] == "12345678 y"
    assert _run("de_past").stdout[-1] == "end   of "
    assert "\t" not in _run("en_past").stdout[2]


@pytest.mark.parametrize("tablist", ["9 +8", "5 +4", "4 9 20", "3", ""])
def test_detab_undoes_entab(tablist):
    text = FILES["blanks.txt"].split("\n")[:-1]
    stop = texttools.tab_stops(tablist)
    tabbed = [texttools.entab(line, tablist) for line in text]
    assert [texttools.detab(line, stop) for line in tabbed] == text


def test_tab_stops_that_are_not():
    for tablist in ("x", "9 +0", "4 z", "+8", "-3"):
        with pytest.raises(ValueError, match="list of tab stops"):
            get_task("detab").run(files=["tabs.txt"], tablist=tablist)


def test_characters_go_in_the_order_given():
    """IRAF has both sets in the order of ASCII: ba -> xy makes an a of IRAF's an x."""
    assert _run("tr_order").stdout[0] == "Hello World, yxc ABC xyz 019"
    assert _run("tr_rev").stdout[1] == "332211  333---222"
    assert _run("tr_lead").stdout[1] == "22bbcc  222111bbb"
    assert _run("tr_dash").stdout[1] == "__bbcc  ___...bbb"
    assert _run("tr_digits").stdout[0].endswith("980")


def test_collapse_when_the_sets_are_as_long():
    assert _run("tr_sp").stdout[7:10] == ["aaa---bbb", "Line", "3:"]


def test_letters_with_accents(folder):
    (folder / "pt.txt").write_text("Emissão ÇÃO ß\n", encoding="utf-8")
    assert get_task("ucase").run(files=["pt.txt"]).stdout == ["EMISSÃO ÇÃO ß"]
    assert get_task("lcase").run(files=["pt.txt"]).stdout == ["emissão ção ß"]
    (folder / "old.txt").write_bytes("Observação\n".encode("latin-1"))
    assert get_task("translit").run(infile="old.txt", from_string="çã",
                                    to_string="ca").stdout == ["Observacao"]


def test_many_files_each_in_its_own(folder):
    result = get_task("ucase").run(files=["text.txt", "other.txt"])
    assert result.stdout is None
    assert (folder / "other.txt.uc").read_text() == "SECOND FILE\nTWO\n"
    with pytest.raises(FileExistsError, match="already exists"):
        get_task("ucase").run(files=["text.txt", "other.txt"])
    get_task("lcase").run(files=["text.txt", "other.txt"])
    assert (folder / "text.txt.lc").read_text() == FILES["text.txt"].lower()


def test_translit_without_a_second_set():
    with pytest.raises(ValueError, match="nothing to change them into"):
        get_task("translit").run(infile="text.txt", from_string="abc")
    with pytest.raises(ValueError, match="no character"):
        get_task("translit").run(infile="text.txt", from_string="^", to_string="a")


# ------------------------------------------------------------- split and urand

@pytest.mark.parametrize("case, sizes, at", [
    ("sp_bin", [400, 400, 227], [1, 401, 801]),
    ("sp_odd", [301, 301, 301, 124], [1, 302, 603, 904]), ("sp_even", [512, 512], [1, 513])])
def test_split_counts_in_bytes(case, sizes, at, folder):
    """IRAF counts in characters of two bytes, and gives an odd file one byte more."""
    result = _run(case)
    source = CASES[case][1].split()[0]
    assert [f.stat().st_size for f in result.outputs] == sizes
    assert b"".join(f.read_bytes() for f in result.outputs) == BINARY[source]
    assert [int(line.split()[-1]) for line in result.stdout] == at


def test_split_says_what_did_not_fit(folder):
    assert "did not fit in 2 files" in str(_run("sp_max").warnings[0])
    assert not _run("sp_exact").warnings
    with pytest.raises(FileExistsError, match="already exists"):
        _run("sp_max")


def test_urand_from_the_clock_and_past_32_bits():
    assert get_task("urand").run(seed=None).data["seed"] > 1_400_000_000
    with pytest.raises(ValueError, match="32 bits"):
        get_task("urand").run(seed=2 ** 31)


# ------------------------------------------------------------- polyfit

@pytest.mark.parametrize("file, order", [("xy.txt", 8), ("xy.txt", 10), ("xy.txt", 12),
                                         ("big.txt", 3), ("flat.txt", 1), ("many.txt", 1)])
@pytest.mark.parametrize("weighting", ["uniform", "statistical"])
def test_the_fit_is_the_least_squares(file, order, weighting):
    """Where IRAF gives zeros, or a curve far from the points. From exact fractions."""
    from fractions import Fraction

    rows = [[float(v) for v in line.split()[:2]] for line in FILES[file].splitlines()]
    x, y = zip(*rows, strict=True)
    fit = polyfit.polyfit(x, y, [0.0] * len(x), order, weighting)
    w = [Fraction(1) if weighting == "uniform" else 1 / abs(Fraction(v or 1.0)) for v in y]
    xs = [Fraction(v) for v in x]
    size = order + 1
    m = [[Fraction(0)] * size + [Fraction(0)] + [Fraction(int(i == j)) for j in range(size)]
         for i in range(size)]
    for xi, yi, wi in zip(xs, y, w, strict=True):
        p = [xi ** k for k in range(size)]
        for i in range(size):
            for j in range(size):
                m[i][j] += wi * p[i] * p[j]
            m[i][size] += wi * p[i] * Fraction(yi)
    for i in range(size):
        pivot = m[i][i]
        m[i] = [v / pivot for v in m[i]]
        for k in range(size):
            if k != i:
                m[k] = [a - m[k][i] * b for a, b in zip(m[k], m[i], strict=True)]
    exact = [float(m[i][size]) for i in range(size)]
    left = sum(wi * (Fraction(yi) - sum(m[k][size] * xi ** k for k in range(size))) ** 2
               for xi, yi, wi in zip(xs, y, w, strict=True)) / (len(x) - size)
    scale = float(left) if weighting == "uniform" else 1.0
    errors = [(float(m[i][size + 1 + i]) * scale) ** 0.5 for i in range(size)]
    for a, b, s, t in zip(fit.a, exact, fit.sigma, errors, strict=True):
        assert a == pytest.approx(b, abs=0.011 * t + 1e-5 * max(map(abs, y)))
        assert s == pytest.approx(t, rel=0.011, abs=1e-5)


def test_fits_that_iraf_does_not_do():
    assert _run("po_flat").stdout[0].split() == ["5.", "0."]
    eight = _run("po_eight")
    assert "double precision" in str(eight.warnings[0])
    assert eight.stdout[0].split()[0] == "2.974349"
    big = _run("po_bigthree")
    assert big.data["fits"]["big.txt"]["stdev"] < 1.45
    assert big.data["fits"]["big.txt"]["points"] == 20
    assert _run("po_many").data["fits"]["many.txt"]["points"] == 1005
    assert len(_run("po_order12").stdout[0].split()) == 13


def test_the_first_thousand_points_are_irafs(folder):
    """IRAF stops there without a word."""
    (folder / "many.txt").write_text("".join(FILES["many.txt"].splitlines(True)[:1000]))
    assert _run("po_many").stdout == _said("po_many")
    assert _run("po_manytwo").stdout == _said("po_manytwo")


def test_polyfit_says_what_it_leaves_out(folder):
    result = _run("po_badi")
    assert "error of zero" in str(result.warnings[0])
    assert "5, 7" in str(result.warnings[1])
    (folder / "same.txt").write_text("1 2\n1 3\n1 4\n")
    for case in ({"input": ["same.txt"], "order": 1}, {"input": ["two.txt"], "order": 2}):
        with pytest.raises(ValueError, match="Not enough data"):
            get_task("polyfit").run(**case)
    through = get_task("polyfit").run(input=["two.txt"], order=1)
    assert "every point" in str(through.warnings[0])


# ------------------------------------------------------------- surfit

def test_the_fourth_column_is_the_error(folder):
    """As IRAF's help says; its program takes 1 / z**2."""
    rows = [line.split() for line in FILES["xyzw.txt"].splitlines()[1:]]
    (folder / "w.txt").write_text("".join(
        f"{x} {y} {z} {1 / float(s) ** 2!r}\n" for x, y, z, s in rows))
    ours, weights = _run("su_inst"), get_task("surfit").run(input="w.txt")
    for one, two in zip(ours.data["coefficients"], weights.data["coefficients"], strict=True):
        assert one["coeff"] == pytest.approx(two["coeff"], rel=1e-9)
        assert one["error"] == pytest.approx(two["error"], rel=1e-9)
    assert "error of 1" in str(get_task("surfit").run(
        input="xyz.txt", weighting="instrumental").warnings[0])


def test_the_errors_do_not_depend_on_the_unit_of_z(folder):
    rows = [line.split() for line in FILES["xyzw.txt"].splitlines()[1:]]
    (folder / "flux.txt").write_text("".join(
        f"{x} {y} {float(z) * 1e-15!r} {w}\n" for x, y, z, w in rows))
    small = get_task("surfit").run(input="flux.txt").data["coefficients"]
    large = _run("su_user").data["coefficients"]
    for one, two in zip(small, large, strict=True):
        assert one["coeff"] == pytest.approx(two["coeff"] * 1e-15, rel=1e-9)
        assert one["error"] == pytest.approx(two["error"], rel=1e-9)


def test_surfit_places(folder):
    result = get_task("surfit").run(input="xyz.txt", coordinates="at.txt")
    assert result.stdout[-3:] == GOLD["su_at"]["files"]["fit"].splitlines()
    assert "1 places are outside" in str(result.warnings[0])
    _run("su_at")
    _run("su_at")
    assert len((folder / "su_at.fit").read_text().splitlines()) == 6


def test_surfit_that_can_not_be():
    for case, said in (("su_few", "do not decide"), ("su_sing", "no points")):
        with pytest.raises(ValueError, match=said):
            _run(case)
    with pytest.raises(ValueError, match="inside the limits"):
        get_task("surfit").run(input="xyz.txt", zmin=1000.0)
    Path("line3.txt").write_text("1 1 1\n1 2 2\n1 3 4\n1 4 4\n1 5 5\n")
    with pytest.raises(ValueError, match="no width"):
        get_task("surfit").run(input="line3.txt")
    _run("su_image")
    with pytest.raises(FileExistsError, match="already exists"):
        _run("su_image")
