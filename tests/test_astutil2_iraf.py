"""astcalc, asthedit, astradius, ccdtime, galactic, gratings and pdm against IRAF 2.18
(tests/data/iraf_astutil2: run.py makes astutil2.json.gz, astutil2_cases.py says what is
run). What IRAF does wrong is not repeated, and is set right here before comparing."""

import gzip
import json
import re
import sys
from pathlib import Path

import pytest

from harwood.core import advice  # noqa: F401
from harwood.core.registry import get_class

HERE = Path(__file__).parent / "data" / "iraf_astutil2"
sys.path.insert(0, str(HERE))
import astutil2_cases as cases  # noqa: E402

sys.path.remove(str(HERE))
GOLD = json.loads(gzip.decompress((HERE / "astutil2.json.gz").read_bytes()))
CLOCK = re.compile(r"  \$(D|T|GMD|GMT|GMDT) = .*")


def run(name, **given):
    return _run(name, given)


def _run(name, given):
    task = get_class(name)()
    return task.execute(task.Params(**given))


def images(folder):
    """The three images of the sessions, from the cards IRAF gave them."""
    import numpy as np
    from astropy.io import fits

    for name, cards in GOLD["fresh"].items():
        hdu = fits.PrimaryHDU(np.ones((4, 5), dtype=np.float32))
        for card in cards:
            key = card[:8].strip()
            if card and key not in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND"):
                hdu.header.append(fits.Card.fromstring(card))
        hdu.writeto(folder / f"{name}.fits")


def cards(path):
    from astropy.io import fits

    with fits.open(path) as hdul:
        return [re.sub("' +/ ", "' / ", c.image.rstrip()) for c in hdul[0].header.cards
                if c.keyword not in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2",
                                     "EXTEND", "HISTORY")]


def gold_cards(listed):
    # IRAF writes a quote inside a string as it is, which no FITS reader takes.
    return [re.sub("' +/ ", "' / ", c.replace("'it's    '", "'it''s   '")) for c in listed
            if c and c[:8].strip() not in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2",
                                           "EXTEND")]


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images(tmp_path)
    (tmp_path / "table").write_text("alpha 1 2.5\n'be ta' 12:30 abc\n")
    (tmp_path / "table2").write_text("alpha\nbeta\n")
    (tmp_path / "coords").write_text(cases.COORDS)
    (tmp_path / "galcoords").write_text(cases.GALCOORDS)
    return tmp_path


def reason(gold):
    found = re.search(r'ERROR \(\d+, "(.*)"\)', gold["error"])
    return found[1].rstrip("\a") if found else ""


@pytest.mark.parametrize("name", cases.GRATINGS)
def test_gratings(name):
    gold = GOLD[f"gratings_{name}"]
    result = run("gratings", **cases.GRATINGS[name])
    assert result.stdout == gold["out"].splitlines()
    warned = [str(w) for w in result.warnings if "is not what" not in str(w)]
    assert bool(warned) == bool(gold["err"])
    if warned:
        assert gold["err"].split("Warning: ")[1].strip().replace("to to", "to") in warned[0]


@pytest.mark.parametrize("name", cases.GALACTIC)
def test_galactic(here, name):
    gold = GOLD[f"galactic_{name}"]
    given = dict(cases.GALACTIC[name])
    result = run("galactic", input=[given.pop("input")], **given)
    assert result.stdout == gold["out"].splitlines()
    bad = [w for w in result.warnings if "Bad entry" in str(w)]
    assert len(bad) == gold["err"].count("Bad entry")


@pytest.mark.parametrize("name", cases.CCDTIME)
def test_ccdtime(name):
    gold = GOLD[f"ccdtime_{name}"]
    given = dict(cases.CCDTIME[name])
    if name.startswith("bad") or name in ("two_missing", "no_telescope", "no_detector",
                                          "filter_case"):
        with pytest.raises(Exception, match=re.escape(reason(gold)[:30])):
            run("ccdtime", **given)
        return
    result = run("ccdtime", **given)
    assert [x.rstrip() for x in result.stdout] == [
        x.rstrip() for x in gold["out"].splitlines()]


def _calculator(here, task, name, given):
    gold = GOLD[f"{task}_{name}"]
    (here / "cmds").write_text(given.pop("commands"))
    given["images"] = [w for w in given.pop("images", "").split(",") if w]
    if gold["error"] and name not in ("error_hash", "error_bool"):
        with pytest.raises(Exception) as caught:  # noqa: PT011
            run(task, commands="cmds", **given)
        # `if x' with no parentheses: IRAF looks for an `if' before it sees the syntax.
        want = "syntax error" if name == "error_ifbare" else reason(gold)
        if name not in ("error_obs", "error_at"):
            assert want in str(caught.value)
        out = None
    else:
        out = run(task, commands="cmds", **given)
    for image, listed in gold["cards"].items():
        assert cards(here / f"{image}.fits") == gold_cards(listed), image
    return gold, out


@pytest.mark.parametrize("name", cases.ASTCALC)
def test_astcalc(here, name, capsys):
    gold, result = _calculator(here, "astcalc", name, dict(cases.ASTCALC[name]))
    if name in ("error_hash", "error_bool"):
        assert result.stdout == (["a#b"] if name == "error_hash" else [])
        return
    want = [x for x in gold["out"].splitlines() if not CLOCK.fullmatch(x)]
    if result is None:
        got = capsys.readouterr().out.splitlines()
    else:
        got = [x for x in result.stdout if not CLOCK.fullmatch(x)]
    if name == "clget":         # harwood's rvcorrect has a site of its own by default
        want = [want[0].replace("observatory", "kpno")]
    if name == "images":        # NAXIS1 is the image's, asked for in capitals too
        want = [w.replace("|  |", "5 |  |", 1).replace("5  5", "5 5") for w in want]
    if name == "imput":
        want = [w.replace("quote = it", "quote = it's") for w in want]
    if sys.platform == "win32":     # a small arcsep magnifies the last bit of its cosine
        _same("\n".join(got), "\n".join(want), 1e-10)
        return
    assert [x.rstrip() for x in got] == [x.rstrip() for x in want]


@pytest.mark.parametrize("name", cases.ASTHEDIT)
def test_asthedit(here, name):
    gold, result = _calculator(here, "asthedit", name, dict(cases.ASTHEDIT[name]))
    if result is not None:
        assert [x.rstrip() for x in result.stdout if not CLOCK.fullmatch(x)] == [
            x.rstrip().replace("toolongn ", "toolongname ")
            for x in gold["out"].splitlines() if not CLOCK.fullmatch(x)]


@pytest.mark.parametrize("name", cases.ASTRADIUS)
def test_astradius(here, name):
    given = dict(cases.ASTRADIUS[name])
    result = run("astradius", images=given.pop("images").split(","), **given)
    assert [x.rstrip() for x in result.stdout] == [
        x.rstrip() for x in GOLD[f"astradius_{name}"]["out"].splitlines()]


# --------------------------------------------------------------------------- pdm


NUMBER = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")


def _same(ours: str, theirs: str, places: float = 2e-11):
    """The same words, and the numbers to the digits IRAF prints them with."""
    ours, theirs = (t.replace("\a", "").split("\n") for t in (ours, theirs))
    ours, theirs = ([x.rstrip() for x in t if x.strip()] for t in (ours, theirs))
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        assert " ".join(NUMBER.sub("#", a).split()) == " ".join(NUMBER.sub("#", b).split())
        for u, v in zip(NUMBER.findall(a), NUMBER.findall(b), strict=True):
            assert float(u) == pytest.approx(float(v), rel=places, abs=places), (a, b)


def _report(ours: str, theirs: str, period: float | None = None):
    """A :vshow: IRAF's phases start from an epoch cut to a whole number, and are put on
    harwood's, which has the maximum at 0, before they are compared."""
    theirs = re.sub(r"(maximum = \S+)12\.12\n", r"\1\n", theirs)
    head, _, curve = theirs.partition("\nThe phase curve vector is as follows: \n")
    mine, _, folded = ours.partition("\nThe phase curve vector is as follows: \n")
    _same(mine, head)
    assert bool(curve) == bool(folded)
    if not curve:
        return
    pairs = [[float(v) for v in NUMBER.findall(line)[1:]] for line in curve.splitlines()
             if line]
    own = [[float(v) for v in NUMBER.findall(line)[1:]] for line in folded.splitlines()
           if line]
    epoch = float(NUMBER.findall(head.splitlines()[1])[2])
    period = period or float(NUMBER.findall(head.splitlines()[1])[0])
    shift = int((int(epoch / period) + 1) * period) / period % 1
    turned = [((x - shift) % 1, y) for x, y in pairs]
    turned = sorted((0.0 if x > 1 - 1e-8 else x, y) for x, y in turned)
    assert own[0][0] == 0
    for (a, b), (x, y) in zip(own, turned, strict=True):
        # the shift is from the period as printed, to ten digits, over hundreds of cycles
        assert a == pytest.approx(x, abs=2e-8) and b == pytest.approx(y, abs=2e-11)


@pytest.fixture
def curves(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, text in cases.pdm_files().items():
        (tmp_path / name).write_text(text)
    return tmp_path


@pytest.mark.parametrize("name", cases.PDM)
def test_pdm(curves, name):
    given, gold = dict(cases.PDM[name]), GOLD[f"pdm_{name}"]
    files = given.pop("infiles").split(",")
    if name == "empty":     # IRAF's batch has no limits of its own; its k key has, used here
        assert "maxp smaller or equal minp" in gold["error"]
        result = run("pdm", input=files, **given)
        limits = NUMBER.findall(GOLD["pdm_keys_auto"]["show.txt"].replace("12.12\n", "\n"))
        assert result.data["minp"] == pytest.approx(float(limits[0]), rel=1e-9)
        assert result.data["maxp"] == pytest.approx(float(limits[1]), rel=1e-9)
        return
    result = run("pdm", input=files, batchfile="log", plotfile="g", **given)
    ours, theirs = (curves / "log").read_text(), gold["batch"]
    assert ours.splitlines()[0] == theirs.splitlines()[0]
    _report(ours.partition("\n")[2], theirs.partition("\n")[2])
    said = [line for line in (gold["out"] + gold["err"]).splitlines() if ";" in line]
    assert sorted(str(w).partition(" ->")[0].splitlines()[0] for w in result.warnings
                  if ";" in str(w))[:len(said)] == sorted(said)
    assert all((curves / f"g_{part}.svg").exists() for part in ("data", "theta", "phase"))


@pytest.mark.parametrize("name", cases.PDM_KEYS)
def test_pdm_keys(curves, name):
    file, given, keys = cases.PDM_KEYS[name]
    gold = GOLD[f"pdm_keys_{name}"]
    (curves / "keys").write_text(keys)
    result = run("pdm", input=[file], cursor="keys", **given)
    theirs = gold["out"].split("Type `q'")[0]
    if name == "freq":
        # m on the frequency graph: IRAF has the two the other way round
        theirs = re.sub(r"period at minimum = (\S+), frequency = (\S+)",
                        r"period at minimum = \2, frequency = \1", theirs)
    _same("\n".join(result.stdout), theirs, 1e-9)
    if "show.txt" in gold:
        _report((curves / "show.txt").read_text(), gold["show.txt"])
    for log in ("vshow.txt", "vshow2.txt"):
        if log in gold:
            theirs, period = gold[log], None
            if name == "freq":      # and keeps the frequency as the period
                line = theirs.splitlines()[1]
                kept = float(NUMBER.findall(line)[0])
                theirs = theirs.replace(line.split(",")[0], f"period = {1 / kept:.12g}")
                period = 1 / float(np_real(0.73))
            _report((curves / log).read_text(), theirs, period or {
                ("tour", "vshow.txt"): float(np_real(1.372)),
                ("trend", "vshow2.txt"): 3.0}.get((name, log)))


def np_real(value):
    import numpy as np

    return np.float32(value)


def test_pdm_panel(curves, monkeypatch):
    """The window's keys are the session's: the fit case pressed in it, icfit's keys in
    the panel that f opens, leaves IRAF's data."""
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from harwood.core import igsfit
    from harwood.viewer import pdm_panel
    from harwood.viewer._qt import application

    application()
    file, given, keys = cases.PDM_KEYS["fit"]
    ended, shapes = [], []

    def press(session, title=""):
        panel = pdm_panel.PdmPanel(session)
        panel.finished.connect(lambda: ended.append(True))
        for x, y, _, key, rest in igsfit.reads(keys):
            where = panel.fit_panel or panel
            shapes.append(panel.fit_panel is not None)
            where._cursor = (x, y)
            if key == ":":
                where.command.setText(rest)
                where._run_command()
            else:
                where.key(key)

    monkeypatch.setattr(pdm_panel, "run", press)
    run("pdm", input=[file], interactive=True, **given)
    assert ended == [True]
    assert any(shapes)
    _report((curves / "vshow.txt").read_text(), GOLD["pdm_keys_fit"]["vshow.txt"])


def test_pdm_says_what_to_mistrust(curves):
    """What IRAF's batch does not say: a period at the end of the search, and one that is
    no better than chance."""
    import numpy as np

    rng = np.random.default_rng(3)
    (curves / "noise").write_text("\n".join(
        f"{t:.3f} {m:.4f}" for t, m in zip(np.sort(rng.uniform(0, 30, 40)),
                                           rng.normal(12, .1, 40), strict=True)))
    said = " ".join(str(w) for w in run("pdm", input=["short.dat"], minp=1.4, maxp=1.9,
                                        ntheta=40).warnings)
    assert "end of the search" in said
    result = run("pdm", input=["long.dat"], minp=0.2, maxp=2.0, ntheta=60)
    assert "may fall between two" in " ".join(str(w) for w in result.warnings)
    with pytest.raises(ValueError, match="points were read"):
        (curves / "none").write_text("# nothing\n")
        run("pdm", input=["none"])


# ----------------------------------------------------------- harwood's own ways


def test_a_failed_image_is_left_as_it_was(here):
    before = cards(here / "im1.fits")
    with pytest.raises(ValueError, match="nothing"):
        run("asthedit", images=["im1.fits"], do="new = 1; other = nothing + 1")
    assert cards(here / "im1.fits") == before


def test_history_keeps_what_was(here):
    from astropy.io import fits

    old = fits.getheader(here / "im1.fits")["OBJECT"]
    run("asthedit", images=["im1.fits"], do='object = "new; name"')
    header = fits.getheader(here / "im1.fits")
    assert header["OBJECT"] == "new; name"
    assert old in str(header["HISTORY"])
    run("asthedit", images=["im1.fits"], do="other = 5", update=False)
    assert "OTHER" not in fits.getheader(here / "im1.fits")


def test_the_prompt_goes_on_after_an_error(here, monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("x = nothing\nx = 3 * 4\nprint (x)\nquit\n"))
    run("astcalc")
    said = capsys.readouterr().out
    assert "not found" in said and "12" in said


def test_the_lists_of_ccdtime():
    said = run("ccdtime", telescope="?", detector="?").stdout
    assert "\t0.9m" in said and "Entries for detector in database ccdtime$kpno.dat:" in said
    lost = run("ccdtime", telescope="4m", detector="t2kb", f1="U,Nope", f2="", f3="", f4="",
               f5="")
    assert [r["filter"] for r in lost.data["rows"]] == ["U"]
    assert "Nope" in str(lost.warnings[0])
