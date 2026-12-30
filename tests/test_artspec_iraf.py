"""gallist, mkheader, mk1dspec, mk2dspec, mkechelle and mkexamples against IRAF 2.18.

tests/data/iraf_artspec holds what IRAF made (run.py, artspec_cases.py). The spectra take
IRAF's generator and its rounding: the pixels are the same numbers.
"""

import importlib.util
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import artspec, artwcs, shdr
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_artspec"
TOLD = json.loads((HERE / "artspec.json").read_text(encoding="utf-8"))
_load = importlib.util.spec_from_file_location("artspec_cases", HERE / "artspec_cases.py")
cases = importlib.util.module_from_spec(_load)
_load.loader.exec_module(cases)

IMAGES = ("one", "two", "old1", "old2", "old3", "ec2d", "ec1d")
#: Left out of the headers: how the file is stored, harwood's trail.
STORED = ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "HISTORY", "HARWOOD", "HRWDDATE", "DATAM",
          "COMMENT")


@pytest.fixture(scope="module")
def gold():
    with np.load(HERE / "artspec.npz") as pixels:
        return {name: pixels[name] for name in pixels.files}


@pytest.fixture(scope="module")
def fresh(tmp_path_factory, gold):
    where = tmp_path_factory.mktemp("artspec") / "fresh"
    where.mkdir()
    for name, text in cases.FILES.items():
        (where / name).write_text(text, encoding="utf-8")
    for name in IMAGES:
        header = iraf_header(TOLD[name]["headers"][0])
        fits.PrimaryHDU(gold[name], header).writeto(where / f"{name}.fits")
    return where


@pytest.fixture
def work(fresh, tmp_path, monkeypatch):
    shutil.copytree(fresh, tmp_path / "w")
    monkeypatch.chdir(tmp_path / "w")
    return tmp_path / "w"


def iraf_header(cards):
    return fits.Header([fits.Card.fromstring(c.ljust(80)) for c in cards
                        if re.match(r"[A-Z0-9_-]{1,8} *(=|$)", c[:9]) or c[:7] == "COMMENT"])


def _name(name):
    return f"{name}.fits"


def _given(given):
    """The parameters as harwood takes them."""
    given = dict(given)
    for key in ("lines", "models"):
        if key in given:
            given[key] = [given[key]]
    output = given.pop("output", None)
    if output:
        given["output"] = [_name(output)]
    given["input"] = [_name(n) for n in given.pop("input", "new").split(",")]
    return given, _name(output) if output else given["input"][0]


def _comments(header):
    if "COMMENT" not in header:
        return []
    return [re.sub(r"# \w{3} \d\d:\d\d:\d\d \d\d-\w{3}-\d{4}", "# DATE", str(c)).strip()
            for c in header["COMMENT"]]


def _same_header(ours, cards, but=(), more=()):
    theirs = iraf_header(cards)
    keys = {k for k in theirs if not k.startswith(STORED)}
    assert {k for k in ours if not k.startswith(STORED)} == keys
    for key in keys - set(but):
        if isinstance(theirs[key], float):
            assert float(ours[key]) == pytest.approx(theirs[key], rel=2e-14), key
        else:
            assert ours[key] == theirs[key], key
    mine, gold = _comments(ours), _comments(theirs)
    if but:
        mine, gold = ([c for c in got if c.split()[0] not in but] for got in (mine, gold))
    assert [c for c in mine if c.split()[0] not in more] == gold


@pytest.mark.parametrize("case", list(cases.MK1DSPEC))
def test_mk1dspec(work, gold, case):
    given, target = _given(cases.MK1DSPEC[case])
    get_task("mk1dspec").run(**given)
    assert np.array_equal(fits.getdata(target), gold[f"mk1dspec_{case}"])
    told = TOLD[f"mk1dspec_{case}"]
    # IRAF means to say what the random lines were too, and its switch for it is never set
    _same_header(fits.getheader(target), told["headers"][0],
                 more=("profile", "peak", "gfwhm", "lfwhm", "seed"))
    if "lines" in told:
        assert (work / "made.txt").read_text(encoding="utf-8") == told["lines"]


@pytest.mark.parametrize("case", list(cases.MK2DSPEC))
def test_mk2dspec(work, gold, case):
    given, target = _given(cases.MK2DSPEC[case])
    models = Path("models.txt")
    result = get_task("mk2dspec").run(**given)
    assert models.read_text(encoding="utf-8") == cases.FILES["models.txt"]
    assert result.data["spectra"] == 3
    assert np.array_equal(fits.getdata(target), gold[f"mk2dspec_{case}"])
    _same_header(fits.getheader(target), TOLD[f"mk2dspec_{case}"]["headers"][0])


def _gratings(given):
    p = get_task("mkechelle").Params(images=["x"], **given)
    return p, [artspec.resolve(artspec.Grating(*values), p.pixsize, first)
               for first, values in (
                   (True, (p.f, p.gmm, p.blaze, p.theta, p.order, p.wavelength,
                           p.dispersion)),
                   (False, (p.cf, p.cgmm, p.cblaze, p.ctheta, p.corder, p.cwavelength,
                            p.cdispersion)))]


@pytest.mark.parametrize("case", list(cases.MKECHELLE))
def test_mkechelle(work, gold, case):
    given, target = _given(cases.MKECHELLE[case])
    get_task("mkechelle").run(images=given.pop("input"), clobber=True, **given)
    ours, theirs = fits.getdata(target), gold[f"mkechelle_{case}"]
    if case == "linear_2d":
        # IRAF's ecx2w takes the crossdisperser's focal length from the echelle, which has
        # none here: its scattered light is another. The rest of the frame is the same.
        assert not np.array_equal(ours, theirs)
        p, gratings = _gratings({k: v for k, v in given.items() if k != "scattered"})
        made = artspec.Echelle(*gratings, p.ncols, p.nlines, p.norders, as_iraf=True)
        ours = np.zeros_like(theirs)
        made.paint(ours, made.spectra([], p.continuum, p.temperature), "gaussian", p.width,
                   cases.MKECHELLE[case]["scattered"])
    assert np.array_equal(ours, theirs)
    told = TOLD[f"mkechelle_{case}"]
    # a prism's focal length is INDEF in IRAF's comments, its dispersion in no units
    _same_header(fits.getheader(target), told["headers"][0],
                 ("cf", "cdispersion") if "prism" in case else ())
    if "lines" in told:
        assert (work / "made.txt").read_text(encoding="utf-8") == told["lines"]


@pytest.mark.parametrize("case", list(cases.GRATINGS))
def test_the_gratings(case):
    given = cases.GRATINGS[case]
    said = TOLD[f"gratings_{case}"]
    listed = [line for line in said["out"].splitlines()
              if not line.startswith(("Echelle grating: ", "Crossdisperser grating: ",
                                      "Warning"))]
    if not listed:
        with pytest.raises(ValueError, match="grating parameters"):
            get_task("mkechelle").run(images=["x"], make=False, listing=True, **given)
        return
    result = get_task("mkechelle").run(images=["x"], make=False, listing=True, **given)
    assert result.stdout == listed
    assert len(result.warnings) == said["out"].count("Using linear")


def test_an_echelle_is_not_written_over(work):
    before = (work / "ec2d.fits").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        get_task("mkechelle").run(images=["ec2d.fits"])
    assert (work / "ec2d.fits").read_bytes() == before


@pytest.mark.parametrize("case", list(cases.MKHEADER))
def test_mkheader(work, case):
    given, _ = _given(cases.MKHEADER[case])
    source = given.pop("headers")
    source = source if "." in source else _name(source)
    given.pop("verbose", None)
    names = given.pop("input")
    result = get_task("mkheader").run(images=names, headers=[source], **given)
    repeated = 0
    for name, cards in zip(names, TOLD[f"mkheader_{case}"]["headers"], strict=True):
        ours, theirs = fits.getheader(name), iraf_header(cards)
        for key in {k for k in theirs if not k.startswith((*STORED, "TOOLONG"))}:
            # IRAF appends a second card, and reads the first
            first = [c for c in theirs.cards if c.keyword == key]
            repeated += len(first) > 1
            assert ours[key] == pytest.approx(first[0].value) \
                if isinstance(first[0].value, float) else ours[key] == first[0].value
            assert ours.count(key) == 1
        assert "TOOLONGK" not in ours and "lower" not in ours
    assert bool(result.warnings) == bool(repeated)


def test_mkheader_keeps_the_pixels(work, gold):
    get_task("mkheader").run(images=["old3.fits"], headers=["cards.txt"], append=False)
    assert np.array_equal(fits.getdata("old3.fits"), gold["old3"])
    assert "DISPAXIS" not in fits.getheader("old3.fits")


@pytest.mark.parametrize("case", list(cases.GALLIST))
def test_gallist(work, case):
    get_task("gallist").run(gallist="out.txt", **cases.GALLIST[case])
    ours = (work / "out.txt").read_text(encoding="utf-8").splitlines()
    theirs = TOLD[f"gallist_{case}"]["text"].splitlines()
    assert ours[1:] == theirs[1:]


@pytest.mark.parametrize("name", cases.EXAMPLES)
def test_mkexamples(work, gold, name):
    get_task("mkexamples").run(name=name, image="ex.fits", oseed=2, nseed=3)
    told = TOLD[f"example_{name}"]
    data = fits.getdata("ex.fits")
    assert list(data.shape) == told["shape"]
    assert np.array_equal(data.ravel()[::53], gold[f"example_{name}"])
    assert float(data.astype(float).sum()) == told["sum"]
    _same_header(fits.getheader("ex.fits"), told["headers"][0])


@pytest.mark.parametrize("oseed", [2, 3, 4, 5, 6])
def test_the_long_slits(work, oseed):
    get_task("mkexamples").run(name="longslit", image="ex.fits", oseed=oseed, comments=True)
    said = " ".join(_comments(fits.getheader("ex.fits")))
    assert "slit" in said and ("gauss" in said) == (oseed in (2, 6))
    with pytest.raises(ValueError, match="already exists"):
        get_task("mkexamples").run(name="longslit", image="ex.fits")


def test_every_example_is_named():
    from harwood.tasks.artspec import EXAMPLES

    assert set(EXAMPLES) == set(cases.EXAMPLES)


def test_harwood_reads_the_dispersions_it_writes():
    header = fits.Header()
    rows = [artwcs.Row(3, 7, 0, 4000.0, 2.5, 100, 0.0, 1.25, 9.5),
            artwcs.Row(4, 8, 1, 4000.0, 2.5, 100)]
    artwcs.write(header, rows, 100, 2)
    smw, back = artwcs.read(header, (100, 2))
    assert smw.format == shdr.MS
    assert back[0] == rows[0]
    assert back[1].w1 == pytest.approx(4000.0) and back[1].dw == pytest.approx(2.5)
    artwcs.write(header, [rows[0], artwcs.Row(4, 8, 0, 4000.0, 2.5, 100)], 100, 2)
    smw, back = artwcs.read(header, (100, 2))
    assert smw.format == shdr.ES and "WAT2_002" not in header
    assert back[0] == rows[0] and back[1].low is None


def test_the_slope_does_not_depend_on_the_redshift(work):
    """IRAF divides the slope by a step it has already made smaller for the black body."""
    for name, temperature in (("flat", 0.0), ("hot", 1e7)):
        get_task("mk1dspec").run(input=[_name(name)], ncols=100, slope=5.0, rv=3000.0,
                                 temperature=temperature)
    flat, hot = (fits.getdata(_name(n)).astype(float) for n in ("flat", "hot"))
    assert abs(flat[99] - flat[0]) < 600
    ratio = hot / flat
    assert np.all(np.diff(ratio) < 0) and ratio[99] > 0.01
