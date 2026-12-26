"""psfmatch (core.psfmatch) against IRAF 2.18's, case by case.

tests/data/iraf_psfmatch: a 128x128 star field with a narrow round psf (the
reference), copies with broader, elliptical psfs, other fluxes and skies (one
in short, one on a tilted sky), psf images of each, and 1-D spectra of two
resolutions (mk.py); cases.py the calls -- the three ways to the kernel, the
backgrounds with and without rejection, centring, apodization, the sizes (odd
and even), the four filters with their bounds and the radial cosine bell,
thresholds, flux ratio, normalization, one reference for several inputs (the
saved transform, the complex division) and one per input, the boundaries of
the convolution, 1-D. iraf/ holds what IRAF printed (runiraf.py); of the
kernels and matched images it wrote, outputs.json keeps a digest (digest.py).
Every line and every pixel must be IRAF's.
"""

import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.tasks.immatch import Psfmatch, PsfmatchParams

PM = Path(__file__).parent / "data" / "iraf_psfmatch"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CASES = _load(PM / "cases.py", "psfmatch_cases").CASES
OUTPUTS = json.loads((PM / "iraf" / "outputs.json").read_text())


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("psfmatch")
    for f in PM.iterdir():
        if f.suffix in (".fits", ".txt"):
            shutil.copy(f, d / f.name)
    (d / "hw").mkdir()
    return d


def _params(tag):
    ins, refs, psfdata, kw = CASES[tag]
    kw = dict(kw)
    images = {}
    kernel = kw.pop("kernel", "")
    if kernel == "KER":
        kw["kernel"] = [f"hw/{tag}_k{i}.fits" for i in range(len(ins))]
        images.update({f"{tag}_k{i}.fits": f"hw/{tag}_k{i}.fits" for i in range(len(ins))})
    elif kernel:
        kw["kernel"] = kernel.split(",")
    elif kw.get("convolution", "image") != "kernel":
        images[f"{tag}_kerin1.fits"] = "kerin1.fits"
    if kw.get("output") == "OUT":
        kw["output"] = [f"hw/{tag}_{i}.fits" for i in range(len(ins))]
        images.update({f"{tag}_{i}.fits": f"hw/{tag}_{i}.fits" for i in range(len(ins))})
    for k in ("center", "radsym", "verbose"):
        if k in kw:
            kw[k] = kw[k] == "yes"
    if kw.get("normfactor") == "INDEF":
        kw["normfactor"] = None
    params = PsfmatchParams(input=[i + ".fits" for i in ins],
                            reference=[r + ".fits" if r else "" for r in refs],
                            psfdata=psfdata, **kw)
    return params, images


@pytest.mark.parametrize("tag", list(CASES))
def test_psfmatch_is_iraf(tag, work, monkeypatch):
    monkeypatch.chdir(work)
    params, images = _params(tag)
    exc = PM / "iraf" / f"{tag}.exc"
    if exc.exists():
        with pytest.raises(Exception, match=re.escape(exc.read_text().split('"')[1])):
            Psfmatch().execute(params)
        return
    result = Psfmatch().execute(params)
    stdout = "".join(s + "\n" for s in result.stdout or []).replace("\\", "/")
    assert stdout == (PM / "iraf" / f"{tag}.out").read_text().replace("iraf/", "hw/")
    for want_name, got in images.items():
        want = OUTPUTS[want_name]
        if want is None:
            # IRAF leaves the kernel image empty when verbose=no; harwood writes it.
            continue
        d = fits.getdata(got)
        assert d.dtype.kind == want["kind"] and d.dtype.itemsize == want["itemsize"]
        assert list(d.shape) == want["shape"]
        digest = hashlib.sha256(np.asarray(d, dtype=">f8").tobytes()).hexdigest()
        assert digest == want["sha256"], f"{got}: pixels differ from IRAF's"


def test_comment_lines_are_skipped(work, monkeypatch):
    """IRAF reads a comment or blank line of the objects file as the last
    number its process parsed (gargr leaves the value of the call before);
    harwood skips the line."""
    monkeypatch.chdir(work)
    Path("objc.txt").write_text("# bright stars\n30 32\n\n93 28\n61 65\n29 97\n97 95\n")
    a = Psfmatch().execute(PsfmatchParams(input=["in1.fits"], reference=["ref.fits"],
                                          psfdata="objc.txt", kernel=["hw/c1.fits"]))
    b = Psfmatch().execute(PsfmatchParams(input=["in1.fits"], reference=["ref.fits"],
                                          psfdata="objs.txt", kernel=["hw/c2.fits"]))
    assert a.stdout and b.stdout
    assert np.array_equal(fits.getdata("hw/c1.fits"), fits.getdata("hw/c2.fits"))


def test_quiet_still_writes_the_kernel(work, monkeypatch):
    monkeypatch.chdir(work)
    r = Psfmatch().execute(PsfmatchParams(input=["in1.fits"], reference=["ref.fits"],
                                          psfdata="objs.txt", kernel=["hw/q.fits"],
                                          verbose=False))
    assert r.stdout is None
    d = fits.getdata("hw/q.fits")
    digest = hashlib.sha256(np.asarray(d, dtype=">f8").tobytes()).hexdigest()
    assert digest == OUTPUTS["img_k0.fits"]["sha256"]


def test_interactive_is_refused():
    with pytest.raises(ValueError, match="interactive"):
        PsfmatchParams(input=["a"], reference=["b"], psfdata="o.txt", interactive=True)


def test_bad_background_is_refused():
    with pytest.raises(ValueError, match="background"):
        PsfmatchParams(input=["a"], reference=["b"], psfdata="o.txt", background="mode")
