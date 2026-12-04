"""Tile-compressed FITS (.fits.fz), MEF mosaics, 3D-to-2D flattening, and help guides."""

from __future__ import annotations

import numpy as np
from astropy.io import fits
from click.testing import CliRunner

import harwood
from harwood.cli.main import app
from harwood.core import images, mef, output, pixels


def _write_mosaic_fz(path):
    primary = fits.PrimaryHDU()
    primary.header["OBJECT"] = "NGC5194"
    primary.header["EXPTIME"] = 120.0
    primary.header["FILTER"] = "r"

    h1 = fits.Header({"INHERIT": True, "DETPOS": "S1"})
    h2 = fits.Header({"INHERIT": True, "DETPOS": "S2"})
    d1 = np.full((12, 16), 100, dtype=np.int16)
    d2 = np.arange(12 * 16, dtype=np.int16).reshape(12, 16)
    fits.HDUList([
        primary,
        fits.CompImageHDU(d1, header=h1, name="S1"),
        fits.CompImageHDU(d2, header=h2, name="S2"),
    ]).writeto(path, overwrite=True)
    return d1, d2


def _write_cube_fz(path):
    primary = fits.PrimaryHDU()
    primary.header["OBJECT"] = "M15"
    cube = np.arange(2 * 10 * 14, dtype=np.int16).reshape(2, 10, 14)
    h = fits.Header({"INHERIT": True})
    fits.HDUList([
        primary,
        fits.CompImageHDU(cube, header=h, name="COMPRESSED_IMAGE"),
    ]).writeto(path, overwrite=True)
    return cube


def test_suffix_helpers_and_derived_names(tmp_path):
    assert images.fits_suffix("c4d_001.fits.fz") == ".fits.fz"
    assert images.fits_suffix("c4d_001.fits.fz[S1]") == ".fits.fz"
    assert images.fits_suffix("obj.fits.gz") == ".fits.gz"
    assert images.fits_suffix("ksb.fits-noirlab.fz") == ".fz"
    assert images.is_fits_name("c4d_001.fits.fz")
    assert images.is_image_name("c4d_001.fits.fz")
    assert images.strip_suffix("c4d_001.fits.fz[S1]") == "c4d_001"
    assert images.uncompressed_name("c4d_001.fits.fz") == "c4d_001.fits"
    assert images.uncompressed_name("ksb.fits-noirlab.fz") == "ksb.fits-noirlab.fits"
    assert images.uncompressed_name("obj.fits.gz") == "obj.fits"
    assert images.uncompressed_name("plain.fits") == "plain.fits"

    assert mef.mask_name(tmp_path / "obj.fits.fz").name == "obj.bpm.fits"
    derived = output.named_for("c4d_001.fits.fz[S1]", ".coo", workdir=tmp_path)
    assert derived.name == "c4d_001.coo"

    outdir = tmp_path / "out"
    outs = images.outputs_for(
        [images.parse("a.fits.fz"), images.parse("b.fits.fz")],
        str(outdir),
    )
    assert [p.name for p in outs] == ["a.fits", "b.fits"]


def test_read_mosaic_fz_and_auto_resolve_extension(tmp_path):
    mosaic = tmp_path / "mosaic.fits.fz"
    d1, d2 = _write_mosaic_fz(mosaic)

    # Omitting extension resolves to .fits.fz automatically
    spec = images.parse(str(tmp_path / "mosaic"))
    assert spec.path == mosaic

    # Default opens first HDU with pixels (S1) and inherits primary header
    data, header = images.read(mosaic)
    np.testing.assert_array_equal(data, d1)
    assert header["OBJECT"] == "NGC5194"
    assert header["DETPOS"] == "S1"

    # mef.read also inherits primary header on CompImageHDU
    img = mef.read(mosaic)
    assert img.primary["OBJECT"] == "NGC5194"
    np.testing.assert_array_equal(img.plane.sci, d1)

    # Selecting a specific CCD by extension name
    data2, header2 = images.read(f"{mosaic}[S2]")
    np.testing.assert_array_equal(data2, d2)
    assert header2["OBJECT"] == "NGC5194"
    assert header2["DETPOS"] == "S2"


def test_imcopy_extracts_ccd_and_writes_compressed_fz(tmp_path):
    mosaic = tmp_path / "mosaic.fits.fz"
    _, d2 = _write_mosaic_fz(mosaic)

    s2_out = tmp_path / "s2.fits"
    harwood.run("imcopy", input=[f"{mosaic}[S2]"], output=str(s2_out))
    with fits.open(s2_out) as hdul:
        assert isinstance(hdul[0], fits.PrimaryHDU)
        assert hdul[0].header["OBJECT"] == "NGC5194"
        assert hdul[0].header["DETPOS"] == "S2"
        np.testing.assert_array_equal(hdul[0].data, d2)

    # Explicit .fz output writes a genuine CompImageHDU
    fz_out = tmp_path / "s2_packed.fits.fz"
    harwood.run("imcopy", input=[str(s2_out)], output=str(fz_out))
    with fits.open(fz_out) as hdul:
        assert len(hdul) == 2
        assert isinstance(hdul[1], fits.CompImageHDU)
        np.testing.assert_array_equal(hdul[1].data, d2)


def test_3d_cube_flattening_with_section_and_imcopy(tmp_path):
    cube_path = tmp_path / "cube.fits.fz"
    cube = _write_cube_fz(cube_path)

    # Scalar third index [*,*,1] drops axis 3 -> 2D
    plane1, hdr1 = images.read(f"{cube_path}[*,*,1]")
    assert plane1.shape == (10, 14)
    assert hdr1["NAXIS"] == 2
    assert "NAXIS3" not in hdr1
    np.testing.assert_array_equal(plane1, cube[0])

    # Plane 2 via [*,*,2]
    plane2, _ = images.read(f"{cube_path}[*,*,2]")
    assert plane2.shape == (10, 14)
    np.testing.assert_array_equal(plane2, cube[1])

    # Range [*,*,1:1] keeps 3D shape (1, 10, 14)
    kept_3d, _ = images.read(f"{cube_path}[*,*,1:1]")
    assert kept_3d.shape == (1, 10, 14)

    # parse_section also reduces 2D -> 1D for a single row [*,5]
    row5 = np.arange(20 * 30).reshape(20, 30)[pixels.parse_section("[*,5]", (20, 30))]
    assert row5.shape == (30,)

    # imcopy writes a standalone 2D FITS file
    flat_out = tmp_path / "flat_2d.fits"
    harwood.run("imcopy", input=[f"{cube_path}[*,*,1]"], output=str(flat_out))
    with fits.open(flat_out) as hdul:
        assert hdul[0].data.shape == (10, 14)
        assert hdul[0].header["NAXIS"] == 2
        assert "NAXIS3" not in hdul[0].header
        np.testing.assert_array_equal(hdul[0].data, cube[0])


def test_mef_write_to_fz_uses_comp_image_hdu(tmp_path):
    arr = np.arange(64, dtype=np.float32).reshape(8, 8)
    hdr = fits.Header({"OBJECT": "M31"})

    harwood_fz = tmp_path / "mef_out.fits.fz"
    mef.save(harwood_fz, arr, hdr)
    with fits.open(harwood_fz) as hdul:
        assert isinstance(hdul["SCI"], fits.CompImageHDU)
        assert isinstance(hdul["DQ"], fits.CompImageHDU)

    iraf_fz = tmp_path / "iraf_out.fits.fz"
    mef.save(iraf_fz, arr, hdr, format="iraf")
    with fits.open(iraf_fz) as hdul:
        assert isinstance(hdul[1], fits.CompImageHDU)


def test_imrename_preserves_fits_fz_extension(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "raw.fits.fz"
    _write_mosaic_fz(src)

    harwood.run("imrename", oldnames=["raw.fits.fz"], newnames=["renamed"])
    assert not src.exists()
    assert (tmp_path / "renamed.fits.fz").exists()


def test_help_formats_topic_aliases_search_and_portuguese(monkeypatch):
    runner = CliRunner()

    res = runner.invoke(app, ["help", "formats"])
    assert res.exit_code == 0
    assert ".fits.fz" in res.output
    assert "[*,*,1]" in res.output
    assert "imcopy" in res.output

    # Aliases resolve to formats
    for alias in ("fz", "fits", "mef", "cube"):
        aliased = runner.invoke(app, ["help", alias])
        assert aliased.exit_code == 0, alias
        assert ".fits.fz" in aliased.output

    # Section filter works on guide topics
    sec = runner.invoke(app, ["help", "formats", "--section", "3D"])
    assert sec.exit_code == 0
    assert "[*,*,1]" in sec.output

    # --search finds both the formats guide and imcopy
    searched = runner.invoke(app, ["help", "--search", "fits.fz"])
    assert searched.exit_code == 0
    assert "formats" in searched.output
    assert "imcopy" in searched.output

    # Portuguese translation shown when HARWOOD_LANG=pt
    monkeypatch.setenv("HARWOOD_LANG", "pt")
    pt_res = runner.invoke(app, ["help", "formats"])
    assert pt_res.exit_code == 0
    assert "Cubos 3D" in pt_res.output
