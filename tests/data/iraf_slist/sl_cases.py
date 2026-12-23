"""The cases of IRAF's slist gabarito."""

CASES = {
    "short": dict(images="in,pix"),
    "long": dict(images="in,pix", long_header=True),
    "apertures": dict(images="in", apertures="1,3"),
    "missing": dict(images="nope,in"),
}

#: The same task on the files IRAF writes, read as they are by both (sl_files.py): an
#: onedspec, multispec, long slits and a cube. dispaxis and nsum are onedspec's own.
FILES = {
    "one": dict(images="one.fits"),
    "ms": dict(images="ms.fits"),
    "ms_long": dict(images="ms.fits,one.fits", long_header=True),
    "ms_some": dict(images="ms.fits", apertures="2-3"),
    "cube": dict(images="cube.fits"),
    "noname": dict(images="ms,slit", apertures="1-4"),
    "slit": dict(images="slit.fits"),
    "slit_some": dict(images="slit.fits", apertures="20-22,41"),
    "slit_nsum": dict(images="slit.fits", nsum="5"),
    "plain": dict(images="plain.fits"),
    "plain_2": dict(images="plain.fits", dispaxis=2, apertures="1-3"),
    "nd_cube": dict(images="ndcube.fits"),
    "nd_cube_3": dict(images="ndcube.fits", dispaxis=3),
    "ms_line": dict(images="ms.fits[*,2]"),
    "ms_lines": dict(images="ms.fits[*,2:3]"),
    "ms_part": dict(images="ms.fits[11:110,*]"),
    "slit_part": dict(images="slit.fits[10:12,*]"),
    "slit_short": dict(images="slit.fits[*,101:200]", apertures="1-2"),
    "one_part": dict(images="one.fits[51:100]"),
    "extension": dict(images="mef.fits[1]"),
    "extension_line": dict(images="mef.fits[1][*,3]"),
    "slit_line": dict(images="slit.fits[21,*]"),
    "slit_step": dict(images="slit.fits[*,1:400:4]", apertures="1"),
    "cube_band": dict(images="cube.fits[*,*,2]"),
    "globbed": dict(images="*s.fits,o*.fits", apertures="1-2"),
    "listed": dict(images="@list", apertures="1"),
    "missing": dict(images="nope.fits,one.fits"),
}
