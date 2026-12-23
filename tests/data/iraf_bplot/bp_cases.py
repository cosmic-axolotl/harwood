"""The cases of IRAF's bplot gabarito: the images, bplot's own parameters, splot's hidden
ones (set in splot, as the manual says) and the cursor files, in the order bplot is given
them. The spectra are iraf_splot's (sp_inputs.py) and cube.fits, the multispec in two bands.

Each case runs on a fresh copy of the inputs."""


def keys(*lines: str) -> str:
    return "".join(line + "\n" for line in lines)


Q = "0 0 1 q"
EQW = keys("6530 1065 1 e", "6600 1080 1 e", Q)
GFIT = keys("6540 1000 1 k", "6575 1060 1 k", Q)
SPACE = "6563 3000 1 \\040"

#: name: (images, bplot's parameters, splot's, the cursor files)
CASES = {
    "default": ("one.fits,ms.fits", {}, {}, None),
    "apertures": ("ms.fits", {"apertures": "1,3"}, {}, [EQW]),
    "cycled": ("ms.fits,one.fits", {}, {}, [EQW, GFIT]),
    "more_files": ("one.fits", {}, {}, [EQW, GFIT]),
    "no_q": ("ms.fits", {}, {}, [keys("6530 1065 1 e", "6600 1080 1 e")]),
    "slit": ("slit.fits", {"apertures": "19-21"}, {}, [keys(SPACE, Q)]),
    "slit_nsum": ("slit.fits", {"apertures": "21"}, {"nsum": 5}, [EQW]),
    "band": ("cube.fits", {"apertures": "2", "band": 2}, {}, [keys(SPACE, Q)]),
    "missing": ("nothere.fits,one.fits", {}, {}, [keys(SPACE, Q)]),
    "smooth": ("ms.fits", {"apertures": "1,2", "boxsize": 5}, {}, [keys("0 0 1 s", SPACE, Q)]),
    "smooth_even": ("one.fits", {}, {}, [keys("0 0 1 s", SPACE, Q)]),
    "constant": ("one.fits", {"constant": 250.0}, {},
                 [keys("0 0 1 f", "0 0 1 p", "0 0 1 q", SPACE, Q)]),
    "spec2": ("one.fits", {"spec2": "one.fits"}, {},
              [keys("0 0 1 f", "0 0 1 /", "0 0 1 q", SPACE, Q)]),
    "write": ("one.fits", {"new_image": "new", "boxsize": 3}, {},
              [keys("0 0 1 s", "0 0 1 i", Q)]),
    "write_none": ("one.fits", {}, {}, [keys("0 0 1 i", SPACE, Q)]),
    "write_over": ("one.fits", {"new_image": "one.fits", "boxsize": 3}, {},
                   [keys("0 0 1 s", "0 0 1 i", Q)]),
    "write_kept": ("one.fits", {"new_image": "one.fits", "boxsize": 3, "overwrite": False},
                   {}, [keys("0 0 1 s", "0 0 1 i", Q)]),
    "write_line": ("ms.fits", {"new_image": "ms.fits", "boxsize": 3}, {},
                   [keys("0 0 1 s", "0 0 1 i", Q)]),
    "next": ("one.fits", {"next_image": "slit.fits"}, {}, [keys("0 0 1 g", SPACE, Q)]),
    "next_none": ("one.fits", {}, {}, [keys("0 0 1 g", SPACE, Q)]),
    "moves": ("ms.fits", {"apertures": "2"}, {},
              [keys("0 0 1 )", SPACE, "0 0 1 (", SPACE, "0 0 1 #", SPACE, Q)]),
    "linear": ("one.fits", {"wstart": 5000.0, "wend": 6000.0}, {},
               [keys("0 0 1 p", "5400 1000 1 \\040", Q)]),
    "linear_dw": ("one.fits", {"wstart": 5000.0, "dw": 2.0}, {},
                  [keys("0 0 1 p", "5400 1000 1 \\040", Q)]),
    "zero": ("one.fits", {"wavelength": 6600.0}, {},
             [keys("6563 3000 1 u", "6563 3000 1 z", "6600 3000 1 \\040", Q)]),
    "deblend": ("one.fits", {"linelist": "lines.dat"}, {},
                [keys("6535 1060 1 d", "6600 1080 1 d", "0 0 1 f", "0 0 1 q", "0 0 1 s",
                      "0 0 1 s", "0 0 1 n", "0 0 1 t", "0 0 1 q", Q)]),
    "deblend_type": ("one.fits", {"wavelength": 6563.0}, {},
                     [keys("6535 1060 1 d", "6600 1080 1 d", "0 0 1 t", "0 0 1 q", "0 0 1 s",
                           "0 0 1 s", "0 0 1 n", "0 0 1 n", "0 0 1 q", Q)]),
    "errors": ("one.fits,ms.fits", {"apertures": "2"},
               {"nerrsample": 15, "sigma0": 12.0, "invgain": 0.5}, [GFIT]),
    "options": ("one.fits,ms.fits", {},
                {"options": "auto hist nosysid", "xmin": 6540.0, "xmax": 6590.0,
                 "save_file": ""}, [keys("6555 0 1 a", "6570 0 1 a", Q)]),
    "colon": ("ms.fits", {"apertures": "1,2"}, {},
              [keys(":# a note", "6530 1065 1 e", "6600 1080 1 e", ":show", Q)]),
    "continuum": ("ms.fits", {"apertures": "1,2"}, {"order": 3},
                  [keys("0 0 1 t", "0 0 1 /", "0 0 1 q", SPACE, Q)]),
}
