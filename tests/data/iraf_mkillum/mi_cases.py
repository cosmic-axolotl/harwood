"""The sessions of ccdred's mkskycor, mkskyflat, mkillumcor, mkillumflat and mkfringecor."""

#: Boxes that differ by an even number, as with the others IRAF keeps the first line.
EVEN = dict(xboxmin=5, xboxmax=15, yboxmin=5, yboxmax=17)
RAW = dict(overscan="yes", trim="yes", zerocor="yes", biassec="[53:60,1:44]",
           trimsec="[1:52,1:41]", zero="zero.fits")
#: name: (task, input, its parameters, ccdproc's)
CASES = {
    "sky": ("mkskycor", "sky", EVEN, {}),
    "sky_noclip": ("mkskycor", "sky", EVEN | dict(clip="no"), {}),
    "sky_sigmas": ("mkskycor", "sky", EVEN | dict(lowsigma=0.5, highsigma=1.5), {}),
    "sky_fixed": ("mkskycor", "sky", dict(xboxmin=7, xboxmax=7, yboxmin=9, yboxmax=9), {}),
    "sky_one": ("mkskycor", "sky", dict(xboxmin=1, xboxmax=1, yboxmin=1, yboxmax=1), {}),
    "sky_whole": ("mkskycor", "sky", dict(xboxmin=4, xboxmax=1000, yboxmin=3, yboxmax=1000),
                  {}),
    "sky_almost": ("mkskycor", "sky", dict(xboxmin=4, xboxmax=50, yboxmin=4, yboxmax=40),
                   dict(clip="no")),
    "sky_whole_noclip": ("mkskycor", "sky", dict(xboxmin=4, xboxmax=1000, yboxmin=3,
                                                 yboxmax=1000), dict(clip="no")),
    "sky_fraction": ("mkskycor", "sky", dict(xboxmin=0.1, xboxmax=0.3, yboxmin=0.05,
                                             yboxmax=0.2), {}),
    "sky_swapped": ("mkskycor", "sky", dict(xboxmin=15, xboxmax=5, yboxmin=17, yboxmax=5), {}),
    "sky_oddx": ("mkskycor", "sky", EVEN | dict(xboxmax=16), {}),
    "sky_odd": ("mkskycor", "sky", EVEN | dict(yboxmax=16), {}),
    "sky_raw": ("mkskycor", "rawsky", EVEN, RAW | dict(flatcor="yes", flat="flat.fits")),
    "skyflat": ("mkskyflat", "sky", EVEN, dict(flat="flat.fits")),
    "skyflat_mean": ("mkskyflat", "sky", EVEN, dict(flat="meanflat.fits")),
    "skyflat_raw": ("mkskyflat", "rawsky", EVEN, RAW | dict(flatcor="yes", flat="flat.fits")),
    "lamp": ("mkillumcor", "flat", EVEN, {}),
    "lamp_zeros": ("mkillumcor", "dark", EVEN | dict(clip="no", divbyzero=3.0), {}),
    "lamp_raw": ("mkillumcor", "rawflat", EVEN, RAW),
    "illumflat": ("mkillumflat", "flat", EVEN, {}),
    "illumflat_zeros": ("mkillumflat", "dark", EVEN | dict(clip="no", divbyzero=3.0), {}),
    "illumflat_raw": ("mkillumflat", "rawflat", EVEN, RAW),
    "fringe": ("mkfringecor", "fringes", EVEN, {}),
    "fringe_raw": ("mkfringecor", "rawsky", EVEN, RAW | dict(flatcor="yes", flat="flat.fits")),
}
