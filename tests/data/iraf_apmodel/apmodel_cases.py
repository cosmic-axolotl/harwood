"""The sessions: name -> (task, frame, parameters by their names in IRAF)."""

NOISE = dict(gain="GAIN", readnoise="RDNOISE")
SKY = dict(background="fit")
CASES = {}
for axis in (1, 2):
    star, fib = f"star{axis}", f"fib{axis}"
    for kind in ("fit", "difference", "ratio"):
        CASES[f"f_{kind}_{axis}"] = ("apfit", star, dict(fittype=kind))
        CASES[f"f_{kind}_sky_{axis}"] = ("apfit", star, dict(fittype=kind, **SKY, **NOISE))
    CASES[f"f_clean_{axis}"] = ("apfit", star, dict(fittype="fit", clean=True, **SKY, **NOISE))
    CASES[f"f_five_{axis}"] = ("apfit", fib, dict(fittype="ratio", threshold=60.0))
    CASES[f"n_plain_{axis}"] = ("apnormalize", fib, {})
    CASES[f"n_order_{axis}"] = ("apnormalize", fib, dict(order=5, niterate=3,
                                                         function="spline3"))
    CASES[f"n_centre_{axis}"] = ("apnormalize", fib, dict(cennorm=True, order=3))
    CASES[f"n_nothreshold_{axis}"] = ("apnormalize", fib, dict(threshold="INDEF", order=3))
    CASES[f"n_variance_{axis}"] = ("apnormalize", star, dict(weights="variance", order=4,
                                                             cennorm=True, **SKY, **NOISE))
    CASES[f"l_plain_{axis}"] = ("apflatten", fib, {})
    CASES[f"l_order_{axis}"] = ("apflatten", fib, dict(order=4, threshold=40.0, **NOISE))
    CASES[f"l_clean_{axis}"] = ("apflatten", star, dict(order=6, function="chebyshev",
                                                        clean=True, **NOISE))
    CASES[f"k_mask_{axis}"] = ("apmask", fib, {})
    CASES[f"k_buffer_{axis}"] = ("apmask", star, dict(buffer=2.3))
    CASES[f"k_shrink_{axis}"] = ("apmask", star, dict(buffer=-1.4))
    CASES[f"q_plain_{axis}"] = ("apnoise", fib, dict(dmin=0, dmax=1200, nbins=12, **NOISE))
    CASES[f"q_sky_{axis}"] = ("apnoise", star, dict(dmin=60, dmax=900, nbins=10, **SKY,
                                                    **NOISE))
CASES["f_marsh_1"] = ("apfit", "star1", dict(fittype="fit", pfit="fit2d", polysep=0.7,
                                               polyorder=4))

#: What a frame's apertures are found with, by apall first
FOUND = {"star": 2, "fib": 5}
