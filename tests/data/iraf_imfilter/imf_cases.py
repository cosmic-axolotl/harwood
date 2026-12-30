"""The cases of tests/test_imfilter_iraf.py: name -> (task, parameters), as IRAF takes them."""

EDGES = {"c": {"boundary": "constant", "constant": 37.5}, "r": {"boundary": "reflect"},
         "w": {"boundary": "wrap"}}
PLAIN = ("a", "s", "d", "narrow", "tiny", "one", "col", "nan", "r")
REJECT = {"lo": {"zloreject": 10.5}, "hi": {"zhireject": 330.0},
          "both": {"zloreject": 0.0, "zhireject": 30.0},
          "none": {"zloreject": 9000.0, "zhireject": 9900.0},
          "back": {"zloreject": 20.0, "zhireject": 15.0}}
DIGITS = {"h255": {"hmin": 0, "hmax": 255}, "z": {"zmin": -100.0, "zmax": 400.0},
          "raw": {"unmap": False, "hmin": 0, "hmax": 1000},
          "same": {"zmin": -32768.0, "zmax": 32767.0}}
RINGS = {"disk": (0.0, 1.5), "ring": (1.5, 3.2), "wide": (3.0, 5.0)}
SHAPES = {"flat": {"ratio": 0.5}, "tilt": {"ratio": 0.4, "theta": 30.0},
          "up": {"ratio": 0.0, "theta": 90.0}, "line": {"ratio": 0.0}}


def _cases() -> dict:
    c = {}

    def add(task, name, image, **params):
        c[f"{task}-{name}"] = (task, {"input": image, **params})

    # ---------------------------------------------------------- convolutions
    for image in PLAIN:
        add("gauss", image, image, sigma=1.3)
        add("laplace", image, image)
        add("gradient", image, image, gradient="0")
    for edge, params in EDGES.items():
        for image in ("r", "s"):
            add("gauss", f"{image}-{edge}", image, sigma=1.0, **params)
            add("laplace", f"{image}-{edge}", image, laplace="xyall", **params)
            add("gradient", f"{image}-{edge}", image, gradient="45", **params)
    for name, params in {
            "full": {"bilinear": False}, "wide": {"sigma": 3.7}, "short": {"nsigma": 1.5},
            "flat": {"ratio": 0.6}, "up": {"ratio": 0.6, "theta": 90.0},
            "over": {"ratio": 0.6, "theta": 180.0}, "tilt": {"ratio": 0.4, "theta": 35.0},
            "flatfull": {"ratio": 0.6, "bilinear": False}, "x": {"ratio": 0.0},
            "y": {"ratio": 0.0, "theta": 90.0}, "turned": {"theta": 40.0},
            "turnedfull": {"theta": 40.0, "bilinear": False},
            "thin": {"sigma": 0.2}}.items():
        add("gauss", name, "r", **{"sigma": 1.7, **params})
    add("gauss", "section", "r[5:30,31:6]", sigma=1.2)
    add("gauss", "cube", "cube", sigma=1.2)
    for angle in ("0", "45", "90", "135", "180", "225", "270", "315"):
        add("gradient", f"r{angle}", "r", gradient=angle)
    add("gradient", "one180", "one", gradient="180")
    add("gradient", "one90", "one", gradient="90")
    for kind in ("xycentral", "diagonals", "xyall", "xydiagonals"):
        add("laplace", f"r{kind}", "r", laplace=kind)
    for name, kernel in {
            "3": "1 2 3; 4 5 6; 7 8 10.5", "file": "top.ker", "row": "row.ker",
            "col": ".2;.5;.3", "even": "1. 2.;3. 4.", "even4": "1 2 3 4;5 6 7 8",
            "one": "2.5", "long": ".1 .2 .3 .4 .3 .2 .1", "five": "1,-2,3,-4,5.5;"}.items():
        add("convolve", name, "r", kernel=kernel)
    for name, kernel in {
            "3": "1 2 1; 2 4.4 2; 1 2 1", "5": ".1 .7 .3 .7 .1", "6": "1 .3 .7 .7 .3 1",
            "7": "1 .3 .7 .9 .7 .3 1", "8": "1 .3 .7 .9 .9 .7 .3 1", "1": "1.7",
            "2": ".3 .3;.3 .3", "4": ".2 .7 .7 .2;.2 .7 .7 .2"}.items():
        add("convolve", f"rad{name}", "r", kernel=kernel, radsym=True)
    for name, (x, y, radsym) in {
            "xy": ("1 2 3", "row.ker", False), "xyeven": (".1 .4 .2 .3", ".7 .3", False),
            "xyrad": (".2 .7 .2", ".1 .3 .5 .3 .1", True),
            "xyradeven": (".2 .7 .7 .2", ".3 .3", True)}.items():
        add("convolve", name, "r", xkernel=x, ykernel=y, bilinear=True, radsym=radsym)
    add("convolve", "s", "s", kernel="1 2 3; 4 5 6; 7 8 10.5", boundary="wrap")
    add("convolve", "one1", "one", kernel="1 2 3")
    add("convolve", "one2", "one", kernel="1 2 3;4 5 6")
    # ------------------------------------------------------------- the mode
    for task in ("mode", "fmode"):
        for image in PLAIN:
            for x, y in ((3, 3), (5, 1), (1, 5), (4, 6)):
                add(task, f"{image}-{x}x{y}", image, xwindow=x, ywindow=y)
        for name, params in {**EDGES, **REJECT, **(DIGITS if task == "fmode" else {})}.items():
            for image in ("a", "r", "s"):
                add(task, f"{image}-{name}", image, xwindow=5, ywindow=3, **params)
            add(task, f"a-{name}-y", "a", xwindow=1, ywindow=5, **params)
            add(task, f"a-{name}-x", "a", xwindow=5, ywindow=1, **params)
        add(task, "section", "r[5:30,31:6]", xwindow=5, ywindow=5)
    # ------------------------------------------------------------ the rings
    for task in ("rmedian", "rmode", "frmedian", "frmode"):
        for image in PLAIN:
            for name, (inner, outer) in RINGS.items():
                add(task, f"{image}-{name}", image, rinner=inner, router=outer)
        for name, params in {**EDGES, **REJECT, **SHAPES,
                             **(DIGITS if task[0] == "f" else {})}.items():
            for image in ("a", "r", "s"):
                add(task, f"{image}-{name}", image, rinner=1.0, router=2.6, **params)
        add(task, "section", "r[5:30,31:6]", rinner=1.0, router=2.6)
        add(task, "cube", "cube", rinner=1.0, router=2.6)
        add(task, "lim", "lim", rinner=0.0, router=2.0)
    # -------------------------------------------------------- the running median
    seven = ",".join(f"i{k}" for k in range(1, 8))
    five = ",".join(f"j{k}" for k in range(1, 6))
    for name, params in {
            "3": {}, "5": {"window": 5}, "7": {"window": 7}, "4": {"window": 4},
            "diff": {"outtype": "difference"}, "ratio": {"outtype": "ratio"},
            "excl": {"exclude": True}, "excldiff": {"exclude": True, "window": 5,
                                                    "outtype": "difference"},
            "clip": {"window": 5, "nclip": 2.0}, "clip7": {"window": 7, "nclip": 1.3},
            "clipexcl": {"window": 7, "nclip": 1.5, "exclude": True, "navg": 3},
            "navg": {"window": 7, "navg": 3}, "navgexcl": {"window": 5, "navg": 3,
                                                           "exclude": True},
            "mask": {"inmaskkey": "MSK"}, "mask5": {"inmaskkey": "MSK", "window": 5,
                                                    "navg": 3, "blank": -9.0},
            "maskexcl": {"inmaskkey": "MSK", "exclude": True, "blank": -9.0,
                         "outtype": "ratio"},
            "key": {"scale": "!SCL"}, "file": {"scale": "@scales.txt", "window": 5},
            "fileout": {"scale": "@scales.txt", "outscale": True, "outtype": "difference"},
            "filenorm": {"scale": "@scales.txt", "normscale": False, "outscale": True},
            "mode": {"scale": "mode", "window": 5}, "modediff": {"scale": "mode",
                                                                 "outtype": "difference"},
            "short": {"storetype": "short", "scale": "@scales.txt", "window": 5},
            "shortdiff": {"storetype": "short", "outtype": "difference"}}.items():
        c[f"runmed-{name}"] = ("runmed", {"input": seven, "window": 3, **params})
    for name, params in {"int": {}, "intmode": {"scale": "mode"}, "intclip": {"nclip": 2.0},
                         "intshort": {"storetype": "short", "scale": "@five.txt"}}.items():
        c[f"runmed-{name}"] = ("runmed", {"input": five, "window": 3, **params})
    return c


CASES = _cases()
