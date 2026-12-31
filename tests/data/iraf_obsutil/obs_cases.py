"""The cases of tests/test_obsutil_iraf.py: name -> (task, positional, parameters), as IRAF
takes them."""

CASES: dict[str, tuple[str, tuple, dict]] = {}


def case(name: str, task: str, *args, **params) -> None:
    CASES[name] = (task, args, params)


for image in ("s", "s2", "u", "i", "odd", "f", "line", "cube", "s[5:20,3:9]"):
    case(f"bitcount-{image}", "bitcount", image)
    case(f"bitcount-{image}-noleft", "bitcount", image, leftzeroes="no")
case("bitcount-quiet", "bitcount", "s", verbose="no")
case("bitcount-two", "bitcount", "s,s2")
case("bitcount-grand", "bitcount", "s,s2,odd", grandtotal="yes")
case("bitcount-grand-quiet", "bitcount", "s,s2,odd", grandtotal="yes", verbose="no")
case("bitcount-grand-mixed", "bitcount", "s,u", grandtotal="yes")
case("bitcount-nofile", "bitcount", "nofile,s")
for kind in ("", "r"):
    four = [kind + n for n in ("fl1", "fl2", "ze1", "ze2")]
    for center in ("mean", "midpt", "mode"):
        case(f"findgain-{kind}{center}", "findgain", *four, center=center)
    case(f"findgain-{kind}quiet", "findgain", *four, verbose="no")
    case(f"findgain-{kind}section", "findgain", *four, section="[5:40,3:30]")
    case(f"findgain-{kind}noclip", "findgain", *four, nclip=0)
    case(f"findgain-{kind}clip", "findgain", *four, nclip=5, lsigma=2.0, usigma=2.5,
         center="midpt", binwidth=0.2)
case("findgain-same", "findgain", "fl1", "fl1", "ze1", "ze1")
SIX = "t1,t2,t3,t4,t5,t6"
for center in ("mean", "midpt", "mode"):
    case(f"shutcor-{center}", "shutcor", SIX, center=center)
case("shutcor-quiet", "shutcor", SIX, verbose="no")
case("shutcor-section", "shutcor", SIX, section="[5:40,3:30]")
case("shutcor-dark", "shutcor", SIX, exposure="darktime")
case("shutcor-clip", "shutcor", SIX, center="mean", nclip=0)
case("shutcor-four", "shutcor", "t1,t2,t4,t6", center="mean")
case("shutcor-three", "shutcor", "t1,t2,t3")
case("shutcor-zero", "shutcor", "t0,t2,t3,t4")
case("shutcor-overscan", "shutcor", "tno,t2,t3,t4")
WHERE = {"ra": 17.2852, "dec": 43.1361, "epoch": 1950.0, "year": 1992, "month": 7, "day": 5,
         "listout": "yes"}
for site in ("kpno", "ctio", "lna", "aao"):
    case(f"pairmass-{site}", "pairmass", observatory=site, **WHERE)
for system in ("Universal", "Siderial"):
    case(f"pairmass-{system}", "pairmass", observatory="kpno", timesys=system, **WHERE)
case("pairmass-fine", "pairmass", observatory="kpno", resolution=10.0, **WHERE)
case("pairmass-odd", "pairmass", observatory="kpno", resolution=0.7, **WHERE)
case("pairmass-low", "pairmass", observatory="kpno", wy2=1.5, **WHERE)
case("pairmass-zero", "pairmass", observatory="kpno", wy2=0.0, **WHERE)
case("pairmass-now", "pairmass", observatory="lna",
     **{**WHERE, "ra": 5.5, "dec": -69.75, "epoch": 2000.0, "year": 2026, "month": 12,
        "day": 30})
case("pairmass-noepoch", "pairmass", observatory="kpno", **{**WHERE, "epoch": "INDEF"})
