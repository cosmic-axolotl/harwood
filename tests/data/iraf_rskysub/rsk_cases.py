"""The cases of tests/test_rskysub_iraf.py: name -> (images, parameters), as IRAF takes them.
{m} stands for one name for each image."""

CASES: dict[str, tuple[str, dict]] = {}


def case(name: str, images: str = "a1,a2,a3,a4,a5,a6,a7", **params) -> None:
    CASES[name] = (images, params)


MASKS = "m1.pl,m2.pl,m3.pl,m4.pl,m5.pl,m6.pl,m7.pl"
case("plain")
case("median", combine="median")
for lo, hi in ((0, 1), (1, 0), (1, 1), (0, 2), (1, 2), (2, 1)):
    case(f"reject{lo}{hi}", nlorej=lo, nhirej=hi, ncombine=6, nmin=4)
case("reject-all6", nlorej=1, nhirej=1, ncombine=6, nmin=6)
for n, least in ((2, 2), (3, 2), (4, 3), (5, 3), (6, 6)):
    case(f"mean{n}{least}", ncombine=n, nmin=least)
    case(f"median{n}{least}", ncombine=n, nmin=least, combine="median")
case("nmin-reset", ncombine=4, nmin=5)
case("few", "a1,a2,a3", ncombine=4, nmin=3)
case("three", "a1,a2,a3", ncombine=2, nmin=2)
case("scale-none", scale="none")
case("scale-key", scale="!FAC")
case("scale-nokey", scale="!NOFAC")
case("scale-file", scale="@facs.txt")
case("scale-file-median", scale="@facs.txt", combine="median")
case("keywords", skyscale="SKYFAC", skysub="SKYDONE")
case("statsec", statsec="[5:30,3:20]")
case("limits", lower=400.0, upper=900.0)
case("noclip", maxiter=0)
case("clip2", maxiter=2, lnsigrej=2.0, unsigrej=2.0, binwidth=0.05)
case("clip-high", lnsigrej="INDEF", unsigrej=2.5)
case("clip-none", lnsigrej="INDEF", unsigrej="INDEF")
case("masks", imasks=MASKS)
case("masks-used", imasks=MASKS, useimasks="yes")
case("masks-median", imasks=MASKS, useimasks="yes", combine="median")
case("masks-holes", imasks=MASKS, useimasks="yes", hmasks="{h}", blank=5.0)
case("masks-holes-median", imasks=MASKS, useimasks="yes", hmasks="{h}", combine="median",
     blank=-5.0)
for lo, hi in ((0, 1), (1, 0), (1, 1), (0, 2), (1, 2), (2, 1)):
    case(f"masks-reject{lo}{hi}", imasks=MASKS, useimasks="yes", nlorej=lo, nhirej=hi,
         ncombine=6, nmin=4)
case("masks-inverse", imasks="^" + MASKS.replace("m", "g"), useimasks="yes")
case("masks-one", imasks="m1.pl", useimasks="yes")
case("masks-one-median", imasks="m1.pl", useimasks="yes", combine="median")
case("omasks", omasks="{o}")
case("omasks-median", omasks="{o}", combine="median")
case("omasks-reject", omasks="{o}", nhirej=1, unsigrej=2.0)
case("omasks-used", imasks=MASKS, useimasks="yes", omasks="{o}", hmasks="{h}")
case("omasks-inverse", imasks="^" + MASKS.replace("m", "g"), useimasks="yes", omasks="{o}")
case("omasks-statsec", omasks="{o}", statsec="[5:30,3:20]")
case("no-verbose", "a1,a2,a3,a4", verbose="no")
case("short", "s1,s2,s3,s4,s5,s6,s7")
case("short-median", "s1,s2,s3,s4,s5,s6,s7", combine="median")
