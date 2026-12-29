"""The sessions of the objmasks gabarito: name: (task, its parameters by IRAF's names)."""

CASES = {}


def _om(name, images="stars", **more):
    CASES[f"om_{name}"] = ("objmasks", dict(images=images, objmasks="om", skys="sky",
                                            sigmas="sig") | more)


_om("plain")
_om("short", "short")
_om("nosky", skys="", sigmas="")
_om("onlysky", sigmas="")
_om("onlysig", skys="")
_om("noconv", convolve="")
_om("block53", convolve="block 5 3")
_om("four", neighbors="4")
_om("cross", convolve="0 1 0, 1 1 1, 0 1 0", ngrow=0)
_om("bool", omtype="boolean")
_om("colors", omtype="colors")
_om("all", omtype="all")
_om("dark", ldetect=True, lsigma=4.0, omtype="all")
_om("onlydark", hdetect=False, ldetect=True, lsigma=4.0)
_om("minpix", minpix=1, hsigma=2.0)
_om("bright", hsigma=8.0, minpix=20)
_om("signif", sigavg=12.0, sigmax=9.0)
_om("nogrow", ngrow=0, agrow=0.0)
_om("grow5", ngrow=5, agrow=4.0)
_om("grow8", ngrow=8, agrow=1.5)
_om("mask", masks="bad.pl")
_om("maskbp", masks="bad.pl", bpval=3)
_om("maskbp0", masks="bad.pl", bpval=0)
_om("maskcol", masks="bad.pl", omtype="colors")
_om("const", skys="500", sigmas="7.5")
_om("constsky", skys="500.5")
_om("constsig", sigmas="7.25")
_om("block3", blksize=-3)
_om("block1", blksize=-1)
_om("block120", blksize=120)
_om("big", blksize=1000)
_om("nsub1", blknsubblks=1)
_om("step", blkstep=3)
_om("noupdate", updatesky=False)
_om("fit", skytype="fit")
_om("fitord", fitxorder=3, fityorder=3, skytype="fit")
_om("fitclip", fithclip=2.5, fitlclip=2.2, fitstep=30.0)
_om("refused", fithclip=1.5, fitlclip=1.5, fitstep=30.0)
_om("fitblk", fitblk1d=4, fitstep=17.0)
_om("fitblk1", fitblk1d=1)
_om("galaxy", "galaxy")
_om("galaxy3", "galaxy", blksize=-3)
_om("exps", "stars", exps="expo")
_om("wide", "wide")
_om("tall", "tall")
_om("cut", "cut", masks="bad.pl")
_om("maps", skys="insky", sigmas="insig")
_om("bilinear", convolve="bilinear 3 3")
_om("gauss", convolve="gauss 5 5 1 1")
_om("small", "small")

THRESH = dict(gain=2.3, readnoise=13.0)
for _n, _p in {
        "level": dict(data=100.0), "average": dict(data=100.0, nframes=3),
        "sum": dict(data=812.5, nframes=5, coaddtype="sum"),
        "quiet": dict(data=100.0, verbose=False),
        "images": dict(images="stars,short"),
        "section": dict(images="stars", section="[1:60,20:90]", nframes=2),
        "midpt": dict(images="stars", center="midpt"),
        "mode": dict(images="stars", center="mode", binwidth=0.05, verbose=False)}.items():
    CASES[f"th_{_n}"] = ("findthresh", THRESH | _p)

for _n, _p in {
        "near": ("1:00:00", "20:00:00", "1:00:03.6", "20:00:03.6"),
        "south": ("5.5", "-69.75", "5.51", "-69.7"),
        "zero": ("23:59:59.5", "10", "0:00:00.5", "10"),
        "far": ("0", "-89", "12", "89"), "same": ("3", "4", "3", "4")}.items():
    CASES[f"sep_{_n}"] = ("skysep", dict(zip(("ra1", "dec1", "ra2", "dec2"), _p,
                                             strict=True)))
CASES["sep_deg"] = ("skysep", dict(ra1="82.5", dec1="-69.75", ra2="82.65", dec2="-69.7",
                                   raunit="deg"))

for _n, _p in {
        "apart": dict(input="apart.txt"), "keep": dict(input="apart.txt", keepcoords=False),
        "extn": dict(input="apart.txt", extn=".lis", keepcoords=False),
        "deg": dict(input="deg.txt", raunit="deg", raformat="%.2H"),
        "sep": dict(input="apart.txt", sep=3.0),
        "zero": dict(input="zero.txt"), "rows": dict(input="rows.txt")}.items():
    CASES[f"gr_{_n}"] = ("skygroup", dict(output="g") | _p)

LISTS = {
    "apart.txt": "2:00:00 10:00:00 a1.fits first\n5.5 -30.5 b1.fits\n"
                 "2:00:02 10:00:20 a2.fits\n"
                 "14:10:00 60:00:00 c1.fits one two\n5.5005 -30.503 b2.fits\n"
                 "2:00:04.5 10:00:40 a3.fits\n14:10:05 60:00:10 c2.fits\n9 0 alone.fits\n",
    "deg.txt": "30.01 10 a\n82.5 -69.7 b\n30.02 10.001 c\n82.52 -69.7 d\n200 5 e\n",
    # Two fields at the sides of 0h.
    "zero.txt": "0.0001 10 a\n23.9999 10 b\n12 10 c\n0.0002 10 d\n12.0001 10 e\n",
    # Two rows of fields, one degree apart, that alternate in right ascension.
    "rows.txt": "".join(f"{3 + i / 2000:.4f} {10 + i % 2} f{i}.fits\n" for i in range(8)),
}
