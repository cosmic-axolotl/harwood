"""The sessions of the imred.generic gabarito: name: (task, its parameters by IRAF's names)."""

CASES = {}


def _flat1d(name, **more):
    CASES[f"f1_{name}"] = ("flat1d", dict(input="quartz", output="out", interactive=False)
                           | more)


_flat1d("plain")
_flat1d("order", order=7)
_flat1d("columns", axis=2, order=4)
_flat1d("cheb", function="chebyshev", order=6, sample="3:70,80:118")
_flat1d("leg", function="legendre", order=5, naverage=-3)
_flat1d("linear", function="spline1", order=9, low_reject=0.0, high_reject=0.0)
_flat1d("reject", order=5, low_reject=2.0, high_reject=2.0, niterate=4, grow=3.0)
_flat1d("minflat", order=7, minflat=900.0)
_flat1d("highflat", order=7, minflat=1300.0)
_flat1d("allflat", order=7, minflat=1e6)
_flat1d("short", input="quartzs", order=6)
_flat1d("one", input="line", order=6)
_flat1d("section", input="quartz[10:90,5:40]", order=4)
_flat1d("slits", input="quartz[1:120,3:15],quartz[1:120,20:33]", output="sl.fits,sl.fits",
        order=4)
_flat1d("noext", input="quartz[1:120,3:15],quartz[1:120,20:33]", output="sl,sl", order=4)
_flat1d("two", input="quartz,quartzs", output="o1,o2", order=5, axis=2)
_flat1d("dips", input="dips", function="legendre", order=3, minflat=0.0,
        low_reject=0.0, high_reject=0.0)

for _n, _p in {
        "plain": dict(images="quartz"), "short": dict(images="quartzs"),
        "two": dict(images="quartz,quartzs"), "norm": dict(images="quartz", norm=3500.0),
        "sample": dict(images="quartz", sample_section="[20:80,*:3]"),
        "limits": dict(images="quartz", lower=950.0, upper=1200.0),
        "zero": dict(images="quartz", norm=0.0)}.items():
    CASES[f"no_{_n}"] = ("normalize", dict(keeplog=True, logfile="log.txt") | _p)

for _n, _p in {
        "plain": {}, "norm": dict(norm=3500.0), "minflat": dict(minflat=950.0),
        "both": dict(norm=1111.5, minflat=950.0),
        "sample": dict(sample_section="[20:80,*:3]", minflat=900.0),
        "short": dict(image="quartzs", minflat=950.0),
        "edge": dict(image="quartzs", minflat=1000.0)}.items():
    CASES[f"nf_{_n}"] = ("normflat", dict(image="quartz", flatfield="flat", keeplog=True,
                                          logfile="log.txt") | _p)

for _n, _p in {
        "plain": dict(input="a1,a2,a3", output="b1,b2,b3"),
        "real": dict(input="a1,a2,a3", output="b1,b2,b3", pixtype="real"),
        "same": dict(input="a4", output="b4"),
        "sreal": dict(input="s1,s2", output="t1,t2", pixtype="real"),
        "short": dict(input="s1,s2", output="t1,t2"),
        "sdark": dict(input="s1,s2", output="t1,t2", darkimage="darks", pixtype="real"),
        "ushort": dict(input="u1", output="t1"),
        "place": dict(input="a1,a2", output="a1,a2"),
        "missing": dict(input="a1,none,zero,a2", output="b1,b2,b3,b4"),
        "few": dict(input="a1,a2", output="b1"),
        "nodark": dict(input="a1", output="b1", darkimage="none")}.items():
    CASES[f"da_{_n}"] = ("darksub", dict(darkimage="dark", exposure="exptime") | _p)
