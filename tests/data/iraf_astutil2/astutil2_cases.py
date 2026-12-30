"""The sessions: name -> what IRAF's astutil tasks are given, by IRAF's names."""

NUM = {"f": 590.0, "gmm": 226.0, "blaze": 4.5, "theta": -10.5, "order": 1,
       "wavelength": 6922.6, "dispersion": 70.7}
_KEYS = tuple(NUM)


def _without(*names, **more):
    return {**NUM, **more, **dict.fromkeys(names)}


GRATINGS = {
    "default": {},
    "all": dict(NUM),
    **{f"no_{a}": _without(a) for a in _KEYS},
    **{f"no_{a}_{b}": _without(a, b) for i, a in enumerate(_KEYS) for b in _KEYS[i + 1:]},
    "echelle": dict(echelle=True, f=590, gmm=31.6, blaze=63.45, theta=None, order=62,
                    wavelength=8000.0),
    "echelle_order": dict(echelle=True, f=590, gmm=31.6, blaze=63.45, theta=69, order=None,
                          wavelength=8000.0),
    "echelle_tm": dict(echelle=True, f=590, gmm=31.6, blaze=63.45, theta=None, order=None,
                       wavelength=8000.0, dispersion=5.0),
    "wrapped": dict(NUM, theta=345.0),
    "wrapped_b": _without("blaze", theta=345.0),
    "three": _without("f", "gmm", "order"),
    "impossible": _without("theta", gmm=5000.0, order=3),
    "impossible2": _without("blaze", "theta", f=9000.0),
    "zero": dict(NUM, blaze=0.0, theta=0.0),
    "negative": dict(NUM, f=-3.0, order=-1),
    "g_zero": _without("gmm", blaze=0.0, theta=0.0001),
}

COORDS = ("12:34:56.7 -12:34:56 1950\n12:34:56.7 -12:34:56 2000.0\n12.5 30\n0 0 1950\n"
          "17:42:24 -28:55 1950\n12:49 27.4 1950\n# remark\n\n5 abc\n23:59:59.99 89:59 1987.5\n"
          "6:45:08.9 -16:42:58 2000 more\n1,2,2000\n")
GALCOORDS = ("0 0\n123 27.4 1950\n359.9999 -89.5 2000\n120.5 -30:15 1987.5\n184:33 -5:47 2000\n"
             "bad\n33 90 1950\n-10 5 2000\n")
GALACTIC = {
    "plain": dict(input="coords"),
    "noprint": dict(input="coords", print_coords=False),
    "back": dict(input="galcoords", in_coords="galactic"),
    "back_noprint": dict(input="galcoords", in_coords="galactic", print_coords=False),
    "two": dict(input="coords,coords", print_coords=False),
}

ASTCALC_TEXT = {
    "arith": """a = 1 + 2 * 3
b = a / 2
c = a / 2.
d = 2 ** 10
e = 1.5d0 * 3
f = "x" // str (a)
g = a > 3
h = (a > 3) ? "big" : "small"
i1 = 1:30 * 2
j = double ("1:30") * 2.
k = -a ** 2
print (a, b, c, d, e, f)
print (g, h, i1, j, k)
print ()
l = 7 / 2 * 2.0
m = sqrt (2.)
n = sqrt (2d0)
o = log10 (1000.)
p = nint (3.7)
q = 1 / 3.
r = 1 / 3d0
print (l, m, n, o, p, q, r)
""",
    "functions": """s = sexstr (12.5)
s2 = sexstr (12.56789, 2)
s3 = sexstr (-0.5, 3)
s4 = sexstr ("12:30:15.678", 1)
s5 = sexstr (59.99999999)
e1 = epoch ("1987-06-15")
e2 = epoch ("15/06/87", "12:30:00")
e3 = epoch ("1999-12-31T23:59:59")
e4 = epoch ("1999-12-31T23:59:59", 5)
j1 = julday ("1987-06-15")
j2 = julday ("15/06/87", 12.5)
j3 = julday ("2000-01-01T12:00:00")
m1 = mst ("1987-06-15", 111.6)
m2 = mst ("15/06/87", "5:30", 111.6)
m3 = mst ("1987-06-15T05:30:00", obsdb ("kpno", "longitude"))
p1 = precess ("12:34:56.7", "-12:34:56", 1950, 2000)
p2 = precess (1.5, -20, 1950., 1987.5)
p3 = ra_precess ("12:34:56.7", "-12:34:56", 1950, 2000)
p4 = dec_precess ("12:34:56.7", "-12:34:56", 1950, 2000)
a1 = airmass (12.5, 30, 13., 32)
a2 = eairmass (12.5, 30, 13., 1200, 32)
a3 = airmass ("12:30", "-20:00", "9:00", obsdb ("kpno", "latitude"))
o1 = obsdb ("kpno", "name")
o2 = obsdb ("ctio", "timezone")
o3 = obsdb ("ctio", "altitude")
d1 = arcsep (12.5, 30, 12.50001, 30.0001)
d2 = arcsep (0, 90, 12, 89)
print (s, s2, s3, s4, s5)
printf ("%.8f %.8f %.8f %.8f\\n", e1, e2, e3, e4)
printf ("%.5f %.5f %.5f\\n", j1, j2, j3)
print (m1, m2, m3)
print (p1, p2, p3, p4)
printf ("%.10g %.10g %.10g %.10g %.10g\\n", a1, a2, a3, d1, d2)
print (o1, o2, o3)
""",
    "formats": """n = 42
x = 3.14159265
s = "text"
b = n > 3
printf ("[%d] [%5d] [%-5d] [%05d]\\n", n, n, n, n)
printf ("[%g] [%f] [%.3f] [%10.2f] [%-10.2f] [%e] [%.3e]\\n", x, x, x, x, x, x, x)
printf ("[%s] [%10s] [%-10s] [%.2s] [%6.3s]\\n", s, s, s, s, s)
printf ("[%h] [%.2h] [%12.1h] [%m] [%H] [%M]\\n", x, x, x, x, x, x)
printf ("[%b] [%o] [%x] [%r2] [%c] [%u]\\n", n, n, n, n, n, n)
printf ("[%d] [%g] [%s] [%s] [%s]\\n", x, n, n, x, b)
printf ("[%*d] [%.*f] [%-*.*f] 100%%\\n", 6, n, 2, x, 9, 3, x)
printf ("a\\tb%5wc%20td %d\\n", n)
t = format ("%d and %s", n, s)
print (t)
printf ("no newline ")
printf ("then one\\n")
printf ("[%s] [%d]\\n", n)
print ("next")
printf ("[%d]\\n", n, 7)
print ("last")
""",
    "ifs": """x = 5
if (x > 3)
    print ("yes")
else
    print ("no")
endif
if (x < 3)
    print ("yes")
else
    print ("no")
endif
if (x)
    print ("x")
endif
if ("yes")
    print ("yes string")
endif
if ("no")
    print ("no string")
endif
if (0.0)
    print ("zero")
endif
z = if (3)
print (z)
# a remark
y = 1 + \\
    2 + \\
    3
print (y)      # after
x = 5 = 5
print (x)
= 7
quit
print ("never")
""",
    "scan": """n = scan ("1 2.5 abc 12:30 'two words' 0x1f 7b", "a", "b", "c", "d", "e", "f", "g")
print (n, a, b, c, d, e, f, g)
n = scan ("1 2", "p", "q", "r")
print (n, p, q)
s = "12:30:00"
t = real (s) + 1
print (t)
@"date-obs" = "1987-06-15"
print (@"date-obs")
@'odd name' = 3
print (@'odd name' + 1)
$x = 4
print ($x)
long_name.with$things = 2
print (long_name.with$things)
""",
    "clget": """v = clget ("airmass.scale")
w = clget ("gratings.blaze")
o = clget ("rvcorrect.observatory")
print (v, w, o)
""",
}
ASTCALC_ERROR = {
    "undefined": "print (nothing)\n",
    "concat": "x = 'a' // 3\n",
    "mixed": "s = '12:30:00'\nt = s + 1\n",
    "ifbare": "x = 3\nif x\nprint (x)\n",
    "function": "x = nofunc (3)\n",
    "nargs": "x = airmass (3)\n",
    "nargs2": 'x = mst ("1987-06-15")\n',
    "date": 'x = julday ("June 5")\n',
    "error": 'print ("a")\nerror ("my own reason")\nprint ("b")\n',
    "syntax": "x = 3 +\nprint (x)\n",
    "string": "x = 'abc\nprint (3)\n",
    "noimage": 'x = imget ("title")\n',
    "notable": 'x = fscan ("a")\n',
    "format": 'printf (3)\n',
    "obs": 'x = obsdb ("nowhere", "latitude")\n',
    "obspar": 'x = obsdb ("kpno", "nothing")\n',
    "hash": 'print ("a#b")\n',
    "at": '@"abc = 3\n',
}
ASTCALC = {
    **{name: dict(commands=text) for name, text in ASTCALC_TEXT.items()},
    **{f"{name}_v": dict(commands=ASTCALC_TEXT[name], verbose=True)
       for name in ("arith", "functions", "ifs", "scan")},
    **{f"error_{name}": dict(commands=text) for name, text in ASTCALC_ERROR.items()},
    "images": dict(images="im1,im2,im3", commands="""t = imget ("title")
r = imget ("RA")
e = imget ("exptime")
n = imget ("naxis1")
i = imget ("i_naxis1")
q = imget ("NAXIS1")
x = imget ("missing")
c = imget ("count")
w = imget ("weird")
print ($I, "|", t, "|", r, e, n, i, q, "|", x, "|", c, w)
if (x == "")
    print ("missing")
endif
"""),
    "error_bool": dict(images="im1", commands='x = imget ("flag")\n'),
    "imput": dict(images="im1,im2", commands="""a = imput ("NEW", 3)
print (a)
print (imput ("newreal", 2.5))
print (imput ("newdbl", 2.5d0 / 3))
print (imput ("third", 1. / 3))
print (imput ("NEWSTR", "some text"))
print (imput ("quote", "it's"))
print (imput ("NEWBOOL", 3 > 2))
print (imput ("exptime", 77))
print (imput ("count", "many"))
print (imput ("big", 1234567890123.d0))
print (imput ("long", 1.5e-20))
print (imdel ("ra"))
print (imdel ("ra"))
print (imget ("ra") // "<")
imput ("title", "another title")
"""),
    "table": dict(table="table", commands="""n = fscan ("name", "a", "b")
print (n, name, a, b)
"""),
    "table_images": dict(table="table", images="im1,im2", commands="""fscan ("name", "a")
print (name, a, $I)
imput ("object", name)
"""),
    "table_images3": dict(table="table2", images="im1,im2,im3", commands="""fscan ("name")
print (name, $I)
"""),
    "table_twice": dict(table="table", commands="""fscan ("a")
fscan ("b")
print (a, b)
"""),
    "carry": dict(images="im1,im2", commands="""if ($I == "im1")
    sum = 0
endif
sum = sum + imget ("exptime")
print (sum)
"""),
}

ASTHEDIT_TEXT = {
    "simple": """NEW = 3
NEWR = 2.5
NEWD = 1.d0 / 3
NEWS = "a string"
NEWB = (3 > 2)
EXPTIME = exptime * 2
$tmp = count + 1
COUNT = $tmp
RA2 = ra * 15
AIR = airmass (ra, dec, 13., 32)
SEX = sexstr (ra, 2)
WEIRD
MISSING
NAME = $I
@"date-obs" = "2001-01-01"
EP = epoch (@"date-obs")
toolongname = 4
""",
    "ifs": """if (exptime > 30)
    LONG = "yes"
else
    LONG = "no"
endif
print ($I, " ", LONG)
quit
NEVER = 1
""",
    "special": """title = "new title"
flag = no
n1 = naxis1
N2 = i_naxis1
""",
}
OLD = """NEW 3
NEWS "a string"
exptime exptime + 1
if (exptime > 30)
    print ("long")
endif
WEIRD
print (new)
quit
"""
ASTHEDIT_ERROR = {"undefined": "A = 1\nB = nokey\n", "variable": "$a = $b\n",
                  "late": "A = 1\nerror (\"stop\")\n"}
ASTHEDIT = {
    **{name: dict(images="im1,im2", commands=text) for name, text in ASTHEDIT_TEXT.items()},
    **{f"{name}_v": dict(images="im1,im2", commands=text, verbose=True)
       for name, text in ASTHEDIT_TEXT.items()},
    "noupdate": dict(images="im1", commands=ASTHEDIT_TEXT["simple"], update=False, verbose=True),
    "old": dict(images="im1,im2", commands=OLD, oldstyle=True, verbose=True),
    "table": dict(images="im1,im2", table="table", colnames="name a b",
                  commands="OBJECT = $name\nVAL = $a * 2\nTXT = $b\n", verbose=True),
    "table_short": dict(images="im1,im2,im3", table="table2", colnames="name",
                        commands="OBJECT = $name\n"),
    "none": dict(images="", commands='A = 3\nprint (a + 1)\n$b = 2\nprint ($b)\n'),
    "notthere": dict(images="nofile,im2", commands="NEW = 1\n"),
    **{f"error_{name}": dict(images="im1,im2", commands=text)
       for name, text in ASTHEDIT_ERROR.items()},
}

ASTRADIUS = {
    "hour": dict(images="im1,im2,im3", racenter="12:30", deccenter="-20:00", epcenter=1950.0,
                 radius=100.0),
    "wide": dict(images="im1,im2,im3", racenter="12:30:10", deccenter="-20:01",
                 epcenter=2000.0, radius=5000.0),
    "none": dict(images="im1,im2,im3", racenter="0:30:10", deccenter="20:01",
                 epcenter=2000.0, radius=5000.0),
}

CCDTIME = {
    "time": dict(telescope="0.9m", detector="t2kb", time=None),
    "mag": dict(telescope="4m", detector="t2kb", time=300.0, magnitude=None, snr=20.0),
    "snr": dict(telescope="4m", detector="t2kb", time=300.0, magnitude=22.5, snr=None),
    "all": dict(telescope="2.1m", detector="t2kb", time=300.0, magnitude=22.5, snr=30.0),
    "moon": dict(telescope="2.1m", detector="T2KB", time=None, phase=10.0, airmass=2.0,
                 seeing=3.0, sum=2),
    "moon2": dict(telescope="2.1m", detector="t2kb", time=None, phase=20.0),
    "filters": dict(telescope="4m", detector="t2kb", f1="U,B,V", f2="", f3="nofilter",
                    f4="I", f5=""),
    "filter_case": dict(telescope="4m", detector="t2kb", f1="v", f2="", f3="", f4="", f5=""),
    "ctio_list": dict(telescope="?", detector="?", database="ctio"),
    "ctio": dict(telescope="0.9m", detector="tek1k", database="ctio"),
    "list_t": dict(telescope="?", detector="t2kb"),
    "list_d": dict(telescope="4m", detector="?"),
    "list_f": dict(telescope="4m", detector="t2kb", f1="?"),
    "two_missing": dict(telescope="4m", detector="t2kb", time=None, snr=None),
    "no_telescope": dict(telescope="nothere", detector="t2kb"),
    "no_detector": dict(telescope="4m", detector="nothere"),
    "no_filter": dict(telescope="4m", detector="t2kb", f1="xx", f2="", f3="", f4="", f5=""),
    "bad_time": dict(telescope="4m", detector="t2kb", time=-1.0),
    "faint": dict(telescope="4m", detector="t2kb", time=0.01, magnitude=None, snr=500.0),
}


def pdm_files():
    """Light curves: made by a rule, not by chance, so that both sides read the same."""
    import math

    def curve(n, period, step, amp=0.4, err=False, seasons=1):
        lines, u = [], 12345
        for i in range(n):
            u = (u * 1103515245 + 12345) % 2 ** 31
            t = 100.0 + i * step + 0.3 * step * (u / 2 ** 31)
            t += (i * seasons // n) * 40 * step
            u = (u * 1103515245 + 12345) % 2 ** 31
            m = 12.0 + amp * math.sin(2 * math.pi * t / period) + 0.05 * (u / 2 ** 31 - 0.5)
            lines.append(f"{t:.5f} {m:.4f}" + (f" {0.01 + 0.02 * u / 2 ** 31:.3f}" if err
                                                else ""))
        return "\n".join(lines) + "\n"

    long = curve(250, 0.7312, 0.21)
    return {
        "short.dat": curve(40, 1.372, 0.31), "long.dat": long,
        "errs.dat": curve(60, 2.1, 0.47, err=True), "seasons.dat": curve(150, 0.9, 0.23,
                                                                         seasons=3),
        "one.dat": "\n".join(line.split()[1] for line in curve(50, 6.3, 1.0).splitlines())
                   + "\n",
        "bad.dat": "# title\n\n1 2\n2 3\n  3   2.5\n4\n5 2 7\n6 3\n7 2\n8 3.1\n",
    }


PDM = {
    "short": dict(infiles="short.dat", minp=0.5, maxp=5.0),
    "long": dict(infiles="long.dat", minp=0.2, maxp=2.0, ntheta=300),
    "errs": dict(infiles="errs.dat", minp=0.8, maxp=6.0, ntheta=50, flip=True),
    "seasons": dict(infiles="seasons.dat", minp=0.3, maxp=3.0, autoranges=True, nsigma=3.0),
    "one": dict(infiles="one.dat", minp=2.0, maxp=20.0),
    "bad": dict(infiles="bad.dat", minp=1.0, maxp=5.0, ntheta=20),
    "minzero": dict(infiles="short.dat", minp=0.0, maxp=5.0, ntheta=20),
    "two": dict(infiles="short.dat,long.dat", minp=0.5, maxp=2.0),
    "empty": dict(infiles="short.dat", minp=0.0, maxp=0.0),
}

SHOW = ":show\n"
#: Cursor files: x y wcs key [colon text].
PDM_KEYS = {
    "tour": ("short.dat", {}, """0 0 1 :minp 0.5
0 0 1 :maxp 5
0 0 1 :minp
0 0 1 :maxp
0 0 1 :minf
0 0 1 :maxf
0 0 1 :ntheta 80
0 0 1 :ntheta
0 0 1 k
1.4 .5 1 g
1.4 .5 1 a
1.2 .5 1 m
1.6 .5 1 m
0 0 1 :signif
0 0 1 :signif 1.1
0 0 1 :ampep
0 0 1 :ampep 2
1.372 0.2 1 p
0 0 1 g
0 0 1 a
0.3 12.3 1 d
0 0 1 a
0.3 12.3 1 u
0 0 1 a
0 0 1 e
0 0 1 r
0 0 1 :vshow vshow.txt
0 0 1 q
"""),
    "freq": ("short.dat", dict(minp=0.5, maxp=5.0, ntheta=60), """0 0 1 i
0.72 .5 1 g
0.72 .5 1 a
0.5 .5 1 ,
1.2 .5 1 .
0 0 1 i
0.8 .5 1 m
1.0 .5 1 m
0.73 .2 1 p
0 0 1 :vshow vshow.txt
0 0 1 q
"""),
    "auto": ("short.dat", {}, """0 0 1 k
0 0 1 :show show.txt
0.9 .5 1 ,
2.2 .5 1 .
0 0 1 k
0 0 1 :vshow vshow.txt
0 0 1 q
"""),
    "sample": ("long.dat", dict(minp=0.3, maxp=1.5, ntheta=60), """0 0 1 :sample
110 12 1 s
125 12 1 s
130 12 1 s
140 12 1 s
0 0 1 :sample
0 0 1 k
0 0 1 :show show.txt
0 0 1 h
0 0 1 t
0 0 1 :sample
0 0 1 :sample 100:120
0 0 1 k
0 0 1 :signif
0 0 1 :alldata
0 0 1 :sample
0 0 1 k
0 0 1 :vshow vshow.txt
0 0 1 q
"""),
    "trend": ("errs.dat", dict(minp=0.8, maxp=6.0, ntheta=60), """0 0 1 x
0 0 1 k
0 0 1 :phase
0 0 1 e
0 0 1 z
0 0 1 r
0 0 1 :vshow vshow.txt
0 0 1 x
0 0 1 :origdata
0 0 1 j
0 0 1 :phase 3
0 0 1 :vshow vshow2.txt
0 0 1 q
"""),
    "wrong": ("short.dat", {}, """0 0 1 g
0 0 1 a
0 0 1 ,
0 0 1 .
0 0 1 m
0 0 1 p
0 0 1 b
0 0 1 :nothing
0 0 1 :signif
0 0 1 :ampep
0 0 1 :ntheta 600
0 0 1 :minf 0.2
0 0 1 :maxf 2
0 0 1 :minp
0 0 1 :maxp
0 0 1 :ntheta 30
0 0 1 k
0 0 1 f
0 0 1 s
0 0 1 q
"""),
    "delete": ("short.dat", dict(minp=0.5, maxp=5.0, ntheta=40), """103 12.3 1 d
104 11.7 1 d
106 12.1 1 d
104 11.7 1 u
0 0 1 h
0 0 1 k
0 0 1 :signif
0 0 1 :ampep
0 0 1 :phase
0 0 1 :vshow vshow.txt
0 0 1 :unreject
0 0 1 k
0 0 1 :vshow vshow2.txt
0 0 1 q
"""),
    "fit": ("short.dat", dict(minp=0.5, maxp=5.0, ntheta=40), """0 0 1 j
0 0 1 f
0 0 1 :function legendre
0 0 1 :order 3
0 0 1 f
103 12.3 1 d
0 0 1 f
0 0 1 q
0 0 1 j
0 0 1 j
0 0 1 k
0 0 1 :phase
0 0 1 f
0 0 1 :order 2
0.3 0.3 1 d
0 0 1 f
0 0 1 q
0 0 1 :vshow vshow.txt
0 0 1 q
"""),
}
