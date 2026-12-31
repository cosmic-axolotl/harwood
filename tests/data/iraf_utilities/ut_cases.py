"""Inputs and calls of the utilities package, for run.py (IRAF) and test_utilities_iraf.py."""

import random

_r = random.Random(7)
_xy = [(k * 0.5, 3 + 0.7 * k - 0.02 * k * k + _r.gauss(0, 0.3)) for k in range(30)]
_xyz = [(_r.uniform(1, 90), _r.uniform(1, 95), _r.uniform(1, 100)) for _ in range(40)]

FILES = {
    "tabs.txt": "a\tb\tc\n\tx\n12345678\ty\n1234567\tz\n\t\tdeep\nno tabs\nend \t of\t\n",
    "blanks.txt": "        x\n    y   z\n1234567 8\n12345678 9\na               b\n   \nab      c  d\n",
    "text.txt": "Hello World, abc ABC xyz 019\naabbcc  aaa---bbb\nLine 3: a-z [x] ^ \\ end\n\nlast\n",
    "other.txt": "SECOND file\nTwo\n",
    "seven.txt": "".join(f"line {k}\n" for k in range(1, 8)),
    "xy.txt": "".join(f"{x:.2f} {y:.4f} {0.1 + 0.01 * k:.3f}\n" for k, (x, y) in enumerate(_xy)),
    "bad.txt": "# x y\n1 2 .1\n2 4.1 .1\n\n3\n3 6.2 0\n4 7.9\n5 10.3 .2\n6 12.1 .1\n7 14 .3\n",
    "line.txt": "".join(f"{k} {2 * k + 1}\n" for k in range(1, 7)),
    "neg.txt": "1 -2\n2 0\n3 5\n4 9\n5 20\n6 28\n",
    "two.txt": "1 2\n2 5\n",
    "flat.txt": "1 5\n2 5\n3 5\n4 5\n",
    "many.txt": "".join(f"{k} {(k * 37 % 101) / 10}\n" for k in range(1, 1006)),
    "big.txt": "".join(f"{5000 + 3 * k} {1e4 + 2.5 * k + (k * 7 % 5)}\n" for k in range(20)),
    "xyz.txt": "".join(f"{x:.2f} {y:.2f} {z:.2f}\n" for x, y, z in _xyz),
    "xyzw.txt": "# x y z w\n" + "".join(
        f"{x:.2f} {y:.2f} {z:.2f} {0.5 + (k % 4)}\n" for k, (x, y, z) in enumerate(_xyz)),
    "at.txt": "20 18\n66.4 80\n1000 3\n48 35 9\nx y\n",
    "three.txt": "1 1 1\n2 2 2\n3 1 4\n",
}
BINARY = {"bin.dat": bytes(range(256)) * 4 + b"abc", "even.dat": bytes(range(256)) * 4}

CASES = {}


def _add(name, task, args):
    CASES[name] = (task, args)


for _v in ("0", "5", "65", "127", "128", "255", "256", "256x", "256b", "32767", "40000", "65535",
           "65536", "2147483647", "-1", "-5", "-128", "-200", "-256", "-300", "-32768",
           "-40000", "-65537", "-2147483647", "32", "1", "7", "8", "9", "10", "11", "12", "13",
           "27", "31", "34", "39", "92", "126"):
    _add(f"ba_{_v.replace('-', 'm')}", "bases", _v)
_add("ba_nov", "bases", "300 verbose-")
for _n in "124":
    _add(f"ba_n{_n}", "bases", f"65 nbyte={_n}")
    _add(f"ba_o{_n}", "bases", f"70000 nbyte={_n}")
    _add(f"ba_m{_n}", "bases", f"-3 nbyte={_n}")

_add("de_def", "detab", "tabs.txt")
_add("de_four", "detab", 'tabs.txt tablist="5 +4"')
_add("de_null", "detab", 'tabs.txt tablist=""')
_add("de_list", "detab", 'tabs.txt tablist="4 12,20,30"')
_add("de_two", "detab", "tabs.txt,blanks.txt")
_add("de_past", "detab", 'tabs.txt tablist="3 5"')
_add("en_past", "entab", 'blanks.txt tablist="3 5"')
_add("de_plus", "detab", 'tabs.txt tablist="3,+2"')
_add("de_bad", "detab", 'tabs.txt tablist="x"')
_add("en_def", "entab", "blanks.txt")
_add("en_four", "entab", 'blanks.txt tablist="9 +4"')
_add("en_list", "entab", 'blanks.txt tablist="4 9"')
_add("en_tabs", "entab", "tabs.txt")
_add("lc_one", "lcase", "text.txt")
_add("uc_one", "ucase", "text.txt")

for _n, _a in {"up": "a-z A-Z", "del": "abc delete+", "not": "^abc A", "notnl": '"^a-z\\n" " "',
               "order": "ba xy", "short": "abc x", "collapse": "abc x collapse+",
               "long": "a xyz", "rev": "c-a 123", "dash": '"a-" "_."', "lead": '"-a" "12"',
               "dnot": '"^a-z\\n" delete+', "esc": '"\\n" " "', "mixed": "a-Z x",
               "notkeep": '"^abc\\n" "xy"', "digits": "0-9 9-0", "sp": '" " "\\n" collapse+',
               "splus": '"a " "\\n" collapse+', "twice": "aba xyz"}.items():
    _add(f"tr_{_n}", "translit", f"text.txt {_a}")

for _n, _a in {"def": "10 1", "cols": "5 3", "dig": "6 2 ndigits=7", "one": "8 1 ndigits=1",
               "scale": "6 2 scale=100.", "seed": "5 2 seed=42", "big": "5 2 scale=1e6 ndigits=3",
               "zero": "3 2 seed=0", "neg": "3 2 seed=-7", "tiny": "5 2 scale=1e-5",
               "minus": "3 2 scale=-20", "large": "3 1 seed=2000000000"}.items():
    _add(f"ur_{_n}", "urand", _a)

_add("sp_text", "split", "seven.txt @ nlines=3")
_add("sp_exact", "split", "seven.txt @ nlines=7")
_add("sp_max", "split", "seven.txt @ nlines=2 maxfiles=2")
_add("sp_quiet", "split", "seven.txt @ nlines=4 verbose-")
_add("sp_ten", "split", "seven.txt @ nlines=4 maxfiles=10")
_add("sp_bin", "split", "bin.dat @ nbytes=400")
_add("sp_odd", "split", "bin.dat @ nbytes=301")
_add("sp_even", "split", "even.dat @ nbytes=512")

for _n, _a in {"one": "xy.txt 1", "two": "xy.txt 2", "five": "xy.txt 5", "ver": "xy.txt 2 verbose+",
               "list": "xy.txt 2 listdata+", "both": "xy.txt 2 listdata+ verbose+",
               "stat": "xy.txt 2 weighting=statistical verbose+",
               "inst": "xy.txt 2 weighting=instrumental verbose+",
               "bad": "bad.txt 1 verbose+", "badi": "bad.txt 1 weighting=instrumental verbose+",
               "exact": "line.txt 1 verbose+", "neg": "neg.txt 2 weighting=statistical verbose+",
               "few": "two.txt 2", "nofree": "two.txt 1 verbose+", "flat": "flat.txt 1 verbose+",
               "files": "xy.txt,line.txt 1", "eight": "xy.txt 8", "ten": "xy.txt 10",
               "big": "big.txt 1 verbose+", "bigthree": "big.txt 3 verbose+",
               "many": "many.txt 1",
               "order12": "xy.txt 12", "const": "flat.txt 1 weighting=statistical",
               "manytwo": "many.txt 3 verbose+"}.items():
    _add(f"po_{_n}", "polyfit", _a)

for _n, _a in {"def": "xyz.txt", "full": "xyz.txt xorder=3 yorder=3",
               "half": "xyz.txt xorder=3 yorder=3 xterms=half",
               "half42": "xyz.txt xorder=4 yorder=2 xterms=half",
               "half24": "xyz.txt xorder=2 yorder=4 xterms=half",
               "none": "xyz.txt xorder=3 yorder=4 xterms=none",
               "cheb": "xyz.txt function=chebyshev xorder=3 yorder=3",
               "leg": "xyz.txt function=legendre xorder=3 yorder=2 xterms=half",
               "user": "xyzw.txt", "uni": "xyzw.txt weighting=uniform",
               "stat": "xyzw.txt weighting=statistical",
               "inst": "xyzw.txt weighting=instrumental",
               "lim": "xyz.txt xmin=10 xmax=80 ymin=0 ymax=100 zmin=20 function=legendre",
               "at": "xyz.txt coordinates=at.txt fit=@.fit",
               "image": "xyz.txt image=@ ncols=12 nlines=9 xorder=3",
               "few": "three.txt", "const": "xyz.txt xorder=1 yorder=1",
               "sing": "line.txt", "singular": "three.txt xorder=2 yorder=1"}.items():
    _add(f"su_{_n}", "surfit", _a)
