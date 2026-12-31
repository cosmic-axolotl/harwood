"""The runs of starfocus and psfmeasure: name -> (task, images, parameters, the image
cursor, the graphics cursor)."""

FIELD = "41 39\n151 45\n98 91\n45 140\n160 140\n104 152\n0 0 1 q\n"
S, R = ",".join(f"s{k}" for k in range(1, 8)), ",".join(f"r{k}" for k in range(1, 8))
KEY = {"focus": "telfocus"}
P1 = "30 31\n110 35\n71 75\n33 119\n118 112\n5 75\n0 0 1 q\n"
NONE = "0 0 0 q\n"

CASES: dict[str, tuple[str, str, dict, str, str]] = {
    "field": ("starfocus", R, KEY, FIELD, NONE),
    "shorts": ("starfocus", S, KEY, FIELD, NONE),
    "list": ("starfocus", R, {"focus": "3000x50"}, FIELD, NONE),
    "one-star": ("starfocus", R, KEY, "98 91\n0 0 1 q\n", NONE),
    "one-image": ("starfocus", "r3", KEY, FIELD, NONE),
    "center": ("starfocus", "n1,n2", {"focus": "", "coords": "center"}, "", NONE),
    "center-focus": ("starfocus", "n1,n2", {"focus": "1,2", "coords": "center"}, "", NONE),
    "radius": ("starfocus", R, {**KEY, "size": "Radius", "level": 80}, FIELD, NONE),
    "gauss": ("starfocus", R, {**KEY, "size": "GFWHM"}, FIELD, NONE),
    "moffat": ("starfocus", R, {**KEY, "size": "MFWHM", "scale": 0.4}, FIELD, NONE),
    "beta": ("starfocus", R, {**KEY, "size": "MFWHM", "beta": 3.0}, FIELD, NONE),
    "physical": ("starfocus", "s1,s2,s3", {**KEY, "wcs": "world"},
                 "1081 577\n1301 589\n0 0 1 q\n", NONE),
    "exposures": ("starfocus", "m1", {"focus": "1x1", "nexposures": "7", "step": "25"},
                  "35 240\n86 236\n0 0 1 q\n", NONE),
    "exposures-keys": ("starfocus", "m1", {"focus": "foc0", "fstep": "focstep",
                                           "nexposures": "nexp", "step": "shstep"},
                       "35 240\n86 236\n0 0 1 q\n", NONE),
    "exposures-columns": ("starfocus", "m2", {"focus": "1x1", "nexposures": "7", "step": "25",
                                              "direction": "-column"},
                          "240 35\n0 0 1 q\n", NONE),
    "exposures-up": ("starfocus", "m1", {"focus": "1x1", "nexposures": "7", "step": "25",
                                         "direction": "+line", "gap": "beginning"},
                     "36 65\n0 0 1 q\n", NONE),
    "exposures-nogap": ("starfocus", "m1", {"focus": "1x1", "nexposures": "6", "step": "25",
                                            "gap": "none"}, "35 240\n0 0 1 q\n", NONE),
    "psf": ("psfmeasure", "p1", {}, P1, NONE),
    "psf-moffat": ("psfmeasure", "p1", {"size": "MFWHM"}, P1, NONE),
    "psf-saturated": ("psfmeasure", "p1", {"saturation": 11000}, P1, NONE),
    "psf-ignored": ("psfmeasure", "p1", {"saturation": 11000, "ignore_sat": "yes"}, P1, NONE),
    "psf-one": ("psfmeasure", "p1", {}, "30 31\n0 0 1 q\n", NONE),
    "psf-narrow": ("psfmeasure", "n1", {"coords": "center"}, "", NONE),
    "psf-wide": ("psfmeasure", "n2", {"coords": "center", "radius": 12, "iterations": 1,
                                      "sbuffer": 2, "swidth": 8}, "", NONE),
    "psf-images": ("psfmeasure", "r2,r3,r4", {"coords": "mark1"}, FIELD, NONE),
    "psf-all": ("psfmeasure", "r3,p1", {"coords": "markall"}, 
                FIELD + P1.replace("\n", " 1 m\n").replace("q 1 m", "q"), NONE),
    "keys-tour": ("starfocus", R, KEY, FIELD, """3150 3.1 1 b
100 90 1 a
45 140 1 m
0.5 3.3 3 t
40 3.5 5 e
2 1 9 e
3 2 10 g
1 2 9 p
2 1 10 z
3 .5 7 f
3100 .2 2 r
0 0 0 q
"""),
    "keys-info": ("starfocus", R, KEY, FIELD, """3200 3.3 1 i
3050 .1 2 i
0 0 0 a
150 45 1 i
100 3.4 2 i
3.2 140 3 i
40 .1 4 i
.1 40 5 i
0 0 0 s
100 90 1 b
100 90 1 i
150 3150 4 i
100 90 1 m
1 3.5 3 i
1 .1 4 i
0 0 0 t
60 3.5 5 i
0 0 0 e
2 2 9 i
3 1 10 i
0 0 0 q
"""),
    "keys-step": ("starfocus", R, KEY, FIELD, """0 0 0 a
0 0 1 \\040
0 0 1 \\040
98 90 1 e
0 0 9 \\040
0 0 10 \\040
0 0 0 z
0 0 7 \\040
0 0 0 q
"""),
    "keys-delete": ("starfocus", R, KEY, FIELD, """3000 6 1 x
0 0 0 h
0 0 0 p
3300 6 1 x
0 0 0 f
0 0 0 a
160 140 1 d
98 90 1 e
1 1 9 x
0 0 0 i
0 0 0 b
100 150 1 x
0 0 0 s
0 0 0 u
0 0 0 q
"""),
    "keys-colon": ("starfocus", R, KEY, FIELD, """0 0 1 :size
0 0 1 :size GFWHM
0 0 1 :level
0 0 1 :level 80
0 0 1 :overplot yes
0 0 1 :overplot
0 0 0 e
2 2 9 p
0 0 9 z
0 0 7 :overplot no
0 0 7 :size Radius
0 0 7 :beta
0 0 7 :size MFWHM
0 0 7 :beta 3.5
0 0 7 :radius
0 0 7 :xcenter
0 0 7 :xcenter 50
0 0 7 :ycenter 60
0 0 7 :ycenter
0 0 7 :scale
0 0 0 t
0 0 0 q
"""),
    "keys-scale": ("starfocus", R, KEY, FIELD, """0 0 1 :scale .5
0 0 0 b
0 0 0 q
"""),
    "keys-norm": ("starfocus", R, KEY, "98 91\n0 0 1 q\n", """0 0 0 z
4 .9 7 n
5 .97 7 o
0 0 7 :radius 6
0 0 0 f
0 0 0 e
2 1 9 g
0 0 0 q
"""),
    "keys-image": ("starfocus", "r3", KEY, FIELD, """98 90 1 b
98 90 1 f
0 0 0 t
0 0 0 e
2 2 10 p
1 1 10 g
0 0 0 z
0 0 0 q
"""),
    "keys-psf": ("psfmeasure", "p1", {}, P1, """30 30 1 i
70 75 1 e
0 0 10 \\040
1 1 10 d
0 0 0 m
0 0 0 t
0 0 0 u
0 0 0 z
0 0 0 q
"""),
    "keys-g": ("psfmeasure", "p1", {}, "30 31 1 g\n110 35 1 m\n0 0 1 q\n", "0 0 0 q\n" * 2),
    "keys-single": ("psfmeasure", "p1", {}, "30 31 1 g\n0 0 1 q\n", NONE),
}
