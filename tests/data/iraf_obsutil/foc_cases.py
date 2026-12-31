"""The cases of tests/test_specfocus_iraf.py: name -> (images, parameters), as IRAF takes
them."""

ALL = "a1,a2,a3,a4,a5,a6,a7"
COLS = ALL.replace("a", "c")
CASES: dict[str, tuple[str, dict]] = {
    "plain": (ALL, {}),
    "keyword": (ALL, {"focus": "spfocus"}),
    "step": (ALL, {"focus": "400x-50"}),
    "range": (ALL, {"focus": "1-13x2"}),
    "list": (ALL, {"focus": "5,3,1,2,4,6,7"}),
    "twice": (ALL, {"focus": "1,1,2,2,3,3,4"}),
    "samples": (ALL, {"focus": "100x50", "nspectra": 3, "ndisp": 3}),
    "noshifts": (ALL, {"focus": "100x50", "nspectra": 3, "ndisp": 3, "shifts": "no"}),
    "spectra": (ALL, {"focus": "100x50", "nspectra": 5}),
    "even": (ALL, {"focus": "100x50", "nspectra": 4, "ndisp": 2}),
    "pieces": (ALL, {"focus": "100x50", "ndisp": 4}),
    "columns": (COLS, {"focus": "100x50", "nspectra": 3, "ndisp": 3}),
    "slit": (ALL, {"focus": "100x50", "nspectra": 2, "slit1": 11, "slit2": 45}),
    "slit-back": (ALL, {"focus": "100x50", "slit1": 45, "slit2": 11}),
    "level": (ALL, {"focus": "100x50", "level": 0.2}),
    "percent": (ALL, {"focus": "100x50", "level": 80.0}),
    "narrow": (ALL, {"focus": "100x50", "corwidth": 9}),
    "wide": (ALL, {"focus": "100x50", "corwidth": 41}),
    "one": ("a3", {}),
    "one-samples": ("a3", {"nspectra": 3, "ndisp": 2}),
    "two": ("a3,a5", {"focus": "200,300"}),
    "three": ("a2,a4,a6", {"focus": "150,250,350"}),
    "lines": ("o1,o2,o3,o4,o5,o6,o7", {"focus": "spfocus", "dispaxis": 1, "ndisp": 2}),
    "single-lines": (ALL, {"focus": "100x50", "nspectra": 3, "slit1": 20, "slit2": 22}),
}

THREE = {"focus": "100x50", "nspectra": 3, "ndisp": 3}
#: name -> (images, parameters, what the cursor gives: x, y, graph, key).
SESSIONS: dict[str, tuple[str, dict, str]] = {
    "tour": (ALL, THREE, """2 2 1 p
1.1 2.9 2 p
2.9 1.2 4 p
2 2 4 s
1 3 6 s
4 1 5 w
150 5.4 3 w
2.7 1.8 8 w
1 1 8 z
1 1 7 b
3 1 1 r
0 0 0 q
"""),
    "tell": (ALL, THREE, """1 3 1 \\040
3 3 1 w
300 4.2 3 \\040
1.2 1.3 8 \\040
3 2 8 p
1 1 4 \\040
3 3 2 \\040
0 0 0 q
"""),
    "delete": (ALL, THREE, """2 2 1 w
4 1 8 d
4 1 8 i
200 3.2 3 d
0 0 0 x
0 0 0 p
2 2 8 p
1 3 2 d
0 0 0 s
4 1 4 u
0 0 0 i
1 1 1 u
0 0 0 s
0 0 0 b
0 0 0 q
"""),
    "columns": (COLS, THREE, """1 1 1 p
3 3 2 s
2 2 6 z
0 0 0 b
0 0 0 w
0 0 0 q
"""),
    "samples-only": ("a3", {"nspectra": 3, "ndisp": 2}, """1 3 2 r
2 1 6 z
0 0 0 b
0 0 0 q
"""),
    "images-only": (ALL, {"focus": "100x50"}, """2 1 4 s
5 1 5 r
300 4 3 z
0 0 0 b
0 0 0 q
"""),
    "one": ("a3", {}, """0 0 0 b
0 0 0 q
"""),
    "two": ("a3,a5", {"focus": "200,300", "nspectra": 2}, """1 1 1 w
2 1 8 p
1 2 2 s
0 0 0 q
"""),
    "crowded": (ALL, {"focus": "100x50", "nspectra": 7}, """1 6 1 p
3 2 4 w
1 2 1 s
0 0 0 q
"""),
    "noshifts": (ALL, {**THREE, "shifts": "no"}, """1 1 1 p
0 0 0 z
0 0 0 q
"""),
}
