"""apfile's cases: files, incolumns, and the parameters that are not the defaults. largeap
is always given: IRAF's own default, 0, is under the minimum apfile.par sets, and the task
stops on it."""

ORDER = "1,2,3,4,5,6,7,8,28,48"
OTHER = "65 44 43 2 67 66 68 45 3 23"

CASES = {
    "plain": ("plain.txt", ORDER, {}),
    "small": ("plain.txt", ORDER, dict(smallap=2, largeap=15, maglim=0.05, nparams=5)),
    "four": ("plain.txt", ORDER, dict(smallap=3, largeap=14, nparams=4, swings=1.5)),
    "other": ("other.txt", OTHER, {}),
    "two": ("one.txt,two.txt", ORDER, {}),
    "bad": ("bad.txt", ORDER, {}),
    "radii": ("radii.txt", ORDER, {}),
    "noair": ("plain.txt", "1,2,3,4,5,0,7,8,28,48", {}),
    "obs": ("plain.txt", ORDER, dict(obsparams="obs.dat")),
    "few": ("plain.txt", "1,2,3", {}),
    "many": ("plain.txt", ORDER + ",60", {}),
}

for _files, _columns, _params in CASES.values():
    _params.setdefault("largeap", 20)
