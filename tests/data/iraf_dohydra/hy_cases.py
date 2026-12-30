"""The dohydra, doargus and do3fiber cases, in harwood's parameters; run.py turns them into
IRAF's."""

COMMON = dict(objects="obj1,obj2", apref="flat", flat="flat", crval=5400.0, cdelt=4.0,
              threshold=150.0, i_order=1, observatory="kpno")
HYDRA = COMMON | dict(arcs1="arc1,arc2", fibers=12, width=5.0, minsep=6.0, maxsep=13.0,
                      apidtable="fibres.dat", clean=False, lower=-4.0, upper=4.0)
ARGUS = COMMON | dict(arcs1="arc1,arc2", fibers=12, minsep=6.0, clean=False, f_order=10,
                      i_order=3)
COUDE = COMMON | dict(arcs="arc1,arc2", coordlist="linelists$idhenear.dat", f_order=10,
                       i_order=3)
CASES = {
    "hydra": ("dohydra", HYDRA),
    "halves": ("dohydra", HYDRA | dict(flat="", arcs1="part1", arcreplace="replace",
                                       skysubtract=False)),
    "two": ("dohydra", HYDRA | dict(flat="", arcs1="part1,part3",
                                    arcreplace="replace2", apidtable="", skysubtract=False)),
    "header": ("dohydra", HYDRA | dict(flat="", apidtable="obj1.fits", arcs1="arc1")),
    "argus": ("doargus", ARGUS),
    "beams": ("doargus", ARGUS | dict(skyaps="1,4,8", objaps="2,3,5-7", throughput="twi",
                                      clean=True)),
    "coude": ("do3fiber", COUDE | dict(select="nearest")),
    "onearc": ("do3fiber", COUDE | dict(arcs="arc1", recenter=False, flat="", clean=True)),
    "arcs": ("do3fiber", COUDE),
    "noarcs": ("do3fiber", COUDE | dict(arcaps="", arcs="arc1")),
}
#: arcreplace: the lamp lights some fibres in one exposure and the rest in another.
REPLACE = {"replace": "part1 part2 2,4,7-9\n",
           "replace2": "part1 part2 2,4,7-9\npart3 part4 2,4,12\n"}
#: Each task's own parameters; the others are in IRAF's params.
OWN = {"objects", "apref", "flat", "throughput", "arcs", "arcs1", "arcs2", "arcreplace",
       "arctable", "readnoise", "gain", "fibers", "width", "minsep", "maxsep", "apidtable",
       "crval", "cdelt", "objaps", "skyaps", "arcaps", "objbeams", "skybeams", "arcbeams",
       "fitflat", "recenter", "edit", "clean", "dispcor", "skyalign", "savearcs",
       "skysubtract", "saveskys"}
