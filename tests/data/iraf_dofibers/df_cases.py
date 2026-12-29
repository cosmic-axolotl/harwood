"""The dofibers cases, in harwood's parameters; run.py turns them into IRAF's."""

COMMON = dict(objects="obj1,obj2", apref="flat", flat="flat", arcs1="arc1,arc2", fibers=12,
              width=5.0, minsep=6.0, maxsep=13.0, apidtable="fibres.dat", readnoise="rdnoise",
              gain="gain", crval=5400.0, cdelt=4.0, threshold=150.0, i_order=1, lower=-4.0,
              upper=4.0, observatory="kpno", clean=False)
NODISP = COMMON | dict(arcs1="", dispcor=False, skysubtract=False)
CASES = {
    "all": COMMON | dict(throughput="twi"),
    "clean": COMMON | dict(clean=True, objbeams="1"),
    "nosky": COMMON | dict(skysubtract=False),
    "skyaps": COMMON | dict(skyaps="2,9,12", skybeams="", objbeams="", objaps="3-8",
                            combine="median", reject="none", saveskys=False),
    "plain": COMMON | dict(flat="", skysubtract=False, linearize=False),
    "log": COMMON | dict(flat="", select="nearest", log=True, skysubtract=False),
    "arcfibres": COMMON | dict(flat="", arcbeams="2", skysubtract=False),
    "noarcs": COMMON | dict(flat="", arcaps="1,13", savearcs=False, skysubtract=False),
    "table": COMMON | dict(flat="", arctable="table", skysubtract=False),
    "norefit": COMMON | dict(flat="", refit=False, skysubtract=False),
    "response": NODISP | dict(throughput="twi"),
    "nofit": NODISP | dict(fitflat=False),
    "file": NODISP | dict(throughput="through.dat"),
    "onlytwi": NODISP | dict(flat="", throughput="twi"),
    "onlyfile": NODISP | dict(flat="", throughput="through.dat"),
    "variance": NODISP | dict(flat="", weights="variance"),
    "noids": NODISP | dict(flat="", apidtable="", order="increasing"),
    "shift": COMMON | dict(flat="", arcs2="mov1,mov2", skysubtract=False),
    "align": COMMON | dict(flat="", skyalign=True, skysubtract=False, threshold=600.0),
}
#: The cases PyRAF cannot run, for scripts that pipe keys into identify: IRAF's own CL does.
BY_CL = ("shift", "align")
#: What `table` says.
TABLE = "obj1 arc1\nobj2 arc2\n"
#: dofibers's own parameters; the others are in IRAF's params.
OWN = {"objects", "apref", "flat", "throughput", "arcs1", "arcs2", "arctable", "readnoise",
       "gain", "fibers", "width", "minsep", "maxsep", "apidtable", "crval", "cdelt", "objaps",
       "skyaps", "arcaps", "objbeams", "skybeams", "arcbeams", "fitflat", "clean", "dispcor",
       "skyalign", "savearcs", "skysubtract", "saveskys"}
