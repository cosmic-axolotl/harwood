"""The doslit cases, in harwood's parameters; run.py turns them into IRAF's.

A case is a list of calls made one after the other in the same folder."""

COMMON = dict(objects="star1,star2", arcs="arc1,arc2", width=6.0, crval=5400.0, cdelt=4.0,
              threshold=200.0, observatory="kpno")
FLUX = COMMON | dict(standards="std", extcor=True, fluxcal=True, star_name="hz44")
CASES = {
    "all": [FLUX],
    "fnu": [FLUX | dict(fnu=True, s_order=3, s_function="legendre")],
    "extinction": [COMMON | dict(extcor=True)],
    "wave": [COMMON],
    "mixed": [COMMON | dict(objects="arc2,star2,arc1,star1", arcs="")],
    "nearest": [COMMON | dict(select="nearest", log=True)],
    "nolinear": [COMMON | dict(linearize=False)],
    "noconserve": [COMMON | dict(flux=False)],
    "norefit": [COMMON | dict(refit=False, i_function="chebyshev", i_order=4)],
    "table": [COMMON | dict(arctable="table", arcs="")],
    "pixels": [COMMON | dict(dispcor=False, arcs="")],
    "clean": [COMMON | dict(dispcor=False, arcs="", clean=True, weights="variance")],
    "variance": [COMMON | dict(dispcor=False, arcs="", weights="variance", pfit="fit2d",
                               readnoise="6.", gain="2.")],
    "resize": [COMMON | dict(dispcor=False, arcs="", resize=True, ylevel=0.2)],
    "sky": [COMMON | dict(dispcor=False, arcs="", background="median",
                          b_sample="-15:-8,8:15", lower=-4.0, upper=4.5)],
    "trace": [COMMON | dict(dispcor=False, arcs="", t_function="legendre", t_order=2,
                            t_step=20, nsum=20, line=100, background="none")],
    "notimes": [COMMON | dict(objects="plain")],
    "again": [COMMON | dict(objects="star1"), COMMON],
}
#: What `table` says.
TABLE = "star1 arc1\nstar2 arc2\n"
#: Parameters IRAF keeps in sparams; the others are doslit's.
SPARAMS = {"line", "nsum", "lower", "upper", "ylevel", "t_step", "t_function", "t_order",
           "weights", "pfit", "background", "b_sample", "threshold", "i_function", "i_order",
           "refit", "select", "linearize", "log", "flux", "s_function", "s_order", "fnu"}
