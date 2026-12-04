# wcsmap: tag: (inputs, refs, database, kw)
MAP = {
    "m_def": (["in1"], ["ref"], "m_def.db", dict(interactive=False)),
    "m_two": (["in1", "in2"], ["ref"], "m_two.db", dict(interactive=False, fitgeometry="rscale", nx=5, ny=4, results="m_two.res")),
    "m_leg": (["in2"], ["ref"], "m_leg.db", dict(interactive=False, function="legendre", xxorder=3, yyorder=3, calctype="double", transforms="rec2")),
    "m_phys": (["in2"], ["in1"], "m_phys.db", dict(interactive=False, wcs="physical", nx=4, ny=4)),
}
# wregister: tag: (inputs, refs, kw)
REG = {
    "r_def": (["in1"], ["ref"], {}),
    "r_poly": (["in2"], ["ref"], dict(interpolant="poly3", wcsinherit=False, fluxconserve=False)),
    "r_two": (["in1", "in2"], ["ref"], dict(nx=6, ny=6, boundary="constant", constant=-1.0, xmin=5, xmax=55, ymin=3, ymax=48)),
}
