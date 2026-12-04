MAP = {
    "m_def": (["ifk4"], ["rfk5"], "m_def.db", dict(interactive=False)),
    "m_two": (["ifk4", "igal"], ["rfk5"], "m_two.db", dict(interactive=False, fitgeometry="rscale", nx=5, ny=4, results="m_two.res")),
    "m_leg": (["iappt"], ["rgal"], "m_leg.db", dict(interactive=False, function="legendre", xxorder=3, yyorder=3, calctype="double", transforms="rec2")),
}
REG = {
    "r_def": (["ifk4"], ["rfk5"], {}),
    "r_poly": (["igal"], ["rfk5"], dict(interpolant="poly3", wcsinherit=False, fluxconserve=False)),
    "r_two": (["iecl", "iappt"], ["rgal"], dict(nx=6, ny=6, boundary="constant", constant=-1.0, xmin=5, xmax=55, ymin=3, ymax=48)),
}
