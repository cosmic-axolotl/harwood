"""The sessions: name -> (task, image, the parameters, by their names in IRAF)."""

INTERPOLANTS = ("nearest", "linear", "poly3", "poly5", "spline3", "sinc", "lsinc", "drizzle")
EDGES = ("nearest", "constant", "reflect", "wrap")
CASES = {}

for image in ("real", "short", "ushort", "int", "double"):
    for option in ("average", "sum"):
        CASES[f"a_{image}_{option}"] = ("blkavg", image, dict(option=option, b1=3, b2=4))
    CASES[f"r_{image}"] = ("blkrep", image, dict(b1=2, b2=3))
CASES["a_cube"] = ("blkavg", "cube", dict(b1=4, b2=5, b3=2))
CASES["a_cube_sum"] = ("blkavg", "cube", dict(option="sum", b1=1, b2=2, b3=5))
CASES["a_line"] = ("blkavg", "line", dict(b1=5))
CASES["a_all"] = ("blkavg", "real", dict(b1=100, b2=100))
CASES["a_lines"] = ("blkavg", "short", dict(b1=1, b2=4))
CASES["r_cube"] = ("blkrep", "cube", dict(b1=1, b2=2, b3=3))
CASES["r_line"] = ("blkrep", "line", dict(b1=3))

for name in (*INTERPOLANTS, "sinc11", "lsinc11[10]", "drizzle[0.5]"):
    tag = name.replace("[", "_").replace("]", "").replace(".", "")
    CASES[f"m_{tag}"] = ("magnify", "real", dict(xmag=2.3, ymag=1.7, interpolation=name))
    CASES[f"m_{tag}_down"] = ("magnify", "real", dict(xmag=-2.6, ymag=0.55,
                                                      interpolation=name))
    CASES[f"m_{tag}_line"] = ("magnify", "line", dict(xmag=1.9, ymag=1, interpolation=name))
    CASES[f"s_{tag}"] = ("shiftlines", "real", dict(shift=2.37, interp_type=name))
    CASES[f"s_{tag}_back"] = ("shiftlines", "real", dict(shift=-3.71, interp_type=name))
for edge in EDGES:
    CASES[f"m_edge_{edge}"] = ("magnify", "real", dict(
        xmag=2, ymag=2, x1=-4.0, x2=20.5, y1=3.3, y2=38.0, boundary=edge, constant=-7.0,
        interpolation="poly3"))
for edge in EDGES:
    CASES[f"s_edge_{edge}"] = ("shiftlines", "real", dict(shift=9.25, boundary_type=edge,
                                                          constant=-7.0))
    CASES[f"s_whole_{edge}"] = ("shiftlines", "int", dict(shift=-6, boundary_type=edge,
                                                          constant=-7.0))
CASES["m_dx"] = ("magnify", "real", dict(xmag=1, ymag=1, dx=0.31, dy=2.2, x1=5, x2=30,
                                         fluxconserve=False))
CASES["m_short"] = ("magnify", "short", dict(xmag=1.5, ymag=1.5))
CASES["m_tall"] = ("magnify", "wide", dict(xmag=1.0, ymag=7.0, interpolation="spline3"))
CASES["s_cube"] = ("shiftlines", "cube", dict(shift=0.4, interp_type="spline3"))
CASES["s_short"] = ("shiftlines", "short", dict(shift=0.5))
CASES["s_line"] = ("shiftlines", "line", dict(shift=1.25, interp_type="sinc"))

CASES["o_30"] = ("rotate", "real", dict(rotation=30.0))
CASES["o_90"] = ("rotate", "real", dict(rotation=90.0, ncols=0, nlines=0))
CASES["o_spline"] = ("rotate", "real", dict(rotation=-12.5, interpolant="spline3", ncols=0,
                                            nlines=0, boundary="constant", constant=-7.0))
CASES["o_origin"] = ("rotate", "short", dict(rotation=45.0, xin=12.0, yin=9.0, xout=20.0,
                                             yout=15.0, ncols=50, nlines=40))
CASES["i_plain"] = ("imlintran", "real", dict(xrotation=10.0, yrotation=10.0, xmag=0.5,
                                              ymag=0.8))
CASES["i_flip"] = ("imlintran", "real", dict(xrotation=0.0, yrotation=180.0, xmag=1.0,
                                             ymag=1.0, interpolant="nearest"))
CASES["i_skew"] = ("imlintran", "real", dict(xrotation=5.0, yrotation=-8.0, xmag=1.3,
                                             ymag=1.3, interpolant="poly5", ncols=0, nlines=0,
                                             fluxconserve=False))
CASES["i_drizzle"] = ("imlintran", "real", dict(xrotation=20.0, yrotation=20.0, xmag=2.0,
                                                ymag=2.0, interpolant="drizzle", ncols=21,
                                                nlines=15, xin=20.0, yin=16.0, xout=11.0,
                                                yout=8.0))
