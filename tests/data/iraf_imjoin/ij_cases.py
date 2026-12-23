"""The cases: (task, its parameters)."""

J = "imjoin"
T = "im3dtran"
ORDERS = [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)]

CASES = {
    "lines1d": (J, dict(input="s1,s2", output="o", join_dimension=1)),
    "types_sr": (J, dict(input="s1,r1", output="o", join_dimension=1)),
    "types_su": (J, dict(input="s1,u1", output="o", join_dimension=1)),
    "types_ui": (J, dict(input="u1,i1", output="o", join_dimension=1)),
    "types_ir": (J, dict(input="i1,r1", output="o", join_dimension=1)),
    "types_id": (J, dict(input="i1,d1", output="o", join_dimension=1)),
    "types_uu": (J, dict(input="u1,u1", output="o", join_dimension=1)),
    "pix_short": (J, dict(input="r1,d1", output="o", join_dimension=1, pixtype="short")),
    "pix_double": (J, dict(input="i1,r1", output="o", join_dimension=1, pixtype="double")),
    "pix_ushort": (J, dict(input="s1,u1", output="o", join_dimension=1, pixtype="ushort")),
    "pix_int": (J, dict(input="r1,s1", output="o", join_dimension=1, pixtype="int")),
    "pix_real": (J, dict(input="i1,u1", output="o", join_dimension=1, pixtype="real")),
    "columns": (J, dict(input="a,b", output="o", join_dimension=1)),
    "lines": (J, dict(input="a,c", output="o", join_dimension=2)),
    "mixed2d": (J, dict(input="as,au,ai,a", output="o", join_dimension=2)),
    "bands": (J, dict(input="cube1,cube2", output="o", join_dimension=3)),
    "cube_x": (J, dict(input="cube1,cube3", output="o", join_dimension=1)),
    "cube_y": (J, dict(input="cube1,cube1", output="o", join_dimension=2)),
    "one": (J, dict(input="a", output="o", join_dimension=1)),
    "section": (J, dict(input="a[2:4,*],b[*,*]", output="o", join_dimension=1)),
    "sections_same": (J, dict(input="cube1[*,*,1],cube1[*,*,3]", output="o",
                              join_dimension=2)),
    "quiet": (J, dict(input="a,b", output="o", join_dimension=1, verbose=False)),
    "bad_size": (J, dict(input="a,c", output="o", join_dimension=1)),
    "bad_dims": (J, dict(input="a,s1", output="o", join_dimension=1)),
    "bad_join": (J, dict(input="a,b", output="o", join_dimension=3)),
    **{f"t_{n}_{''.join(map(str, o))}": (T, dict(input=n, output="o", new_x=o[0],
                                                 new_y=o[1], new_z=o[2]))
       for n in ("tilt", "attr", "sky", "ltm") for o in ORDERS},
    "t_default": (T, dict(input="cube1", output="o")),
    "t_nowcs": (T, dict(input="nowcs", output="o")),
    "t_ushort": (T, dict(input="ushort", output="o")),
    "t_int": (T, dict(input="wide", output="o", new_x=2, new_y=3, new_z=1)),
    "t_short": (T, dict(input="cube2", output="o", len_blk=2)),
    "t_flip": (T, dict(input="tilt[-*,*,*]", output="o")),
    "t_part": (T, dict(input="tilt[2:4,*,1:2]", output="o", new_x=2, new_y=1, new_z=3)),
    "t_two": (T, dict(input="cube1,cube2", output="o,o2", verbose=False)),
    "t_2d": (T, dict(input="a", output="o")),
    "t_repeated": (T, dict(input="cube1", output="o", new_x=1, new_y=1, new_z=2)),
    "t_same_twice": (T, dict(input="cube1", output="o", new_x=3, new_y=2, new_z=3)),
    "t_counts": (T, dict(input="cube1,cube2", output="o")),
}
