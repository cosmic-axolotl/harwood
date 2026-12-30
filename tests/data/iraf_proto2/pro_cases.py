"""The cases of tests/test_proto_iraf.py: name -> (task, parameters), as IRAF takes them. The
file a case writes is out<number>; edit works on a copy of its image, cp<number>."""

CASES: dict[str, tuple[str, dict]] = {}


def case(name: str, task: str, **params) -> None:
    CASES[name] = (task, params)


for image in "rsidun":
    case(f"imcntr-{image}", "imcntr", input=image, x_init=20.0, y_init=18.0)
    case(f"epix-{image}", "epix", image_name=image, xcoord=21, ycoord=19, new_value=-7.6)
    case(f"imscale-{image}", "imscale", input=image, mean=10.0, verbose="yes")
    case(f"imscale-{image}-cut", "imscale", input=image, mean=1.0, lower=90.0, upper=300.0,
         verbose="yes")
    case(f"ringavg-{image}", "ringavg", image=image, xc=20, yc=19)
for k, (x, y, box) in enumerate(((44, 31, 5), (44, 31, 7), (44, 31, 9), (47.5, 27, 9),
                                 (20.6, 18.2, 3), (20, 19, 4), (30, 40, 5), (35.4, 40.5, 11))):
    case(f"imcntr-box{k}", "imcntr", input="r", x_init=float(x), y_init=float(y), cboxsize=box)
case("imcntr-two", "imcntr", input="r,n", x_init=45.0, y_init=30.0, cboxsize=7)
case("imcntr-edge", "imcntr", input="r", x_init=62.0, y_init=5.0, cboxsize=9)
case("imcntr-corner", "imcntr", input="r", x_init=3.0, y_init=44.0, cboxsize=9)
case("imcntr-flat", "imcntr", input="c", x_init=6.0, y_init=5.0)
case("epix-quiet", "epix", image_name="r", xcoord=5, ycoord=6, new_value=3.0, verbose="no")
case("epix-look", "epix", image_name="r", xcoord=5, ycoord=6, new_value=3.0, edit_image="no")
case("epix-box5", "epix", image_name="r", xcoord=20, ycoord=18, new_value=1e5, boxsize=5)
case("epix-box4", "epix", image_name="r", xcoord=20, ycoord=18, new_value=0.0, boxsize=4)
case("epix-box1", "epix", image_name="r", xcoord=20, ycoord=18, new_value=0.0, boxsize=1)
case("epix-corner", "epix", image_name="r", xcoord=1, ycoord=48, new_value=2.25)
case("epix-right", "epix", image_name="r", xcoord=64, ycoord=20, new_value=2.25)
case("epix-chauvenet", "epix", image_name="r", xcoord=20, ycoord=18, new_value=0.0, boxsize=7,
     ksigma=0.0)
case("epix-k1", "epix", image_name="r", xcoord=20, ycoord=18, new_value=0.0, boxsize=7,
     ksigma=1.0)
case("epix-short-big", "epix", image_name="s", xcoord=5, ycoord=5, new_value=40000.0)
case("epix-out", "epix", image_name="r", xcoord=90, ycoord=5, new_value=0.0)
case("imscale-quiet", "imscale", input="r", mean=5.0)
case("imscale-none", "imscale", input="c", mean=1.0, lower=100.0, verbose="yes")
case("imscale-line", "imscale", input="l", mean=1.0, verbose="yes")
for k, more in enumerate(({"r2": 20.0, "dr": 2.0}, {"r1": 3.0}, {"r1": 2.5, "dr": 0.5},
                          {"dr": 3.0}, {"vebars": "yes"}, {"labels": "no"}, {"r2": 4.5},
                          {"r2": 60.0, "dr": 7.0}, {"dr": 0.3, "r2": 3.0})):
    case(f"ringavg-{k}", "ringavg", image="r", xc=20, yc=19, **more)
case("ringavg-frac", "ringavg", image="r", xc=20.31, yc=18.64)
case("ringavg-edge", "ringavg", image="r", xc=62, yc=5, r2=12.0)
case("ringavg-out", "ringavg", image="r", xc=70, yc=5, r2=12.0)
for k, more in enumerate(({"fields": "1"}, {"fields": "3,1"}, {"fields": "1-3"},
                          {"fields": "4-2"}, {"fields": "2", "lines": "2-7"},
                          {"fields": "1", "lines": "1,4-"}, {"fields": "2,2"},
                          {"fields": "1-5x2"}, {"fields": "3", "print_file_names": "yes"},
                          {"fields": "9"}, {"fields": "3", "quit_if_missing": "yes"},
                          {"fields": "a"}, {"fields": "1", "lines": "z"})):
    case(f"fields-{k}", "fields", files="t1.txt", **more)
case("fields-two", "fields", files="t1.txt,t2.txt", fields="2", print_file_names="yes")
case("fields-nonl", "fields", files="t2.txt", fields="2 1")
case("fields-nofile", "fields", files="nofile", fields="1")
case("joinlines-1", "joinlines", list1="t1.txt", list2="t2.txt")
case("joinlines-all", "joinlines", list1="t3.txt", list2="t2.txt", shortest="no")
case("joinlines-three", "joinlines", list1="t3.txt,t2.txt,t1.txt", shortest="no")
case("joinlines-one", "joinlines", list1="t3.txt")
case("joinlines-delim", "joinlines", list1="t3.txt", list2="t2.txt", delim=" | ",
     missing="-", shortest="no")
case("joinlines-long", "joinlines", list1="long.txt", list2="t2.txt")
case("joinlines-cut", "joinlines", list1="long.txt", list2="t2.txt", maxchars=20)
case("joinlines-quiet", "joinlines", list1="long.txt", list2="t2.txt", maxchars=20,
     verbose="no")
case("joinlines-nofile", "joinlines", list1="t3.txt", list2="nofile")
for table in ("tab", "down", "two", "one", "bad"):
    for mode in ("spline", "linear"):
        case(f"interp-{table}-{mode}", "interp", tbl_file=f"{table}.txt", input="xs.txt",
             int_mode=mode)
case("interp-two-files", "interp", tbl_file="tab.txt", input="xs.txt,xs2.txt")
case("interp-none", "interp", tbl_file="none.txt", input="xs.txt")
case("interp-curve", "interp", tbl_file="tab.txt", curve_gen="yes", x1=0.0, x2=11.0, dx=0.7)
case("interp-curve-linear", "interp", tbl_file="tab.txt", curve_gen="yes", x1=1.0, x2=4.0,
     dx=0.5, int_mode="linear")
case("interp-curve-down", "interp", tbl_file="tab.txt", curve_gen="yes", x1=4.0, x2=1.0,
     dx=-0.5)
case("interp-curve-last", "interp", tbl_file="tab.txt", curve_gen="yes", x1=1.0, x2=2.0,
     dx=0.1)
case("interp-curve-loop", "interp", tbl_file="tab.txt", curve_gen="yes", x1=1.0, x2=4.0,
     dx=-0.5)
SED = "!sed "
for k, (command, update) in enumerate((
        (SED + "'s/KPNO/CTIO/' $fname > hfix.tmp; mv hfix.tmp $fname", "yes"),
        (SED + "'/^AIRMASS/d' $fname > hfix.tmp; mv hfix.tmp $fname", "yes"),
        (SED + "'s/KPNO/CTIO/' $fname > hfix.tmp; mv hfix.tmp $fname", "no"),
        ("!echo 'NEWKEY  =                   17 / added' >> $fname", "yes"),
        ("!echo 'lower   =                   17' >> $fname", "yes"),
        ("!echo 'BADEQ   =17' >> $fname", "yes"),
        ("!echo '   SHIFTED =                    5' >> $fname", "yes"),
        ("!echo 'COMMENT a longer note' >> $fname", "yes"),
        ("!echo $image > hfix.name", "yes"))):
    case(f"hfix-{k}", "hfix", images="h1", command=command, update=update)
case("mkglbhdr-three", "mkglbhdr", input="h1,h2,h3")
case("mkglbhdr-two", "mkglbhdr", input="h1,h2")
case("mkglbhdr-ref", "mkglbhdr", input="h1,h2", reference="h3")
case("mkglbhdr-exclude", "mkglbhdr", input="h1,h2", exclude="gain,NIGHT")
case("mkglbhdr-one", "mkglbhdr", input="h2")
for region in ("simple", "circles", "ellipses", "boxes", "polygons", "vectors", "ranges",
               "pies", "annuli", "eannuli", "rannuli", "pannuli", "wrong", "exprs", "mixed",
               "step", "steps", "nine", "blob"):
    case(f"mskregions-{region}", "mskregions", regions=f"{region}.reg", refimages="",
         dims="64,48")
    case(f"mskregions-{region}-number", "mskregions", regions=f"{region}.reg", refimages="r",
         regnumber="number", regval=3)
case("mskregions-depth", "mskregions", regions="simple.reg", refimages="r", depth=1, regval=1)
case("mskregions-depth2", "mskregions", regions="simple.reg", refimages="r", depth=2, regval=6)
case("mskregions-macro", "mskregions", regions="macro.reg", refimages="r", exprdb="macros.db")
case("mskregions-quiet", "mskregions", regions="simple.reg", refimages="r", verbose="no")
case("mskregions-noref", "mskregions", regions="simple.reg", refimages="nofile")
