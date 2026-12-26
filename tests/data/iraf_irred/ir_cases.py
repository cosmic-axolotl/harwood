"""The sessions of the irred gabarito: name: (task, its parameters, by IRAF's names)."""

SIX = "n1,n2,n3,n4,n5,n6"
LIN = dict(coeff1=1.01, coeff2=-0.13, coeff3=0.21)
MOS = dict(input=SIX, output="o", nxsub=3, nysub=2)


def _mosaic(**more):
    return ("irmosaic", dict(input=SIX, output="o", database="o.db", nxsub=3, nysub=2)
            | more)


CASES = {
    "lin_none": ("irlincor", dict(input="n1", output="o")),
    "lin_s": ("irlincor", dict(input="n1", output="o", **LIN)),
    "lin_r": ("irlincor", dict(input="r", output="o", **LIN)),
    "lin_d": ("irlincor", dict(input="d", output="o", **LIN)),
    "lin_i": ("irlincor", dict(input="i", output="o", **LIN)),
    "lin_u": ("irlincor", dict(input="u", output="o", **LIN)),
    "lin_cube": ("irlincor", dict(input="cube", output="o", **LIN)),
    "lin_spec": ("irlincor", dict(input="spec", output="o", **LIN)),
    "lin_sec": ("irlincor", dict(input="n1", output="o", section="[5:20,3:9]", **LIN)),
    "lin_sec_r": ("irlincor", dict(input="r", output="o", section="[*,10:24:2]", **LIN)),
    "lin_two": ("irlincor", dict(input="n1,r", output="o,o2", **LIN)),
    "lin_place": ("irlincor", dict(input="n1", output="n1", **LIN)),
    "lin_count": ("irlincor", dict(input="n1,n2", output="o", **LIN)),

    "bs_num": ("bscale", dict(input="n1", output="o", bzero="100", bscale="2.5")),
    "bs_mean": ("bscale", dict(input="n1", output="o", bzero="mean", bscale="1")),
    "bs_median": ("bscale", dict(input="n1", output="o", bzero="0", bscale="median")),
    "bs_mode": ("bscale", dict(input="r", output="o", bzero="0", bscale="mode", step=1)),
    "bs_step10": ("bscale", dict(input="r", output="o", bzero="mode", bscale="mean")),
    "bs_step3": ("bscale", dict(input="r", output="o", bzero="mode", bscale="mean", step=3)),
    "bs_sec": ("bscale", dict(input="r", output="o", bzero="median", bscale="mean",
                              section="[4:22,3:20:2]")),
    "bs_star": ("bscale", dict(input="r", output="o", bzero="median", bscale="mode",
                               section="[*,*]")),
    "bs_limits": ("bscale", dict(input="n2", output="o", bzero="mean", bscale="mode",
                                 lower=2900.0, upper=3300.0, step=1)),
    "bs_d": ("bscale", dict(input="d", output="o", bzero="mean", bscale="3", step=1)),
    "bs_i": ("bscale", dict(input="i", output="o", bzero="mean", bscale="3", step=1)),
    "bs_u": ("bscale", dict(input="u", output="o", bzero="1000", bscale="1.7", step=1)),
    "bs_spec": ("bscale", dict(input="spec", output="o", bzero="mode", bscale="mean")),
    "bs_cube": ("bscale", dict(input="cube", output="o", bzero="mean", bscale="median",
                               step=2)),
    "bs_place": ("bscale", dict(input="r", output="r", bzero="0", bscale="mode")),
    "bs_quiet": ("bscale", dict(input="r", output="o", bzero="0", bscale="mode",
                                verbose=False)),
    "bs_two": ("bscale", dict(input="r,n1", output="o,o2", bzero="mean", bscale="mode",
                              step=2)),
    "bs_bad": ("bscale", dict(input="r", output="o", bzero="nothing", bscale="1")),

    "tr_s": ("imtranspose", dict(input="n1", output="o")),
    "tr_r": ("imtranspose", dict(input="r", output="o")),
    "tr_u": ("imtranspose", dict(input="u", output="o")),
    "tr_tilt": ("imtranspose", dict(input="tilt", output="o")),
    "tr_sec": ("imtranspose", dict(input="tilt[*,-*]", output="o")),
    "tr_place": ("imtranspose", dict(input="tilt", output="tilt")),
    "tr_blk": ("imtranspose", dict(input="tilt", output="o", len_blk=7)),
    "tr_plane": ("imtranspose", dict(input="cube[*,*,2]", output="o")),
    "tr_cube": ("imtranspose", dict(input="cube", output="o")),
    "tr_spec": ("imtranspose", dict(input="spec", output="o")),

    "fl_s": ("flatten", dict(images="n1", flatfield="flat", keeplog=True, logfile="log")),
    "fl_min": ("flatten", dict(images="n1,r", flatfield="flat", minflat=0.05, keeplog=True,
                               logfile="log")),
    "fl_quiet": ("flatten", dict(images="r", flatfield="flat", keeplog=False)),
    "fl_d": ("flatten", dict(images="d", flatfield="flat", keeplog=False)),
    "fl_short": ("flatten", dict(images="n1", flatfield="n2", pixtype="short",
                                 keeplog=False)),

    "mo_def": _mosaic(),
    "mo_lr": _mosaic(corner="lr", oval=-1.0),
    "mo_ul_col": _mosaic(corner="ul", direction="column", raster=True),
    "mo_med": _mosaic(median_section="[5:25,3:20]", subtract=True),
    "mo_medonly": _mosaic(median_section="[*,*]"),
    "mo_trim": _mosaic(trim_section="[3:28,-*]"),
    "mo_null": _mosaic(input="n1,n2,n3,n4", null_input="2,6", oval=-5.0),
    "mo_null_med": _mosaic(input="n1,n2,n3", null_input="2,4-5", oval=-5.0,
                           median_section="[*,*]", subtract=True),
    "mo_over": _mosaic(nxoverlap=4, nyoverlap=3),
    "mo_over_ur": _mosaic(nxoverlap=4, nyoverlap=3, corner="ur", raster=True),
    "mo_gap": _mosaic(nxoverlap=-3, nyoverlap=0, oval=9.0),
    "mo_big": _mosaic(nimcols=100, nimrows=60, oval=9.0),
    "mo_small": _mosaic(nimcols=10, nimrows=10),
    "mo_short": _mosaic(opixtype="s", subtract=True, median_section="[1:10,1:10]"),
    "mo_quiet": _mosaic(verbose=False),
    "mo_count": _mosaic(nxsub=4),
    "mo_one": _mosaic(input="r", nxsub=1, nysub=1),

    "ms_def": ("mosproc", dict(MOS)),
    "ms_asis": ("mosproc", dict(MOS)),
    "ms_excl": ("mosproc", MOS | dict(exclude="2,4-5")),
    "ms_excl_all_but": ("mosproc", MOS | dict(exclude="1-3")),
    "ms_sky": ("mosproc", MOS | dict(sky="sky")),
    "ms_sky_flat": ("mosproc", MOS | dict(sky="sky", flat="flat")),
    "ms_flat": ("mosproc", MOS | dict(flat="flat", corner="ul", raster=True, oval=0.0)),
    "ms_noflat": ("mosproc", MOS | dict(flatten=False)),
    "ms_nosky": ("mosproc", MOS | dict(skysubtract=False)),
    "ms_nosky_flat": ("mosproc", MOS | dict(skysubtract=False, flat="flat")),
    "ms_turn": ("mosproc", MOS | dict(transpose=True)),
    "ms_med": ("mosproc", MOS | dict(median_section="[3:20,3:20]", subtract=True)),
    "ms_trim": ("mosproc", MOS | dict(trim_section="[2:29,-*]", direction="column")),
    "ms_keep": ("mosproc", MOS | dict(delete=False)),
    "ms_noexp": ("mosproc", MOS | dict(expname="NONE")),
}
for corner in ("ll", "lr", "ul", "ur"):
    for direction in ("row", "column"):
        for raster in (False, True):
            CASES[f"in_{corner}_{direction}_{'raster' if raster else 'back'}"] = _mosaic(
                input="n1,n2,n3,n4,n5,n6,n1,n2,n3,n4,n5,n6", nxsub=3, nysub=4,
                corner=corner, direction=direction, raster=raster,
                trim_section="[1:4,1:3]")
