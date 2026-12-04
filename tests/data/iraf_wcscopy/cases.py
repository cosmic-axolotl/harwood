# tag: (target, reference)
CASES = {
    "c_tan_plain": ("tplain", "rtan"),
    "c_tan_tan": ("ttan", "rtan"),
    "c_delt_plain": ("tplain", "rdelt"),
    "c_delt_tan": ("ttan", "rdelt"),
    "c_lin_plain": ("tplain", "rlin"),
    "c_none_tan": ("ttan", "rnone"),
    "c_none_plain": ("tplain", "rnone"),
}
CASES.update({
    "c_rot_tan": ("ttan", "rrot"),
    "c_wave_many": ("tmany", "rwave"),
    "c_long_tan": ("ttan", "rlong"),
    "c_glon_plain": ("tplain", "rglon"),
    "c_tan_many": ("tmany", "rtan"),
    "c_none_many": ("tmany", "rnone"),
})
