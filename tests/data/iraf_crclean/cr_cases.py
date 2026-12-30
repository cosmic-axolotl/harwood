"""The cases: (task, its parameters, IRAF's names). Values are given to harwood as they are."""

ALL = {"crmask": "m", "median": "med", "sigma": "sig", "residual": "res"}
AV = {"crmask": "m", "average": "avg", "sigma": "sig"}
NEB = {"crmask": "m", "residual": "res", "rmedresid": "rmr"}
CCD = {"var0": 40.0, "var1": 0.1}


def _cases() -> dict:
    c = {}
    for image in "absd":
        c[f"med_{image}"] = ("crmedian", {"input": image, "output": "o", **ALL})
        c[f"avg_{image}"] = ("craverage", {"input": image, "output": "o", **AV, "objval": 2})
        c[f"neb_{image}"] = ("crnebula", {"input": image, "output": "o", **NEB, **CCD})
    for name, extra in {
            "ccd": CCD, "var0": {"var0": 36.0}, "var2": {"var2": 0.001},
            "var12": {**CCD, "var2": 4e-4}, "box3": {"ncmed": 3, "nlmed": 3},
            "even": {"ncmed": 4, "nlmed": 2}, "line": {"ncmed": 7, "nlmed": 1},
            "two": {"ncmed": 2, "nlmed": 1}, "limits": {"lsigma": 3.0, "hsigma": 8.0},
            "squares": {"ncsig": 10, "nlsig": 13}, "one": {"ncmed": 1, "nlmed": 1}}.items():
        c[f"med_{name}"] = ("crmedian", {"input": "a", "output": "o", **ALL, **extra})
    c["med_sq"] = ("crmedian", {"input": "sq", "output": "o", **ALL})
    c["med_big"] = ("crmedian", {"input": "big", "output": "", **ALL})
    c["avg_big"] = ("craverage", {"input": "big", "output": "o", **AV})
    c["med_mask"] = ("crmedian", {"input": "a", "output": "", "crmask": "m"})
    for name, extra in {
            "ccd": CCD, "var2": {"var2": 0.001}, "navg3": {"navg": 3, "nrej": 1},
            "rej1": {"navg": 7, "nrej": 1}, "rej2": {"navg": 7, "nrej": 2},
            "rej3": {"navg": 9, "nrej": 3}, "rejcut": {"navg": 7, "nrej": 5},
            "bkg": {"navg": 6, "nbkg": 2}, "nsig": {"nsig": 12},
            "limits": {"lcrsig": 3.0, "hcrsig": 8.0, "lobjsig": 4.0, "hobjsig": 9.0},
            "noobj": {"lobjsig": 1e6, "hobjsig": 1e6}, "nocr": {"crval": 0},
            "grow": {"crgrow": 1.0, "objgrow": 1.5},
            "growboth": {"crgrow": 1.0, "objgrow": 2.0, "crval": 2},
    }.items():
        c[f"avg_{name}"] = ("craverage",
                            {"input": "a", "output": "o", **AV, **CCD, "objval": 2, **extra})
    c["avg_nsig"][1].update(var0=0.0, var1=0.0)
    for name, extra in {"": CCD, "sig": {}, "grow": {**CCD, "crgrow": 1.5, "objgrow": 1.0},
                        "rej": {**CCD, "navg": 7, "nrej": 2}}.items():
        c[f"old{name}"] = ("craverage", {"input": "a", "output": "o", "crmask": "old",
                                         "average": "avg", "sigma": "sig", "crval": 4,
                                         "objval": 6, **extra})
    c["avg_mask"] = ("craverage", {"input": "a", "output": "", "crmask": "m", **CCD})
    for name, extra in {
            "default": {}, "box3": {**CCD, "mbox": 3},
            "ring": {**CCD, "rin": 2.0, "rout": 4.5},
            "disk": {**CCD, "rin": 0.0, "rout": 3.0},
            "sigmas": {**CCD, "sigmed": 5.0, "sigrmed": 1.5},
            "measured": {"var0": 0.0}}.items():
        c[f"neb_{name}"] = ("crnebula", {"input": "a", "output": "o", **NEB, **extra})
    c["neb_out"] = ("crnebula", {"input": "a", "output": "o", "crmask": "", "residual": "",
                                "rmedresid": "", **CCD})
    for name, extra in {
            "1": {}, "15": {"radius": 1.5}, "3": {"radius": 3.0}, "0": {"radius": 0.5},
            "in": {"radius": 2.0, "inval": 1}, "out": {"radius": 2.0, "outval": 9},
            "both": {"radius": 1.5, "inval": 5, "outval": 1},
            "zero": {"radius": 1.5, "inval": 0},
            "erase": {"radius": 1.0, "outval": 0}}.items():
        c[f"grow_{name}"] = ("crgrow", {"input": "grow.pl", "output": "o.pl", **extra})
    c["grow_inplace"] = ("crgrow", {"input": "grow.pl", "output": "grow.pl"})
    c["grow_flat"] = ("crgrow", {"input": "flat.pl", "output": "o.pl", "radius": 1.0})
    c["grow_flat3"] = ("crgrow", {"input": "flat.pl", "output": "o.pl", "radius": 3.0})
    c["grow_line"] = ("crgrow", {"input": "line.pl", "output": "o.pl", "radius": 2.0})
    c["fix"] = ("crfix", {"input": "a", "output": "o", "crmask": "oldmask"})
    c["fix_s"] = ("crfix", {"input": "s", "output": "o", "crmask": "oldmask"})
    c["credit"] = ("credit", {"input": "a", "output": "o", "cursor": "keys.cur"})
    c["comb"] = ("crcombine", {"input": "e1,e2,e3,e4", "output": "o", "gain": "2.",
                               "rdnoise": "8."})
    c["comb_med"] = ("crcombine", {"input": "e1,e2,e3", "output": "o", "gain": "gain",
                                   "rdnoise": "rdnoise", "combine": "median", "hsigma": 4.0})
    return c


CASES = _cases()
KEYS = "20 15 1 b\n40.5 31 1 b\n33 44 1 b\n10 50 1 q\n"
#: The cases whose images are kept whole; of the others, a hash of each.
WHOLE = {"med_a", "avg_a", "neb_a", "med_s", "avg_s", "neb_s", "med_d", "avg_d", "neb_d",
         "old", "fix", "fix_s", "credit", "comb", "comb_med"}
