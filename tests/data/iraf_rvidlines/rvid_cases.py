"""rvidlines' gabarito cases: each a list of runs, one after another in the same
folder (the second reads what the first wrote), each run (image, parameters,
cursor lines, the lines its prompts read). The galaxy's lines are at 780 km/s:
Halpha at 6579.9, [N II] at 6565.1 and 6600.7, [S II] at 6733.9 and 6748.3; the
star's at -150 km/s: Hbeta at 4858.9, Mg b at 5164.7, 5170.1 and 5181.0."""


def keys(*lines):
    return [line if len(line.split()) >= 4 else f"0 0 1 {line}" for line in lines]


def run(image, params, cursor, answers=()):
    return (image, params, list(cursor), list(answers))


MARKS = keys("6579.9 0 1 m", "6600.7 0 1 m", "6733.9 0 1 m", "6500 0 1 f")
MARKED = ["6562.82 Ha", "6583.57 NII", "6716.44 SII"]
EM = {"ftype": "emission"}
LIST = {"ftype": "emission", "coordlist": "lines.dat"}

CASES = {
    # the three lines marked, a velocity, the heliocentric correction
    "marks": [run("galaxy", EM, MARKS, MARKED)],
    # no DATE-OBS: no heliocentric correction, and the warning
    "nohead": [run("nohead", EM, MARKS, MARKED)],
    # one line marked (the list matches the wrong one, the answer corrects it),
    # the velocity, the list's other lines found at that velocity
    "linelist": [run("galaxy", LIST, keys("6579.9 0 1 m", "6500 0 1 f", "l", "f",
                                          ":features", "q"), ["6562.82"])],
    # the peaks found and matched at the velocity
    "peaks": [run("galaxy", LIST, keys("6579.9 0 1 m", "6500 0 1 f", "y", "f",
                                       ":labels user", "r", "q"), ["6562.82"])],
    # the editing keys, the colon commands, the keys rvidlines refuses
    "edit": [run("galaxy", LIST, keys(
        "6579.9 0 1 m", "6600.7 0 1 m", "6733.9 0 1 m", "6748.3 0 1 m", "6500 0 1 f",
        ":labels both", "r", "6600.7 0 1 c", "a", "c", "6749.5 0 1 t", "6749.5 0 1 u",
        "-", "+", "n", "n", "6600 0 1 .", "6600 0 1 z", "p", "6748 0 1 d", "f",
        "g", "s", "x", "h", ":show", ":features", ":labels", ":ftype", ":fwidth",
        ":fwidth 5", ":match", ":match 4", ":zwidth", ":zwidth 50", ":maxfeatures",
        ":minsep", ":cradius", ":threshold", ":coordlist", ":database", ":image",
        ":nsum", ":bogus", ":read", "6600.7 0 1 z", ":zwidth 80", "i", "q"),
        ["6562.82", "6583.57 [NII] red", "6716.44", "", "6730.82 [SII] b", "2"])],
    # gaussian centres
    "gauss": [run("galaxy", {"ftype": "gemission"}, keys(
        "6579.9 0 1 m", "6600.7 0 1 m", "6733.9 0 1 m", "6500 0 1 f", ":features", "q"),
        MARKED)],
    # two blended lines fitted together, with the background given
    "deblend": [run("blend", EM, keys("6579.9 0 1 b", "6600.7 0 1 m", "q",
                                      "6520 101 1 b", "6650 102 1 b", "6500 0 1 f",
                                      ":features", "q"), ["6562.82 Ha", "6583.57 NII"])],
    # absorption lines, and the list's found at the velocity
    "absorb": [run("star", {"ftype": "absorption", "coordlist": "lines.dat"}, keys(
        "4858.9 0 1 m", "4900 0 1 f", "l", "f", ":features", "q"), ["4861.33"])],
    "gabsorb": [run("star", {"ftype": "gabsorption"}, keys(
        "4858.9 0 1 m", "5181.0 0 1 m", "4900 0 1 f", ":features", "q"),
        ["4861.33 Hb", "5183.60 Mgb"])],
    # a multispec's two apertures, and back: the velocity of the one left stays
    "pair": [run("pair", EM, keys(
        "6579.9 0 1 m", "6600.7 0 1 m", "6500 0 1 f", "k", "6595.7 0 1 m",
        "6616.5 0 1 m", "6750.0 0 1 m", "6500 0 1 f", "j", "6600.7 0 1 .", "o", "q"),
        ["6562.82 Ha", "6583.57", "6562.82 Ha", "6583.57", "6716.44", "2"])],
    # a long slit, three lines summed, and three lines on
    "slit": [run("slit", {"ftype": "emission", "nsum": "3"}, keys(
        "6579.6 0 1 m", "6600.4 0 1 m", "6500 0 1 f", "k", "6581.2 0 1 m",
        "6602.0 0 1 m", "6500 0 1 f", "q"),
        ["6562.82", "6583.57", "6562.82", "6583.57"])],
    # the two questions at the end, answered yes and no
    "ask_yes": [run("galaxy", {"ftype": "emission", "autowrite": "no"}, keys(
        "6579.9 0 1 m", "6600.7 0 1 m", "6500 0 1 f", "q"),
        ["6562.82", "6583.57", "yes", "yes"])],
    "ask_no": [run("galaxy", {"ftype": "emission", "autowrite": "no"}, keys(
        "6579.9 0 1 m", "6600.7 0 1 m", "6500 0 1 f", "q"),
        ["6562.82", "6583.57", "no", "no"])],
    # no log file
    "nolog": [run("galaxy", {"ftype": "emission", "logfile": ""}, MARKS, MARKED)],
    # what was written read back: at the start, with :read and with :add
    "reread": [run("galaxy", EM, MARKS, MARKED),
               run("galaxy", EM, keys("r", "6500 0 1 f", ":read", ":add", ":features",
                                      "6700 0 1 y", ":write", "q"))],
    # a record file not there, a record not there (its section stays), another
    # aperture's record written and read
    "dberrors": [run("galaxy", EM, MARKS, MARKED),
                 run("galaxy", EM, keys(":read star", ":read galaxy 7", "6500 0 1 f",
                                        ":write galaxy 4", ":read galaxy 4", "6500 0 1 f",
                                        ":add galaxy 1", "6500 0 1 f", "q"))],
    # Gaussians not found: m on the noise, b with the background one point
    "gfail": [run("galaxy", {"ftype": "gemission"}, keys(
        "6450 0 1 m", "r", "6302 0 1 m", "6579.9 0 1 b", "q", "6579.9 0 1 b",
        "6579.9 0 1 b", "6579.9 0 1 m", "6600.7 0 1 b", "q", "6560 101 1 b",
        "6560 101 1 b", "6450 0 1 b", "q", "6440 100 1 b", "6460 100 1 b", "q"),
        ["6562.82 Ha", "6583.57 NII"])],
    # the graphs: labels, zoom, pan, the window
    "graphs": [run("galaxy", LIST, keys(
        "6579.9 0 1 m", "6500 0 1 f", "l", ":labels index", "r", ":labels pixel", "r",
        ":labels coord", "r", ":labels user", "r", ":labels both", "6600 0 1 z",
        ":zwidth 40", "n", "-", "p", "w", "6500 50 1 e", "6800 300 1 e", "r", "w",
        "0 0 1 a", "q"), ["6562.82"])],
    # absorption peaks
    "absorb_y": [run("star", {"ftype": "absorption", "coordlist": "lines.dat"}, keys(
        "4858.9 0 1 m", "4900 0 1 f", "y", "4900 0 1 f", "q"), ["4861.33"])],
    # weights from u: none, then two
    "weights": [run("galaxy", EM, keys(
        "6579.9 0 1 m", "6600.7 0 1 m", "6733.9 0 1 m", "6600.7 0 1 .", "u",
        "6500 0 1 f", "6733.9 0 1 .", "u", "6500 0 1 f", ":features", "q"),
        [*MARKED, "", "0", "6716.44 [SII]", "2.5"])],
    # the apertures, and the two questions at the end
    "pair_ask": [run("pair", {"ftype": "emission", "autowrite": "no"}, keys(
        "6579.9 0 1 m", "6500 0 1 f", "k", "6595.7 0 1 m", "6500 0 1 f", "q"),
        ["6562.82 Ha", "6562.82 Ha", "yes", "yes"])],
}
