"""The tables of the sptime cases: a made-up spectrograph, its sky and a source."""

import math
import sys
from pathlib import Path


def _curve(low, high, step, value, form="{:.0f} {:.4f}"):
    return "".join(form.format(w, value(w)) + "\n" for w in range(low, high + 1, step))


def _bump(centre, wide, top):
    return lambda w: top * math.exp(-((w - centre) / wide) ** 2)


FILES = {
    "spec.dat": """# A made-up spectrograph.
# title = "Bench spectrograph"
# description = "Two mirrors and a grating"
# description = "Nothing else"
# area = 11.4
# scale = 8.5 arcsec/mm
# telescope = tel.dat
# teltitle = "Four metre"
# inoutangle = 46
# collimator = 0.85
# colfl = 0.8
# camera = cam.dat
# camfl = 0.23
# detector = ccd.dat
# extinction = ext.dat
# disperser = g600.dat
# vignetting = vig.dat
# apmagdisp = 0.95
""",
    "tel.dat": '# title = "Not this one"\n'
               + _curve(3000, 11000, 500, lambda w: 0.7 + w / 1e5),
    "cam.dat": '# title = "Fast camera"\n# resolution = 0.05 mm\n# tablescale = 0.01\n'
               + _curve(3000, 11000, 1000, _bump(7000, 6000, 92.0)),
    "ccd.dat": '# title = "A CCD"\n# ndisp = 2000\n# pixsize = 0.024\n# gain = 2.3\n'
               "# rdnoise = 4.5\n# dark = 0.0005\n# saturation = 150000\n# dnmax = 60000\n"
               + _curve(3000, 11000, 250, _bump(6500, 3000, 0.9)),
    "ext.dat": '# title = "Site extinction"\n'
               + _curve(3000, 11000, 200, lambda w: 0.08 + 0.45 * (3400 / w) ** 4),
    "sky.dat": '# title = "Dark sky"\n'
               + _curve(3000, 11000, 100, lambda w: 2e-17 * (1 + 0.6 * math.sin(w / 70.0)),
                        "{:.0f} {:.4e}"),
    "moon.dat": "".join(f"{w} {p} {2e-17 * (1 + p * p / 30 * 5000 / w):.4e}\n"
                        for p in (0, 3, 7, 10, 14) for w in range(3000, 11001, 500)),
    "star.dat": '# title = "A star"\n'
                + _curve(3000, 11000, 100,
                         lambda w: 3e-15 * (1.2 + math.cos(w / 200.0)) * 5000 / w,
                         "{:.0f} {:.4e}"),
    "g600.dat": '# title = "600 lines"\n# type = grating\n# gmm = 600\n# blaze = 13.5\n'
                "# eff = 0.75\n",
    "g316.dat": '# type = grating\n# gmm = 316\n# blaze = 7\n# eff1 = curve.dat\n'
                "# eff2 = 0.4\n",
    "curve.dat": _curve(4500, 9000, 500, _bump(7000, 3000, 0.8)),
    "first.dat": "# type = grating\n# wavelength = 6000\n# dispersion = 90\n"
                 + _curve(4000, 8000, 400, _bump(6000, 3000, 0.7)),
    "echelle.dat": '# title = "Echelle"\n# type = grating\n# gmm = 79\n# blaze = 63\n'
                   "# eff = 0.65\n",
    "cross.dat": '# title = "Cross"\n# type = grating\n# gmm = 300\n# blaze = 4.3\n'
                 '# eff = 0.7\n',
    "grism.dat": '# title = "Grism"\n# type = grism\n# gmm = 400\n# blaze = 22\n'
                 "# index1 = 1.52\n# index2 = 1.54\n# eff = 0.8\n",
    "fiber.dat": '# title = "Fibres"\n# diameter = 0.25\n'
                 + _curve(3000, 11000, 1000, lambda w: 0.5 + w / 3e4),
    "gg.dat": '# title = "GG495"\n# block = yes\n4700 0.0\n4900 0.4\n5000 0.8\n5200 0.91\n'
              "12000 0.91\n",
    "red.dat": "4700 0.0\n4900 0.4\n5000 0.8\n5200 0.91\n12000 0.91\n",
    "vig.dat": "-30 0.7\n-20 0.95\n0 1.0\n20 0.95\n30 0.7\n",
    "sens.dat": '# title = "Standard star"\n'
                + _curve(4800, 7200, 200, lambda w: 38 - ((w - 6000) / 1500) ** 2),
    "emis.dat": _curve(3000, 25000, 1000, lambda w: 0.1 + w / 1e6),
    "ir.dat": '# title = "Infrared"\n# disptype = generic\n# wavelength = 22000\n'
              "# dispersion = 250\n# area = 11\n# scale = 7.2\n# pixsize = 0.027\n"
              "# ndisp = 1024\n# rdnoise = 25\n# dark = 0.1\n# gain = 4\n# colfl = 1.2\n"
              "# camfl = 0.4\n",
}


def write(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "more").mkdir(exist_ok=True)
    for name, text in FILES.items():
        (folder / name).write_text(text, encoding="utf-8")
    (folder / "more" / "deep.dat").write_text(
        '# title = "In another directory"\n3000 0.5\n11000 0.6\n', encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
