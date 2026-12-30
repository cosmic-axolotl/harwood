"""The sessions: name -> parameters by their names in IRAF. `input` lists the images each
is run on, one after another; FILES are the texts they read."""

FILES = {
    "lines.txt": "4100 -0.5\n4200.5 -0.8 gaussian 15\n4300 0.7 lorentzian 8\n"
                 "4400 -0.4 voigt 10 6\n4500 -0.3 gaussian 12 9\n4600\n# a remark\n"
                 "4700 0.5 lorentzian\n4800 -0.6 voigt 9\n",
    "elines.txt": "5007.5 4.0 0.4\n4960 -0.5\n5030\n# a remark\n4990.2 2.5 0.2\n",
    "cards.txt": "OBSERVER= 'someone'           / who\n  EXPTIME =                  30.\n"
                 "lower   = 3\nBAD=4\nCOMMENT remark of the file\nTOOLONGKEY= 5\n"
                 "AIRMASS =                1.25 / air\nNOSPACE =7\nHISTORY  done before\n",
    "models.txt": "one 1 gauss 5 0 20 0.02\none 0.5 slit 12 0.01 45 -0.03\n# a remark\n"
                  "two 2 gaussian 3 0 58 0\n",
    "density.txt": "0 1\n20 0.9\n50 0.6\n90 0.3\n140 0.1\n200 0.05\n",
    "lum.txt": "8 0.1\n10 0.2\n12 0.5\n14 1.0\n16 1.4\n18 1.7\n",
}
SMALL = dict(ncols=128)

MK1DSPEC = {
    "plain": dict(ncols=100),
    "random": dict(SMALL, nlines=30),
    "random_out": dict(SMALL, nlines=12, lines="made.txt", seed=7, peak=0.8, gfwhm=60),
    "lorentz": dict(SMALL, nlines=8, profile="lorentzian", lfwhm=50, seed=3),
    "voigt": dict(SMALL, nlines=8, profile="voigt", lfwhm=30, gfwhm=40, seed=4),
    "voigt_out": dict(SMALL, nlines=3, profile="voigt", lines="made.txt"),
    "list": dict(SMALL, lines="lines.txt", wstart=4000, wend=5000),
    "list_voigt": dict(SMALL, lines="lines.txt", wstart=4000, wend=5000, profile="voigt",
                       lfwhm=5, gfwhm=11),
    "redshift": dict(SMALL, lines="lines.txt", wstart=4000, wend=5000, rv=3000),
    "z": dict(SMALL, nlines=20, rv=0.05, z=True),
    "flat": dict(SMALL, temperature=0, slope=2.5, continuum=100),
    "fnu": dict(SMALL, temperature=9000, fnu=True, slope=-0.1),
    "emission": dict(SMALL, temperature=0, continuum=0, lines="lines.txt", wstart=4000,
                     wend=5000, peak=50),
    "backwards": dict(SMALL, wstart=5000, wend=4000, lines="lines.txt"),
    "ap3": dict(SMALL, naps=4, ap=3, nlines=5),
    "added": dict(input="old1", nlines=10, wstart=1, wend=2, continuum=50),
    "added_ap2": dict(input="old2", ap=2, lines="lines.txt"),
    "copy": dict(input="old1", output="new", nlines=4, seed=9),
    "header": dict(SMALL, header="cards.txt", title="a title", comments=False),
    "sub3": dict(SMALL, nlines=30, nxsub=3, dynrange=100.0),
}
MK2DSPEC = {
    "new": dict(ncols=64, nlines=80, models="models.txt", title="two"),
    "short": dict(ncols=30, nlines=130, models="models.txt", comments=False),
    "added": dict(input="old3", models="models.txt"),
    "copy": dict(input="old3", output="new", models="models.txt"),
}
EC = dict(ncols=100, nlines=128, norders=9)
LINEAR = dict(gmm=None, blaze=None, theta=None)
MKECHELLE = {
    "extracted": dict(EC, profile="extracted"),
    "extracted_lines": dict(EC, profile="extracted", nrandom=60, sigma=0.6, seed=5),
    "gaussian": dict(EC, nrandom=30),
    "slit": dict(EC, profile="slit", width=12, scattered=25.0),
    "wide": dict(ncols=300, nlines=100, norders=40, width=3, scattered=5.0),
    "list_lines": dict(EC, profile="extracted", lines="elines.txt", temperature=0,
                       continuum=20),
    "made_lines": dict(EC, lines="made.txt", nrandom=9, peak=3.0, seed=11),
    "linear": dict(EC, profile="extracted", nrandom=20, **LINEAR),
    "linear_2d": dict(EC, scattered=8.0, **LINEAR),
    "linear_both": dict(EC, **LINEAR, cgmm=None, cblaze=None, ctheta=None),
    "prism": dict(EC, corder=0, scattered=6.0, nrandom=10),
    "prism_extracted": dict(EC, corder=0, profile="extracted"),
    "centred": dict(EC, xc=30.0, yc=90.0, order=90),
    "redshift": dict(EC, profile="extracted", lines="elines.txt", rv=500),
    "z": dict(EC, profile="extracted", lines="elines.txt", rv=0.002, z=True),
    "pixels": dict(EC, pixsize=None, f=21852.0, cf=21852.0, dispersion=0.0705,
                   cdispersion=1.89),
    "added": dict(EC, input="ec2d", nrandom=10, continuum=30),
    "added_extracted": dict(EC, input="ec1d", profile="extracted", continuum=50),
}
#: Only the grating's list.
GRATINGS = {
    "all": {}, "f": dict(f=None), "gmm": dict(gmm=None), "blaze": dict(blaze=None),
    "theta": dict(theta=None), "order": dict(order=None), "w": dict(wavelength=None),
    "d": dict(dispersion=None), "fg": dict(f=None, gmm=None), "fb": dict(f=None, blaze=None),
    "ft": dict(f=None, theta=None), "fm": dict(f=None, order=None),
    "fw": dict(f=None, wavelength=None), "gb": dict(gmm=None, blaze=None),
    "gt": dict(gmm=None, theta=None), "gw": dict(gmm=None, wavelength=None),
    "gd": dict(gmm=None, dispersion=None), "bt": dict(blaze=None, theta=None),
    "bm": dict(blaze=None, order=None), "bw": dict(blaze=None, wavelength=None),
    "bd": dict(blaze=None, dispersion=None), "tm": dict(theta=None, order=None),
    "tw": dict(theta=None, wavelength=None), "td": dict(theta=None, dispersion=None),
    "mw": dict(order=None, wavelength=None), "md": dict(order=None, dispersion=None),
    "wd": dict(wavelength=None, dispersion=None), "three": dict(LINEAR),
    "prism": dict(corder=0), "nopix": dict(pixsize=None), "cross": dict(ctheta=None),
    "big_theta": dict(theta=366.0), "impossible": dict(theta=None, gmm=300.0),
}
MKHEADER = {
    "append": dict(input="old1", headers="cards.txt"),
    "replace": dict(input="old1", headers="cards.txt", append=False, verbose=True),
    "image": dict(input="old1", headers="old3", verbose=True),
    "image_replace": dict(input="old1", headers="old3", append=False),
    "two": dict(input="old1,old2", headers="cards.txt", verbose=True),
}
N = dict(ngals=30)
GALLIST = {
    "default": N,
    "schecter": dict(N, luminosity="schecter", spatial="hubble"),
    "uniform": dict(N, luminosity="uniform", minmag=12.0, maxmag=18.0),
    "sfile": dict(N, spatial="file", sfile="density.txt", luminosity="file", lfile="lum.txt",
                  minmag=8.0, maxmag=18.0),
    "mix": dict(N, egalmix=0.9, ar=0.6, eradius=12.0, sradius=0.5, absorption=0.4, z=0.2,
                sseed=5, lseed=9),
    "same_seed": dict(N, sseed=4, lseed=4, egalmix=0.0),
}
EXAMPLES = ("galcluster globular galfield starfield henear henear1d heneardc ecarc ecarcdc "
            "spectrum echelle ecarc2d ecobj2d lsarc lsobj lsgal longslit multifiber").split()
