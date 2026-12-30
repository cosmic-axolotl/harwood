IRAF's `gratings`: the seven numbers of a spectrograph's grating are tied by two equations,
so any two of them come from the other five. Give what is known and `INDEF` for the rest.

```example
title: The wavelength and the dispersion at the blaze
run: harwood gratings --f 590 --gmm 226 --blaze 4.5 --theta -10.5 --order 1
output: |
    Blaze wavelength = 6706.697 Angstroms
```

```example
title: The angle that brings 5000 Angstroms to the blaze
run: harwood gratings --theta INDEF --wavelength 5000
```

With nothing missing, or one alone, the wavelength and the dispersion are worked out again
from the others; when they are not the ones given, the command says so. `--echelle` takes the
angle of incidence over the blaze, as an echelle has it. The angles are in degrees, the focal
length in mm and the dispersion in Angstroms/mm.

[mkechelle](task:mkechelle) makes a spectrum with these same numbers.
