IRAF's `skyxymatch`, ported: [wcsxymatch](task:wcsxymatch) for skies in
different celestial systems. Each grid point goes from the reference's
pixels to its sky, is transformed (FK4 with or without E-terms, FK5, ICRS,
apparent place, ecliptic, galactic, supergalactic, with their equinoxes and
epochs) into the input's system, and comes back through the input's WCS.

```console
$ harwood skyxymatch igal.fits rfk5.fits --output igal.match --nx 4 --ny 4
Reference image: rfk5.fits  Input image: igal.fits
    Coords: grid Wcs: logical
Refsystem: rfk5.fits logical  Projection: TAN  Ra/Dec axes: 1/2
    Coordinates: equatorial FK5 Equinox: J2000.000
    Epoch: J2000.00000000 MJD: 51544.50000
Insystem: igal.fits logical  Projection: TAN  Glong/Glat axes: 1/2
    Coordinates: galactic
    MJD: 33281.92346  Epoch: J1949.99979044 B1950.00000000
```

The systems are read from the headers as IRAF reads them: EQUINOX, else
EPOCH; RADECSYS (FK4 before 1984, FK5 after); the epoch from MJD-WCS,
MJD-OBS or DATE-OBS. The transformations are SLALIB's, bit for bit with the
library IRAF links (core.slalib). An apparent or ecliptic system with no
epoch cannot be placed, and IRAF's message says so.
