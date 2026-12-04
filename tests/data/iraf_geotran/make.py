import numpy as np
from astropy.io import fits
rng = np.random.default_rng(7)
ny, nx = 100, 120
y, x = np.mgrid[1:ny + 1, 1:nx + 1].astype(float)
img = 200 + 0.8 * x + 0.5 * y
for _ in range(40):
    x0, y0 = rng.uniform(3, nx - 3), rng.uniform(3, ny - 3)
    f, s = rng.uniform(500, 8000), rng.uniform(1.0, 2.2)
    img += f * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s * s))
img += rng.normal(0, 5, img.shape)
fits.PrimaryHDU(img.astype(np.float32)).writeto("img.fits", overwrite=True)
fits.PrimaryHDU(np.round(img).astype(np.int16)).writeto("simg.fits", overwrite=True)
# a WCS on one copy, to see what geotran does with it
h = fits.Header()
h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
h["CRVAL1"], h["CRVAL2"] = 250.4, 36.5
h["CRPIX1"], h["CRPIX2"] = 60.0, 50.0
h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -1e-4, 1e-5, 1.2e-5, 1e-4
fits.PrimaryHDU(img.astype(np.float32), h).writeto("wimg.fits", overwrite=True)
# coordinate lists: reference -> input
g = rng.uniform([2, 2], [nx - 1, ny - 1], size=(40, 2))
xr, yr = g[:, 0], g[:, 1]
th = np.radians(3.0)
def lin(xr, yr):
    return (2.3 + 1.02 * (np.cos(th) * xr - np.sin(th) * yr),
            -1.7 + 0.99 * (np.sin(th) * xr + np.cos(th) * yr))
xi, yi = lin(xr, yr)
np.savetxt("lin.xy", np.column_stack([xr, yr, xi, yi]), fmt="%9.3f")
xi2 = xi + 4e-4 * (xr - 60) ** 2 - 2e-4 * (xr - 60) * (yr - 50)
yi2 = yi + 3e-4 * (yr - 50) ** 2 + 1e-4 * (xr - 60) ** 2
np.savetxt("dist.xy", np.column_stack([xr, yr, xi2, yi2]), fmt="%9.3f")
