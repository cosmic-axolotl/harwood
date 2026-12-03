"""The synthetic stellar field the StarFinder gabarito runs on, made here so that no one's
data is redistributed: stars with a Moffat PSF (and a faint wide halo), close pairs for the
deblending, a few stars saturated for repair_saturated, a sloping and rippled background and
Gaussian noise. numpy's RandomState, whose stream is frozen; the arrays built are kept in the
npz anyway, so the tests never depend on making them again.
"""

from __future__ import annotations

import numpy as np

SIZE = 192
PSF_SIZE = 65
FWHM = 3.5
BETA = 2.5
UPPER = 60000.0          #: the saturation level


def psf_value(dx, dy):
    """The PSF at offsets from its centre, its integral 1 over the plane (nearly)."""
    alpha = FWHM / (2 * np.sqrt(2 ** (1 / BETA) - 1))
    r2 = dx * dx + dy * dy
    moffat = (BETA - 1) / (np.pi * alpha ** 2) * (1 + r2 / alpha ** 2) ** (-BETA)
    sigma = 4 * FWHM / 2.3548
    halo = np.exp(-r2 / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    return 0.97 * moffat + 0.03 * halo


def psf_image():
    c = PSF_SIZE // 2
    yy, xx = np.mgrid[0:PSF_SIZE, 0:PSF_SIZE].astype(float)
    p = psf_value(xx - c, yy - c)
    return (p / p.sum()).astype(np.float32)


def stars(rng):
    """x, y, flux: the field's stars, the four PSF stars first (the two brightest
    saturate)."""
    psf_stars = [(45.3, 52.6, 2.0e6), (140.7, 45.2, 1.8e6), (52.1, 140.4, 5.0e5),
                 (150.5, 146.8, 4.0e5)]
    n = 200
    x = rng.uniform(4, SIZE - 5, n)
    y = rng.uniform(4, SIZE - 5, n)
    f = 300.0 * (1 - rng.uniform(0, 1, n)) ** (-1 / 0.8)
    f = np.minimum(f, 1.5e5)
    pairs = []
    for k in range(10):
        x0, y0 = rng.uniform(15, SIZE - 16, 2)
        sep = 1.6 + 0.12 * k
        ang = rng.uniform(0, np.pi)
        f0 = rng.uniform(3e3, 3e4)
        pairs.append((x0, y0, f0))
        pairs.append((x0 + sep * np.cos(ang), y0 + sep * np.sin(ang),
                      f0 * rng.uniform(0.3, 1.0)))
    all_ = psf_stars + pairs + list(zip(x, y, f, strict=True))
    a = np.array(all_)
    return a[:, 0], a[:, 1], a[:, 2]


def noise_map(image):
    """The noise of each pixel, from the image (gain 2, read noise 8), in float: kept out
    of the npz, made again by the tests."""
    image = np.asarray(image, np.float32)
    return np.sqrt(np.maximum(image, np.float32(0)) / np.float32(2) + np.float32(64))


def make():
    rng = np.random.RandomState(1992)
    x, y, f = stars(rng)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    sky = 150.0 + 30.0 * xx / SIZE + 12.0 * np.sin(yy / 37.0)
    signal = np.zeros((SIZE, SIZE))
    h = 24
    for xs, ys, fs in zip(x, y, f, strict=True):
        lx, ux = max(int(xs) - h, 0), min(int(xs) + h, SIZE - 1)
        ly, uy = max(int(ys) - h, 0), min(int(ys) + h, SIZE - 1)
        sub_y, sub_x = np.mgrid[ly:uy + 1, lx:ux + 1].astype(float)
        signal[ly:uy + 1, lx:ux + 1] += fs * psf_value(sub_x - xs, sub_y - ys)
    gain, ron = 2.0, 8.0
    variance = (signal + sky) / gain + ron ** 2
    image = signal + sky + rng.normal(0, 1, (SIZE, SIZE)) * np.sqrt(variance)
    image = np.minimum(image, UPPER).astype(np.float32)
    return {"image": image, "noise": noise_map(image), "psf": psf_image(),
            "x_true": x.astype(np.float32), "y_true": y.astype(np.float32),
            "f_true": f.astype(np.float32)}
