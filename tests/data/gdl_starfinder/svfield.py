"""A synthetic field whose PSF changes across it, for StarFinder's PSF stacks (svpsf_extract
and starfinder's SV_PAR): Moffat stars that widen and lean from one corner to the other, on a
flat sky with Gaussian noise. The sides do not divide evenly by the grid (3 x 2), so that the
last regions are wider; some stars sit in the last pixel column of a region, where IDL's
bounds leave them out of every region. Made here, so that no one's data is redistributed.
"""

from __future__ import annotations

import numpy as np

NX, NY = 3, 2
SX, SY = 200, 171
PSF_SIZE = 33
SKY = 100.0


def psf_value(dx, dy, x, y):
    """The PSF of a star at (x, y), at offsets from its centre."""
    u, v = x / SX, y / SY
    a, b = 1.7 + 1.0 * u, 1.7 + 0.6 * v
    t = 0.9 * u
    p = (dx * np.cos(t) + dy * np.sin(t)) / a
    q = (-dx * np.sin(t) + dy * np.cos(t)) / b
    return 1.5 / (np.pi * a * b) * (1 + p * p + q * q) ** -2.5


def make():
    rng = np.random.RandomState(2004)
    stars = []
    step_x, step_y = SX // NX, SY // NY
    for i in range(NY):                     # five bright stars in each region
        for j in range(NX):
            for k in range(5):
                stars.append((j * step_x + 11 + 11 * k + rng.uniform(-2, 2),
                              i * step_y + 14 + 27 * (k % 3) + rng.uniform(-3, 3),
                              rng.uniform(6e4, 2e5)))
    for x in (65.3, 65.8, 131.5):           # in the last pixel of a region, x or y
        stars.append((x, rng.uniform(10, SY - 10), rng.uniform(1e4, 3e4)))
    stars.append((100.4, 84.4, 2.5e4))
    for _ in range(60):
        stars.append((rng.uniform(3, SX - 4), rng.uniform(3, SY - 4),
                      min(600.0 * (1 - rng.uniform()) ** (-1 / 0.9), 3e4)))
    for k in range(3):                      # close pairs, for the deblending
        x, y = rng.uniform(15, SX - 15), rng.uniform(15, SY - 15)
        stars += [(x, y, 2.5e4), (x + 1.9 + 0.2 * k, y + 0.6, 1.6e4)]
    yy, xx = np.mgrid[0:SY, 0:SX].astype(float)
    signal = np.full((SY, SX), SKY)
    for x, y, f in stars:
        signal += f * psf_value(xx - x, yy - y, x, y)
    image = signal + rng.normal(0, 1, signal.shape) * np.sqrt(signal / 2 + 25)
    a = np.array(stars, np.float32)
    return {"image": image.astype(np.float32), "x_true": a[:, 0], "y_true": a[:, 1],
            "f_true": a[:, 2]}


def noise_map(image):
    image = np.asarray(image, np.float32)
    return np.sqrt(np.maximum(image, np.float32(0)) / np.float32(2) + np.float32(25))
