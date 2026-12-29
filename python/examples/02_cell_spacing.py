"""Measure the ridge spacing of a patch: a synthetic labyrinth here, any HiRISE crop (2D array, metres per pixel) in practice."""

import numpy as np
from brainterrain.cells import bin_patch, measure_wavelength

rng = np.random.default_rng(1)
n, dx, lam = 1024, 0.25, 20.0  # 256 m at 0.25 m/px, 20 m cells
k = np.hypot(*np.meshgrid(np.fft.fftfreq(n, dx), np.fft.fftfreq(n, dx)))
ring = np.exp(-0.5 * ((k - 1 / lam) / (0.12 / lam)) ** 2)
z = np.tanh(2.5 * np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * ring).real / 0.01)

for f in (1, 2, 4):
    r = measure_wavelength(bin_patch(z, f), dx * f)
    print(
        f"{dx * f:.2f} m/px: {r.wavelength_m:.1f} m (significance {r.significance:.0f})"
    )
