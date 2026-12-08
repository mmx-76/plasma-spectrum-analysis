"""Pixel -> wavelength calibration of the spectrometer.

The authors fitted a cubic polynomial through seven Ar I / O I lines (615-966 nm)
on the 4096-pixel detector; ``spectra.npy`` holds detector pixels 44-3115. Outside
615-966 nm the cubic is an extrapolation, which ``lines.py`` checks (and refines)
using many more identified lines.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import Polynomial

from .config import CALIBRATION_POINTS, DETECTOR_OFFSET, DETECTOR_PIXELS, N_PIXELS


def fit_calibration(detector_pixels, wavelengths, degree: int = 3) -> Polynomial:
    return Polynomial.fit(np.asarray(detector_pixels, float), np.asarray(wavelengths, float), degree,
                          domain=[0, DETECTOR_PIXELS - 1], window=[0, DETECTOR_PIXELS - 1])


def authors_calibration() -> Polynomial:
    pix = [p for p, _, _ in CALIBRATION_POINTS]
    wl = [w for _, w, _ in CALIBRATION_POINTS]
    return fit_calibration(pix, wl, 3)


def pixel_wavelengths(poly: Polynomial | None = None) -> np.ndarray:
    """Wavelength (nm) of each of the 3072 stored pixels."""
    poly = poly or authors_calibration()
    return poly(np.arange(DETECTOR_OFFSET, DETECTOR_OFFSET + N_PIXELS, dtype=float))


def wavelength_to_pixel(wl: float, wavelengths: np.ndarray) -> float:
    """Fractional stored-pixel index for a wavelength (the axis increases monotonically)."""
    return float(np.interp(wl, wavelengths, np.arange(len(wavelengths))))
