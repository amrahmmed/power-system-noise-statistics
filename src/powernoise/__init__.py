"""Tools for reproducible power-system signal experiments."""
from .core import (
    ar1, synthesize, noise_sigma, fit_harmonics, rms, mse,
    residual_detector, detection_probability, amplitude_error_probability,
)

__all__ = [
    "ar1", "synthesize", "noise_sigma", "fit_harmonics", "rms", "mse",
    "residual_detector", "detection_probability", "amplitude_error_probability",
]
