"""Compare a synthetic disturbance with a clean baseline; no field data."""
from powernoise import synthesize, noise_sigma, residual_detector, detection_probability

fs = 10000
settings = dict(fs=fs, duration=.02, f0=50, snr_db=None)
_, base, _ = synthesize(**settings)
_, _, event = synthesize(**settings, transient=(.008, .2, 600, 120))
_, _, noisy = synthesize(fs=fs, duration=.02, f0=50, snr_db=20,
                         transient=(.008, .2, 600, 120), seed=7)
sigma = noise_sigma(20)
print("Theoretical probability of detection:",
      detection_probability(event-base, fs, sigma))
print("Single simulated observation:", residual_detector(noisy, fs, sigma))
