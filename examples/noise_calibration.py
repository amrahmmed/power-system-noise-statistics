"""Compare white-noise and known-AR(1) detector calibration as CSV."""
import csv
import sys

import numpy as np

from powernoise import ar1, detection_probability, residual_detector, synthesize
from powernoise.benchmark import wilson_interval


def main():
    fs, f0, sigma, rho = 12000, 60, 0.10, 0.85
    alpha, trials = 0.05, 5000
    settings = dict(fs=fs, f0=f0, duration=1 / f0, snr_db=None,
                    harmonics={5: (0.05, 0.4), 7: (0.03, -0.8)})
    _, _, baseline = synthesize(**settings)
    _, _, event = synthesize(**settings, transient=(0.4 / f0, 0.35, 600, 120))
    rng = np.random.default_rng(20261130)
    noise = [ar1(len(baseline), rho, sigma, seed=rng) for _ in range(trials)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "trials", "alpha", "false_alarm", "ci_low", "ci_high",
                     "detected_event", "power_under_assumed_noise"])
    for label, assumed_rho in (("white", 0.0), ("known AR(1)", rho)):
        detector = dict(fs=fs, f0=f0, sigma=sigma, alpha=alpha, fit_dc=True, rho=assumed_rho)
        false_alarms = sum(residual_detector(0.12 + baseline + draw, **detector)["detected"]
                           for draw in noise)
        events = sum(residual_detector(0.12 + event + draw, **detector)["detected"]
                     for draw in noise)
        lo, hi = wilson_interval(false_alarms, trials)
        model_power = detection_probability(event - baseline, **detector)
        writer.writerow([label, trials, alpha, false_alarms / trials, lo, hi, events / trials, model_power])


if __name__ == "__main__":
    main()
