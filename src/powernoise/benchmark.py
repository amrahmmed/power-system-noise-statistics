"""Reproducible one-cycle detection benchmark for a synthetic disturbance."""
import math
import numpy as np
from scipy.stats import chi2
from .core import _basis, detection_probability, noise_sigma, synthesize


def wilson_interval(successes, trials, z=1.959963984540054):
    """Approximate 95% binomial confidence interval (Wilson score)."""
    if not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError("trials must be a positive integer")
    if not isinstance(successes, (int, np.integer)) or not 0 <= successes <= trials:
        raise ValueError("successes must be an integer in [0, trials]")
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and positive")
    p = successes / trials
    d = 1 + z*z/trials
    center = (p + z*z/(2*trials))/d
    half = z*math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials))/d
    # Exact binomial boundary cases avoid cancellation/rounding at p=0 or 1.
    if successes == 0:
        return 0.0, z*z/(trials+z*z)
    if successes == trials:
        return trials/(trials+z*z), 1.0
    return max(0.0, center-half), min(1.0, center+half)


def detection_benchmark(*, fs=12000, f0=50, snr_db=(5, 10, 15, 20, 30),
                        trials=5000, alpha=.05, seed=20260414):
    """Compare analytical and empirical detection on one synthetic cycle.

    The event starts 40% into the record, with peak scale 0.2, frequency
    600 Hz and exponential decay 120/s. A fitted 1/5/7 harmonic basis and
    known white Gaussian noise are assumed. Noise is shared between the
    null and event experiments within each trial. Confidence intervals
    are marginal binomial intervals, not simultaneous confidence bands.
    """
    if not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError("trials must be a positive integer")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between zero and one")
    if not math.isfinite(f0) or f0 <= 0:
        raise ValueError("f0 must be finite and positive")
    common = dict(fs=fs, f0=f0, duration=1/f0, snr_db=None,
                  harmonics={5: (.05, .4), 7: (.03, -.8)})
    _, _, base = synthesize(**common)
    _, _, event = synthesize(**common, transient=(.4/f0, .2, 600, 120))
    disturbance = event - base
    n = len(base)
    h = _basis(n, fs, f0, (1, 5, 7))
    q, _ = np.linalg.qr(h, mode="reduced")
    dof = n - q.shape[1]
    threshold = chi2.isf(alpha, dof)
    rng = np.random.default_rng(seed)
    rows = []
    for snr in snr_db:
        sigma = noise_sigma(float(snr))
        fa = detected = 0
        # Bound memory even for large trial counts.
        batch = max(1, min(512, 1_000_000 // n))
        for start in range(0, trials, batch):
            size = min(batch, trials-start)
            noise = rng.normal(0, sigma, (size, n))
            for i, waveform in enumerate((base, event)):
                x = noise + waveform
                residual = x - (x @ q) @ q.T
                flags = int(np.count_nonzero(np.sum(residual**2, axis=1)/sigma**2 > threshold))
                if i == 0:
                    fa += flags
                else:
                    detected += flags
        fa_lo, fa_hi = wilson_interval(fa, trials)
        pd_lo, pd_hi = wilson_interval(detected, trials)
        rows.append(dict(snr_db=float(snr), samples=n, trials=int(trials),
                         p_fa_target=float(alpha), p_fa_empirical=fa/trials,
                         p_fa_ci_low=fa_lo, p_fa_ci_high=fa_hi,
                         p_d_theoretical=detection_probability(disturbance, fs, sigma, f0, alpha=alpha),
                         p_d_empirical=detected/trials, p_d_ci_low=pd_lo, p_d_ci_high=pd_hi))
    return rows
