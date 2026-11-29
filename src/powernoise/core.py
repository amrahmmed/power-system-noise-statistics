"""Numerical tools for synthetic waveforms and calibrated Gaussian-noise tests.

Amplitudes are peak values, frequencies in Hz, and time in seconds.
Use consistent physical units or per-unit values throughout.
"""
import math
import numpy as np
from scipy.signal import lfilter
from scipy.stats import chi2, ncx2, rice


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _vector(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("expected a nonempty finite one-dimensional signal")
    return x


def _orders(orders, fs, f0):
    _positive(fs, "fs")
    _positive(f0, "f0")
    orders = tuple(orders)
    if not orders or any(not isinstance(h, (int, np.integer)) or h < 1 for h in orders):
        raise ValueError("harmonic orders must be positive integers")
    if len(set(orders)) != len(orders) or max(orders) * f0 >= fs / 2:
        raise ValueError("orders must be distinct and below Nyquist")
    return orders


def ar1(n, rho, std, *, seed=None):
    """Generate a stationary Gaussian AR(1) process, without demeaning."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if not math.isfinite(rho) or abs(rho) >= 1:
        raise ValueError("abs(rho) must be below 1")
    if not math.isfinite(std) or std < 0:
        raise ValueError("std must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    initial = rng.normal(0, std)
    innovations = rng.normal(0, std * math.sqrt(1 - rho*rho), n)
    innovations[0] = initial
    return lfilter([1.0], [1.0, -rho], innovations)


def noise_sigma(snr_db, amplitude=1.0):
    """AWGN standard deviation relative to a sinusoid's average power A²/2."""
    _positive(amplitude, "amplitude")
    if not math.isfinite(snr_db):
        raise ValueError("SNR must be finite")
    try:
        sigma = amplitude / math.sqrt(2) * 10.0 ** (-snr_db / 20)
    except OverflowError as exc:
        raise ValueError("SNR outside representable range") from exc
    _positive(sigma, "noise standard deviation")
    return sigma


def synthesize(*, fs=10000, f0=50, duration=1.0, amplitude=1.0,
               harmonics=None, snr_db=20.0, transient=None, seed=0):
    """Return time, clean fundamental and measured waveform arrays.

    harmonics maps order to (relative peak amplitude, phase in radians).
    transient is (start_seconds, peak_scale, frequency_hz, decay_per_second).
    snr_db=None disables measurement noise. No real grid data are implied.
    """
    _positive(duration, "duration")
    _positive(amplitude, "amplitude")
    harmonics = {} if harmonics is None else dict(harmonics)
    if 1 in harmonics:
        raise ValueError("fundamental already supplied")
    _orders((1, *harmonics), fs, f0)
    n = round(fs * duration)
    if n < 2:
        raise ValueError("duration must contain at least two samples")
    t = np.arange(n) / fs
    clean = amplitude * np.sin(2 * np.pi * f0 * t)
    measured = clean.copy()
    for h, (relative, phase) in harmonics.items():
        if not math.isfinite(relative) or relative < 0 or not math.isfinite(phase):
            raise ValueError("invalid harmonic amplitude or phase")
        measured += amplitude * relative * np.sin(2*np.pi*h*f0*t + phase)
    if transient is not None:
        start, scale, freq, decay = transient
        if not all(math.isfinite(v) for v in transient):
            raise ValueError("transient parameters must be finite")
        if not 0 <= start < n / fs or not 0 < freq < fs / 2 or decay < 0:
            raise ValueError("invalid transient onset, frequency or decay")
        mask = t >= start
        dt = t[mask] - start
        measured[mask] += amplitude * scale * np.exp(-decay*dt) * np.sin(2*np.pi*freq*dt)
    if snr_db is not None:
        measured += np.random.default_rng(seed).normal(0, noise_sigma(snr_db, amplitude), n)
    return t, clean, measured


def rms(x):
    """Root mean square, including any DC component."""
    return float(np.sqrt(np.mean(_vector(x)**2)))


def mse(x, reference):
    """Mean squared error between equal-length signals."""
    x, reference = _vector(x), _vector(reference)
    if x.shape != reference.shape:
        raise ValueError("signals must have equal lengths")
    return float(np.mean((x-reference)**2))


def _basis(n, fs, f0, orders):
    orders = _orders(orders, fs, f0)
    if n <= 2 * len(orders):
        raise ValueError("need more samples than fitted coefficients")
    t = np.arange(n) / fs
    h = np.column_stack([col for order in orders for col in
                         (np.sin(2*np.pi*order*f0*t), np.cos(2*np.pi*order*f0*t))])
    if np.linalg.matrix_rank(h) != h.shape[1]:
        raise ValueError("rank-deficient harmonic basis")
    return h


def fit_harmonics(x, fs, f0=50, orders=(1, 5, 7)):
    """Least-squares harmonic fit; peak amplitudes and selected-order THD.

    THD is a fraction, not a percent, and covers only the requested orders.
    No DC term is fitted. Unknown harmonics and DC remain in the residual.
    """
    x = _vector(x)
    orders = tuple(orders)
    h = _basis(len(x), fs, f0, orders)
    coef = np.linalg.lstsq(h, x, rcond=None)[0]
    amps = dict(zip(orders, np.hypot(coef[::2], coef[1::2]).tolist()))
    fundamental = amps.get(1, 0.0)
    thd = (math.sqrt(sum(v*v for k, v in amps.items() if k != 1)) / fundamental
           if fundamental > np.finfo(float).eps * rms(x) else None)
    return {"amplitudes": amps, "thd_fraction": thd, "residual": x - h @ coef}


def residual_detector(x, fs, sigma, f0=50, orders=(1, 5, 7), alpha=0.05):
    """Residual-energy test with known AWGN sigma and a full-rank basis.

    Under the null, sum(residual²)/sigma² is chi-square with n-2K degrees
    of freedom. A rejection is an unexplained residual, not proof of a
    specific transient or a certified protection decision.
    """
    _positive(sigma, "sigma")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    x = _vector(x)
    orders = tuple(orders)
    res = fit_harmonics(x, fs, f0, orders)["residual"]
    dof = len(x) - 2 * len(orders)
    statistic = float(np.dot(res, res) / sigma**2)
    threshold = float(chi2.isf(alpha, dof))
    return {"statistic": statistic, "threshold": threshold, "dof": dof,
            "p_value": float(chi2.sf(statistic, dof)), "detected": statistic > threshold}


def detection_probability(disturbance, fs, sigma, f0=50, orders=(1, 5, 7), alpha=0.05):
    """Analytical power for a known additive deterministic disturbance."""
    d = _vector(disturbance)
    result = residual_detector(d, fs, sigma, f0, orders, alpha)
    return float(ncx2.sf(result["threshold"], result["dof"], result["statistic"]))


def amplitude_error_probability(amplitude, sigma, n, relative_tolerance=0.01):
    """Rice-model risk for orthogonal sine/cosine fits on complete cycles.

    Assumes white Gaussian noise, known frequency, and equal-norm orthogonal
    regressors of squared norm n/2. Not valid for arbitrary partial cycles.
    """
    _positive(amplitude, "amplitude")
    _positive(sigma, "sigma")
    if not isinstance(n, (int, np.integer)) or n < 3:
        raise ValueError("n must be an integer of at least three")
    if not 0 < relative_tolerance < 1:
        raise ValueError("relative tolerance must be between zero and one")
    scale = sigma * math.sqrt(2/n)
    b = amplitude / scale
    lo, hi = amplitude*(1-relative_tolerance), amplitude*(1+relative_tolerance)
    return float(rice.cdf(lo, b, scale=scale) + rice.sf(hi, b, scale=scale))
