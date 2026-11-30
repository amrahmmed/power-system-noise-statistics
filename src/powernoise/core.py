"""Numerical tools for synthetic waveforms and calibrated Gaussian-noise tests.

Amplitudes are peak values, frequencies in Hz, and time in seconds.
Use consistent physical units or per-unit values throughout.
"""
import math
import numpy as np
from scipy.integrate import quad
from scipy.signal import lfilter
from scipy.stats import chi2, ncx2


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _vector(x):
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise ValueError("expected real-valued samples")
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


def _validate_rho(rho):
    if not math.isfinite(rho) or abs(rho) >= 1:
        raise ValueError("abs(rho) must be below 1")


def ar1(n, rho, std, *, seed=None):
    """Generate a stationary Gaussian AR(1) process, without demeaning."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    _validate_rho(rho)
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
    samples = fs * duration
    if not math.isfinite(samples) or samples >= np.iinfo(np.intp).max:
        raise ValueError("sample count is outside the supported range")
    n = round(samples)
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
    return _rms(_vector(x))


def _rms(x):
    scale = float(np.max(np.abs(x)))
    if scale == 0 or math.isinf(scale):
        return scale
    return scale * math.sqrt(float(np.mean((x / scale)**2)))


def mse(x, reference):
    """Mean squared error between equal-length signals."""
    x, reference = _vector(x), _vector(reference)
    if x.shape != reference.shape:
        raise ValueError("signals must have equal lengths")
    with np.errstate(over="ignore"):
        difference = x - reference
    root_mse = _rms(difference)
    return root_mse * root_mse


def _basis(n, fs, f0, orders, *, fit_dc=False):
    orders = _orders(orders, fs, f0)
    if n <= 2 * len(orders) + int(fit_dc):
        raise ValueError("need more samples than fitted coefficients")
    sample_index = np.arange(n)
    columns = []
    for order in orders:
        phase = (2 * np.pi * (order * float(f0) / fs)) * sample_index
        columns.extend((np.sin(phase), np.cos(phase)))
    if fit_dc:
        columns.append(np.ones(n))
    h = np.column_stack(columns)
    if np.linalg.matrix_rank(h) != h.shape[1]:
        raise ValueError("rank-deficient harmonic basis")
    return h


def fit_harmonics(x, fs, f0=50, orders=(1, 5, 7), *, fit_dc=False):
    """Least-squares harmonic fit; peak amplitudes and selected-order THD.

    THD is a fraction, not a percent, and covers only the requested orders.
    Unknown harmonics remain in the residual. Set fit_dc=True to fit a
    constant and include its estimate as dc_offset in the result.
    """
    x = _vector(x)
    orders = tuple(orders)
    h = _basis(len(x), fs, f0, orders, fit_dc=fit_dc)
    coef = np.linalg.lstsq(h, x, rcond=None)[0]
    harmonic_coef = coef[:2 * len(orders)]
    amps = dict(zip(orders, np.hypot(harmonic_coef[::2], harmonic_coef[1::2]).tolist()))
    fundamental = amps.get(1, 0.0)
    thd = None
    if fundamental > np.finfo(float).eps * _rms(x):
        thd = math.hypot(*(value / fundamental for order, value in amps.items() if order != 1))
    result = {"amplitudes": amps, "thd_fraction": thd, "residual": x - h @ coef}
    if fit_dc:
        result["dc_offset"] = float(coef[-1])
    return result


def _whiten_ar1(values, rho):
    whitened = values.copy()
    innovation_factor = math.sqrt((1 - rho) * (1 + rho))
    whitened[1:] = (values[1:] - rho * values[:-1]) / innovation_factor
    return whitened


def residual_detector(x, fs, sigma, f0=50, orders=(1, 5, 7), alpha=0.05,
                      *, fit_dc=False, rho=0.0):
    """Test residual energy under a specified stationary Gaussian noise model.

    sigma is the known marginal noise standard deviation and rho is the
    known lag-one AR(1) coefficient (zero for white noise). For nonzero
    rho both the samples and the design are whitened before fitting.
    The null has n minus the number of fitted coefficients degrees of freedom.
    """
    _positive(sigma, "sigma")
    _validate_rho(rho)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    x = _vector(x)
    h = _basis(len(x), fs, f0, orders, fit_dc=fit_dc)
    if rho != 0:
        h, x = _whiten_ar1(h, rho), _whiten_ar1(x, rho)
    coef, _, rank, _ = np.linalg.lstsq(h, x, rcond=None)
    if rank != h.shape[1]:
        raise ValueError("rank-deficient harmonic basis after whitening")
    dof = len(x) - int(rank)
    with np.errstate(over="ignore"):
        normalized_residual = (x - h @ coef) / sigma
        statistic = float(np.dot(normalized_residual, normalized_residual))
    threshold = float(chi2.isf(alpha, dof))
    return {"statistic": statistic, "threshold": threshold, "dof": dof,
            "p_value": float(chi2.sf(statistic, dof)), "detected": statistic > threshold}


def detection_probability(disturbance, fs, sigma, f0=50, orders=(1, 5, 7), alpha=0.05,
                          *, fit_dc=False, rho=0.0):
    """Analytical power for a known additive deterministic disturbance."""
    result = residual_detector(disturbance, fs, sigma, f0, orders, alpha, fit_dc=fit_dc, rho=rho)
    # A projection onto the noncentrality direction bounds the miss probability.
    if math.sqrt(result["statistic"]) >= math.sqrt(result["threshold"]) + 9:
        return 1.0
    return float(ncx2.sf(result["threshold"], result["dof"], result["statistic"]))


def _large_rice_tail(b, distance):
    # Conditional on the perpendicular N(0,1) coordinate y, the radial
    # threshold gives an interval for the parallel coordinate. Use the
    # rationalized upper root to retain small differences from b.
    lower, upper = b - distance, b + distance
    root_two = math.sqrt(2)

    def curvature(radius, y):
        return y*y / (radius * (1 + math.sqrt(1 - (y / radius)**2)))

    def integrand(y):
        below = math.erfc((distance + curvature(lower, y)) / root_two)
        above = math.erfc((distance - curvature(upper, y)) / root_two)
        return math.exp(-0.5 * y*y) * (below + above) / math.sqrt(2 * math.pi)

    # The omitted perpendicular tail and the far negative root are below
    # binary64 range for this branch (b >= 1000 and distance < 39).
    return quad(integrand, 0, 40, epsabs=0, epsrel=1e-10, points=(1, 2, 4, 8, 16))[0]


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
    factor = math.sqrt(2 / n)
    b = (float(amplitude) / float(sigma)) / factor
    if math.isinf(b):
        log_distance = math.log(amplitude) - math.log(sigma) + math.log(relative_tolerance) - math.log(factor)
        distance = math.exp(min(log_distance, math.log(40)))
    else:
        distance = b * relative_tolerance
    # The reverse triangle inequality bounds both tails by exp(-distance²/2).
    if distance >= 39:
        return 0.0
    if b >= 1000:
        return min(1.0, _large_rice_tail(b, distance))
    lower = b * (1 - relative_tolerance)
    upper = b * (1 + relative_tolerance)
    return min(1.0, float(ncx2.cdf(lower**2, 2, b*b) + ncx2.sf(upper**2, 2, b*b)))
