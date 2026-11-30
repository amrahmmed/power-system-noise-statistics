import numpy as np
import pytest
from scipy.stats import chi2, ncx2, norm
from powernoise import (ar1, synthesize, noise_sigma, fit_harmonics, rms, mse,
                        residual_detector, detection_probability, amplitude_error_probability)


@pytest.mark.parametrize("f0", [50, 60])
def test_clean_signal_and_harmonic_recovery(f0):
    _, clean, x = synthesize(fs=12000, f0=f0, snr_db=None,
                              harmonics={5: (0.05, 0.4), 7: (0.03, -0.8)})
    assert rms(clean) == pytest.approx(1 / np.sqrt(2))
    fit = fit_harmonics(x, 12000, f0)
    assert fit["amplitudes"] == pytest.approx({1: 1, 5: .05, 7: .03})
    assert fit["thd_fraction"] == pytest.approx(np.hypot(.05, .03))
    assert rms(fit["residual"]) < 1e-12
    assert mse(x, clean) == pytest.approx((.05**2 + .03**2)/2)


def test_seed_and_awgn_power():
    _, s, x = synthesize(duration=10, snr_db=20, seed=4)
    _, _, y = synthesize(duration=10, snr_db=20, seed=4)
    assert np.array_equal(x, y)
    assert mse(x, s) == pytest.approx(noise_sigma(20)**2, rel=.03)
    assert noise_sigma(20, 2) == pytest.approx(2*noise_sigma(20))


def test_stationary_ar1():
    x = ar1(50000, .8, .4, seed=22)
    assert np.std(x) == pytest.approx(.4, rel=.04)
    assert np.corrcoef(x[:-1], x[1:])[0, 1] == pytest.approx(.8, abs=.02)
    assert np.array_equal(ar1(10, .8, .4, seed=9), ar1(10, .8, .4, seed=9))


def test_transient_onset():
    t, s, x = synthesize(snr_db=None, transient=(.1, .2, 600, 120))
    assert np.array_equal(x[t < .1], s[t < .1])
    assert np.max(np.abs(x[t >= .1] - s[t >= .1])) > .1


def test_detector_calibration_and_power():
    fs, sigma = 10000, .07
    t, base, _ = synthesize(fs=fs, duration=.02, snr_db=None)
    _, _, event = synthesize(fs=fs, duration=.02, snr_db=None,
                             transient=(.008, .2, 600, 120))
    disturbance = event-base
    rng = np.random.default_rng(85)
    null_count = event_count = 0
    trials = 2000
    for noise in rng.normal(0, sigma, (trials, len(t))):
        null_count += residual_detector(base+noise, fs, sigma)["detected"]
        event_count += residual_detector(event+noise, fs, sigma)["detected"]
    theoretical = detection_probability(disturbance, fs, sigma)
    assert null_count/trials == pytest.approx(.05, abs=.02)
    assert event_count/trials == pytest.approx(theoretical, abs=.04)
    assert detection_probability(np.zeros_like(t), fs, sigma) == pytest.approx(.05)


def test_rice_probability_matches_monte_carlo():
    n, sigma = 200, .07
    t = np.arange(n)/10000
    h = np.column_stack((np.sin(2*np.pi*50*t), np.cos(2*np.pi*50*t)))
    rng = np.random.default_rng(3)
    y = h[:, 0, None] + rng.normal(0, sigma, (n, 10000))
    coeff = (2/n)*h.T @ y
    empirical = np.mean(np.abs(np.hypot(*coeff)-1) > .01)
    assert empirical == pytest.approx(amplitude_error_probability(1, sigma, n), abs=.02)


@pytest.mark.parametrize("f0", [50, 60])
def test_harmonic_fit_with_dc_on_partial_cycle(f0):
    time = np.arange(173) / 12000
    waveform = 0.4 + 1.2 * np.cos(2 * np.pi * f0 * time + 0.2)
    waveform += 0.12 * np.sin(2 * np.pi * 5 * f0 * time - 0.7)
    fit = fit_harmonics(waveform, 12000, f0, orders=(5, 1), fit_dc=True)
    assert fit["amplitudes"] == pytest.approx({1: 1.2, 5: 0.12})
    assert fit["dc_offset"] == pytest.approx(0.4)
    assert fit["thd_fraction"] == pytest.approx(0.10)
    assert rms(fit["residual"]) < 1e-13


@pytest.mark.parametrize("rho", [0.0, 0.82, -0.65])
def test_detector_agrees_with_dense_gaussian_reference(rho):
    time = np.arange(31) / 1200
    angle = 2 * np.pi * 60 * time
    harmonic, quadrature = np.sin(angle), np.cos(angle)
    design = np.column_stack((harmonic, quadrature, np.ones(len(time))))
    lag = np.abs(np.subtract.outer(np.arange(len(time)), np.arange(len(time))))
    sigma = 0.13
    covariance = sigma**2 * rho**lag
    precision = np.linalg.inv(covariance)
    contrast = np.sin(2 * np.pi * 233 * time) * (time >= .005)
    coefficients = np.linalg.solve(design.T @ precision @ design, design.T @ precision @ contrast)
    residual = contrast - design @ coefficients
    expected_lambda = residual @ precision @ residual
    inputs = dict(fs=1200, sigma=sigma, f0=60, orders=(1,), alpha=.05, fit_dc=True, rho=rho)
    observed = residual_detector(contrast + design @ [1, -0.4, .07], **inputs)
    threshold = chi2.isf(.05, 28)
    assert observed["dof"] == 28
    assert observed["threshold"] == pytest.approx(threshold)
    assert observed["statistic"] == pytest.approx(expected_lambda)
    assert observed["p_value"] == pytest.approx(chi2.sf(expected_lambda, 28))
    assert detection_probability(contrast, **inputs) == pytest.approx(ncx2.sf(threshold, 28, expected_lambda))
    assert detection_probability(np.ones(len(time)), **inputs) == pytest.approx(.05)


def test_known_ar1_calibrates_false_alarm_for_independent_gaussian_draws():
    n, rho, sigma = 40, .85, .05
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    root = np.linalg.cholesky(rho**lag)
    noise = sigma * (np.random.default_rng(71).standard_normal((2400, n)) @ root.T)
    waveform = .3 + np.sin(2 * np.pi * 60 * np.arange(n) / 2400)
    samples = waveform + noise
    rate = np.mean([residual_detector(x, 2400, sigma, 60, (1,), fit_dc=True, rho=rho)["detected"]
                    for x in samples])
    assert rate == pytest.approx(.05, abs=.02)


def test_rice_tails_stay_accurate_at_high_snr():
    # Reference for b=100*sqrt(200): integrate the Rice radial density
    # outside [0.99 b, 1.01 b]. Both tails contribute at this SNR.
    assert amplitude_error_probability(1, noise_sigma(40), 200) == pytest.approx(
        2.08846134747e-45, rel=1e-7, abs=0,
    )
    assert amplitude_error_probability(1, noise_sigma(170), 200) == 0
    # At b=1e12 and epsilon=1e-12 the curvature correction vanishes to
    # double precision and the radial deviation tends to the axial noise.
    assert amplitude_error_probability(1, 1e-11, 200, 1e-12) == pytest.approx(2 * norm.sf(1))


def test_scale_before_squaring():
    assert rms([1e200, -1e200]) == pytest.approx(1e200)
    assert rms([1e-200, -1e-200]) == pytest.approx(1e-200, abs=0)
    assert mse([2e154, 0, 0, 0], [0, 0, 0, 0]) == pytest.approx(1e308)
    for sigma in (1e-180, 1e180):
        result = residual_detector(np.zeros(10), 10000, sigma)
        assert result["statistic"] == 0
        assert result["p_value"] == 1


@pytest.mark.parametrize("fn", [
    lambda: synthesize(fs=100, f0=50),
    lambda: synthesize(harmonics={1: (.1, 0)}),
    lambda: fit_harmonics([1, 2], 10000),
    lambda: fit_harmonics(np.ones(7), 10000, fit_dc=True),
    lambda: rms([float("nan")]),
    lambda: rms(np.array([1 + 2j])),
    lambda: mse([1, 2], [1]),
    lambda: ar1(10, 1, .1),
    lambda: residual_detector(np.zeros(200), 10000, 0),
    lambda: residual_detector(np.zeros(200), 10000, .1, rho=1),
    lambda: amplitude_error_probability(1, .1, 2),
])
def test_invalid_inputs(fn):
    with pytest.raises(ValueError):
        fn()
