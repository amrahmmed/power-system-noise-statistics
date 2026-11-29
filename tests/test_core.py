import numpy as np
import pytest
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


@pytest.mark.parametrize("fn", [
    lambda: synthesize(fs=100, f0=50),
    lambda: synthesize(harmonics={1: (.1, 0)}),
    lambda: fit_harmonics([1, 2], 10000),
    lambda: rms([float("nan")]),
    lambda: mse([1, 2], [1]),
    lambda: ar1(10, 1, .1),
    lambda: residual_detector(np.zeros(200), 10000, 0),
    lambda: amplitude_error_probability(1, .1, 2),
])
def test_invalid_inputs(fn):
    with pytest.raises(ValueError):
        fn()
