# Python API reference

Install from the repository root with `python -m pip install -e .`. Python 3.10+ is required.

## Signals and noise

| Function | Inputs | Returns |
| --- | --- | --- |
| `synthesize(fs=10000, f0=50, duration=1.0, amplitude=1.0, harmonics=None, snr_db=20.0, transient=None, seed=0)` | Keyword-only; Hz, seconds, peak amplitude, relative harmonic amplitudes and phases in radians | Three NumPy arrays: time, clean fundamental, measured waveform |
| `ar1(n, rho, std, seed=None)` | Sample count, absolute rho below 1, stationary standard deviation; seed is keyword-only | Stationary Gaussian AR(1) samples |
| `noise_sigma(snr_db, amplitude=1.0)` | SNR in dB relative to fundamental sinusoidal average power | AWGN standard deviation |
| `rms(x)` | Finite one-dimensional samples | Root mean square |
| `mse(x, reference)` | Equal-length sample arrays in the same units | Mean squared error |

## Analysis and probability

| Function | Returns |
| --- | --- |
| `fit_harmonics(x, fs, f0=50, orders=(1,5,7), *, fit_dc=False)` | Dictionary with peak amplitudes by order, selected-order THD fraction (or None if no usable fundamental), residual array, and `dc_offset` when requested |
| `residual_detector(x, fs, sigma, f0=50, orders=(1,5,7), alpha=.05, *, fit_dc=False, rho=0.0)` | Dictionary with dimensionless test statistic, threshold, degrees of freedom, p-value, and detected flag |
| `detection_probability(disturbance, fs, sigma, f0=50, orders=(1,5,7), alpha=.05, *, fit_dc=False, rho=0.0)` | Analytical probability of rejecting the Gaussian null for a known additive disturbance on the same sample grid |
| `amplitude_error_probability(amplitude, sigma, n, relative_tolerance=.01)` | Rice-model probability of exceeding the relative amplitude tolerance, assuming orthogonal complete-cycle regressors |
| `powernoise.benchmark.detection_benchmark(fs=12000, f0=50, snr_db=(5,10,15,20,30), trials=5000, alpha=.05, seed=20260414)` | List of dictionaries containing analytical and simulated detection probabilities and Wilson intervals |

## Example: use your own samples

```python
import numpy as np
from powernoise import fit_harmonics, rms

# CSV with a numeric "value" column, uniformly sampled at 10 kHz.
data = np.genfromtxt("samples.csv", delimiter=",", names=True)
x = data["value"]
result = fit_harmonics(x, fs=10000, f0=50, orders=(1, 3, 5, 7))
print("RMS:", rms(x))
print("Peak amplitudes:", result["amplitudes"])
print("Selected THD (%):", None if result["thd_fraction"] is None
      else 100 * result["thd_fraction"])
```

Choose orders appropriate to the signal and below Nyquist. The API does not infer sample timing from a vector. For CSV timestamp checks use the CLI.

`fit_harmonics` reports ordinary least-squares coefficients. `residual_detector` fits the specified model with generalized least squares when `rho` is nonzero. In both detector functions `sigma` is the marginal noise standard deviation, `rho` is the known stationary Gaussian AR(1) coefficient and `fit_dc=True` consumes one additional degree of freedom. The two keyword options are available on the development branch. Released version 0.1.0 exposes the default white-noise, no-intercept behavior.

See [numerical assumptions](numerical-methods.md) before interpreting probabilities, and [validation](validation.md) to reproduce the synthetic benchmark. The library is not a field-certified instrument or protection device.
