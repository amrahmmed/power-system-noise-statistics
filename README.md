# PowerNoise — Power System Noise Statistics

[![PyPI version](https://img.shields.io/pypi/v/power-system-noise-statistics)](https://pypi.org/project/power-system-noise-statistics/) [![Python tests](https://github.com/amrahmmed/power-system-noise-statistics/actions/workflows/ci.yml/badge.svg)](https://github.com/amrahmmed/power-system-noise-statistics/actions/workflows/ci.yml) [MIT license](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/LICENSE-SCOPE.md) · [Release v0.1.0](https://github.com/amrahmmed/power-system-noise-statistics/releases/tag/v0.1.0)

PowerNoise is a scientific Python toolkit for synthetic electrical waveforms, selected-order harmonic measurements, and calibrated Gaussian residual-energy tests. The original research experiment also ships in this repository as separate Python and MATLAB scripts.

## Overview

Power-system measurements are affected by harmonics, switching transients, stochastic load and renewable generation variations, and sensor noise. This research project combines analytical probability models with Monte Carlo simulation to quantify measurement accuracy and detection reliability.

### Package capabilities

- Configurable 50 Hz and 60 Hz synthetic waveforms with harmonics, Gaussian noise, and optional damped transients.
- RMS, MSE, selected-order THD, and harmonic amplitudes for uniformly sampled signals.
- A stationary Gaussian AR(1) noise generator, Rice-model amplitude risk, and chi-square residual-energy tests with Monte Carlo validation.

## Install PowerNoise

Version 0.1.0 is published on [PyPI](https://pypi.org/project/power-system-noise-statistics/0.1.0/) through GitHub Trusted Publishing. It is early-stage research software.

Install from PyPI in a virtual environment:

```bash
python -m pip install power-system-noise-statistics==0.1.0
powernoise simulate --output demo.csv --f0 60 --fs 12000 --seed 7
powernoise analyze demo.csv --fs 12000 --f0 60 --sigma 0.070710678
```

For development and running the examples, clone the repository:

```bash
git clone https://github.com/amrahmmed/power-system-noise-statistics.git
cd power-system-noise-statistics
python -m pip install -e ".[test]"
python -m pytest -q
powernoise simulate --output demo.csv --f0 60 --fs 12000 --seed 7
powernoise analyze demo.csv --fs 12000 --f0 60 --sigma 0.070710678
python examples/synthetic_transient.py
python examples/detection_benchmark.py > detector_benchmark.csv
```

`simulate` generates synthetic data with the fundamental, fifth and seventh harmonics, and Gaussian noise. `analyze` accepts a uniformly sampled numeric CSV containing a `value` column and prints JSON with RMS, fitted peak harmonic amplitudes, selected-order THD and (optionally) a residual-energy test. Supply the actual sampling frequency; when a `time_s` column is present, its spacing is checked against that frequency. THD is a fraction, not a percentage, and is not a complete standards-compliance measurement.

### Python API

```python
from powernoise import synthesize, fit_harmonics, residual_detector, noise_sigma

t, clean, x = synthesize(fs=12000, f0=60, duration=1, snr_db=20,
                         harmonics={5: (0.05, 0.4), 7: (0.03, -0.8)}, seed=7)
fit = fit_harmonics(x, fs=12000, f0=60)
print(fit['amplitudes'], fit['thd_fraction'])
print(residual_detector(x, fs=12000, f0=60, sigma=noise_sigma(20)))
```

The default detector assumes independent Gaussian measurement noise of known standard deviation, a known frequency, and a correctly specified harmonic model. A rejection indicates unexplained residual energy. See the [numerical assumptions](https://github.com/amrahmmed/power-system-noise-statistics/blob/v0.1.0/docs/numerical-methods.md) and [API reference](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/docs/api.md).

### Development version

The development version supports fitting a constant sensor offset and testing residual energy against known stationary Gaussian AR(1) noise. Install from the repository to use these options.

```bash
powernoise analyze measurements.csv --fs 12000 --f0 60 --fit-dc --sigma 0.10 --rho 0.85
python examples/noise_calibration.py
```

Supply `sigma` as the marginal noise standard deviation in the sample units and `rho` as the lag-one correlation. Use known values or characterize the noise on separate baseline data and verify the resulting calibration. See the [validation guide](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/docs/validation.md) for assumptions and reproducible comparisons.

### Verification and maintenance

- The test suite checks harmonic recovery at 50/60 Hz, deterministic seeds, noise power, stationary AR(1), transient onset, Monte Carlo calibration, Rice-model probability, invalid inputs and the CSV workflow.
- [GitHub Actions](https://github.com/amrahmmed/power-system-noise-statistics/actions) tests Python 3.10 and 3.12 across Linux, Windows and macOS. [The v0.1.0 tagged-source run](https://github.com/amrahmmed/power-system-noise-statistics/actions/runs/46312873050) passed eight jobs, including 24 automated tests per environment, build checks and Python research reproduction.
- A reproducible Monte Carlo detector benchmark reports empirical and theoretical probabilities, false-alarm calibration and Wilson confidence intervals. See [validation guide](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/docs/validation.md).
- Reproduce harmonic measurements on 15 public ADMIT voltage/current records and compare fitted peak values with DFT bins. [Measured-waveform example](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/docs/validation.md#reproduce-a-measured-waveform-analysis)
- See [CONTRIBUTING](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/CONTRIBUTING.md), [ROADMAP](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/ROADMAP.md) and [CHANGELOG](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/CHANGELOG.md).

## Quick start: Python (original research script)

Use Python 3.10 or newer. Clone the repository, then install the scientific computing dependencies:

```bash
git clone https://github.com/amrahmmed/power-system-noise-statistics.git
cd power-system-noise-statistics
python -m pip install numpy scipy pandas matplotlib
python power_systems_probability_research_competition_verification.py
```

An isolated virtual environment is recommended. Alternatively, from the package root, install the research dependencies with `python -m pip install ".[research]"`. The script writes its generated figures and tables to `power_probability_python_outputs/` beside the script. No MATLAB installation is needed for the Python workflow.

## Quick start: MATLAB

Open the repository in MATLAB. The script uses Signal Processing Toolbox and Statistics and Machine Learning Toolbox functions. A release supporting `exportgraphics` (R2020a or later) is required.

```matlab
run('power_systems_probability_research_competition.m')
```

Results are saved in `power_probability_outputs/` beside the MATLAB script. MATLAB and Python use independent random-number generators, so individual realizations need not match exactly.

## Mathematical model

The measured waveform is modeled as:

```math
x[k] = s[k] + h[k] + \tau[k] + \delta[k] + n[k]
```

| Term | Description |
| --- | --- |
| s | Nominal fundamental waveform |
| h | Harmonic distortion |
| tau | Decaying transient disturbance |
| delta | Slow stochastic operating variations |
| n | Additive Gaussian measurement noise |

The simulations compare empirical MSE with a theoretical expectation model, amplitude-error risk with a Rice distribution, and transient detection probability with a noncentral chi-square model.

## Default simulation configuration

| Parameter | Value |
| --- | --- |
| Fundamental frequency | 50 Hz |
| Sampling frequency | 10 kHz |
| Record length | 1 s (10,000 samples) |
| Fundamental amplitude | 1 pu |
| Harmonics | Fifth: 5%; seventh: 3% |
| Transient | 600 Hz, 0.2 pu, starting at 0.62 s |
| SNR sweep | 30, 20, 15, 10, 5 dB |
| Monte Carlo trials | 250 descriptive, 300 MSE per SNR, 5,000 probability trials per SNR |
| False-alarm target | 5% |
| Amplitude-error tolerance | 1% |

## Generated outputs

Both workflows generate six figures covering the waveform, noise histogram, PSD, MSE, amplitude-estimation risk, and detection probability. CSV tables summarize parameters and empirical/theoretical comparisons. The Python script additionally writes a JSON summary.

| Output | Purpose |
| --- | --- |
| `fig1_waveform.png` | Representative waveform and transient |
| `fig2_noise_hist.png` | Noise distribution |
| `fig3_psd.png` | Power spectral density |
| `fig4_mse_vs_snr.png` | MSE versus SNR |
| `fig5_amp_probability.png` | Amplitude-estimation risk |
| `fig6_detector_probability.png` | Detection probability |
| `table3_probability_summary.csv` | Main numerical comparisons |
| `results_summary.txt` | Human-readable numerical summary |

## Repository contents

- [Python verification script](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/power_systems_probability_research_competition_verification.py)
- [MATLAB simulation](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/power_systems_probability_research_competition.m)
- [Research report](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/power_systems_probability_research_competition_final.pdf)
- [Research notes](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/research_day_competition_notes.txt)
- [Archived research assets](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/Assets.zip)

## Reproducibility and limitations

The simulations use fixed random seeds and synthetic waveforms. They are research and educational demonstrations, not validated field-data models or certified protection algorithms. The analytical detector assumes white Gaussian measurement noise and a specified harmonic basis; actual grid disturbances may violate these assumptions. The theoretical slow-variation power model is an approximation for finite, mean-centered AR(1) records.

## Development roadmap

Version 0.1.0 introduces a reusable API, CSV workflow and test suite. Remaining milestones and proposed improvements are tracked in [ROADMAP.md](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/ROADMAP.md).

## Feedback and contributions

Use [GitHub Issues](https://github.com/amrahmmed/power-system-noise-statistics/issues) to report reproducibility problems or suggest improvements. Include your Python or MATLAB version, operating system, and the steps needed to reproduce the problem.

## How to cite

For software citation, use [CITATION.cff](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/CITATION.cff) and record the exact commit or tagged version used. Cite the original [research report](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/power_systems_probability_research_competition_final.pdf) separately using its listed authors.

## Release and security

See the [release readiness checklist](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/docs/release-checklist.md) and [responsible use and security guidance](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/SECURITY.md). The first release is available on [GitHub](https://github.com/amrahmmed/power-system-noise-statistics/releases/tag/v0.1.0) and [PyPI](https://pypi.org/project/power-system-noise-statistics/0.1.0/). See the [successful publishing run](https://github.com/amrahmmed/power-system-noise-statistics/actions/runs/46313868533).

## License

The new PowerNoise software package is available under the [MIT License](LICENSE). The original research scripts, report, archived assets, and research notes are excluded pending confirmation of rights. See [licensing scope](https://github.com/amrahmmed/power-system-noise-statistics/blob/main/LICENSE-SCOPE.md) for details. Third-party dependencies retain their own licenses.
