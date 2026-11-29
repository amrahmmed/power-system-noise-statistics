# Power System Noise Statistics

Reproducible Python and MATLAB simulations for stochastic electrical power-system waveforms, measurement uncertainty, and probabilistic transient detection.

## Overview

Power-system measurements are affected by harmonics, switching transients, stochastic load and renewable generation variations, and sensor noise. This research project combines analytical probability models with Monte Carlo simulation to quantify measurement accuracy and detection reliability.

### Capabilities

- Synthetic 50 Hz waveforms with fifth and seventh harmonics.
- Decaying 600 Hz transient and Gaussian measurement noise.
- AR(1) models for slow load and renewable variations.
- RMS, variance, mean-square error (MSE), and one-cycle correlation.
- Welch power spectral density (PSD).
- Rice-distribution amplitude estimation error probability.
- Residual-energy transient detection using central and noncentral chi-square distributions.
- Monte Carlo verification with 95% confidence intervals and a nominal 5% false-alarm target.

## Quick start: Python

Use Python 3.10 or newer. Clone the repository, then install the scientific computing dependencies:

```bash
git clone https://github.com/amrahmmed/power-system-noise-statistics.git
cd power-system-noise-statistics
python -m pip install numpy scipy pandas matplotlib
python power_systems_probability_research_competition_verification.py
```

An isolated virtual environment is recommended. The script writes its generated figures and tables to `power_probability_python_outputs/` beside the script. No MATLAB installation is needed for the Python workflow.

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

- [Python verification script](power_systems_probability_research_competition_verification.py)
- [MATLAB simulation](power_systems_probability_research_competition.m)
- [Research report](power_systems_probability_research_competition_final.pdf)
- [Research notes](research_day_competition_notes.txt)
- [Archived research assets](Assets.zip)

## Reproducibility and limitations

The simulations use fixed random seeds and synthetic waveforms. They are research and educational demonstrations, not validated field-data models or certified protection algorithms. The analytical detector assumes white Gaussian measurement noise and a specified harmonic basis; actual grid disturbances may violate these assumptions. The theoretical slow-variation power model is an approximation for finite, mean-centered AR(1) records.

## Development roadmap

- Extract reusable, configurable Python functions from the research script.
- Add automated numerical regression tests and continuous integration.
- Support user-supplied waveform data and configurable sampling rates.
- Improve examples, API documentation, and independent validation.

## Feedback and contributions

Use [GitHub Issues](https://github.com/amrahmmed/power-system-noise-statistics/issues) to report reproducibility problems or suggest improvements. Include your Python or MATLAB version, operating system, and the steps needed to reproduce the problem.

## License

A formal open-source license has not yet been added. Check with the repository owner regarding reuse and redistribution permissions.
