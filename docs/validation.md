# Validation and independent reproduction

Install the Python package and test dependencies:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python examples/detection_benchmark.py > detector_benchmark.csv
```

The benchmark evaluates one-cycle synthetic 50 Hz signals, including fifth and seventh harmonics, a decaying 600 Hz event beginning 40% into the cycle, and Gaussian noise. Each SNR has 5,000 trials by default. It reports target and observed false-alarm probabilities, theoretical and observed detection probabilities, and marginal 95% Wilson confidence intervals. No field measurements are used.

To reproduce a different experiment:

```python
from powernoise.benchmark import detection_benchmark

rows = detection_benchmark(f0=60, fs=12000, snr_db=[10, 20, 30],
                           trials=5000, seed=42)
for row in rows:
    print(row)
```

The experimental probabilities fluctuate with seed and trial count. Do not require every theoretical value to lie in every nominal 95% interval simultaneously. Compare deviations using justified Monte Carlo tolerances, and report unexpected results with settings, package versions, and output.

This benchmark is distinct from the original full research script; it isolates detector calibration under a known Gaussian model. Its results do not establish performance on field data, colored noise, off-nominal frequency or unspecified harmonics.

## Known AR(1) noise and sensor offset

Run `python examples/noise_calibration.py` from a development checkout. This runs two detectors on the same 5,000 synthetic 60 Hz trials. Each null window includes a 0.12-unit offset and stationary Gaussian noise with marginal standard deviation 0.10 and lag-one correlation 0.85. Both models fit the offset. One assumes white noise and the other whitens the observations and design using the true correlation. The CSV includes a Wilson interval for each measured false-alarm rate. The white model's nominal target and predicted power assume white noise, so its measured values on these correlated trials are a model-mismatch demonstration. The two rows share the same trials.

The detector tests also compare the whitening implementation with a dense Gaussian covariance calculation for positive and negative correlation. This reference evaluates the weighted residual energy directly from the covariance matrix. A separate fixed-seed simulation draws noise using a Cholesky factor of that covariance and checks single-window calibration independently of the package's AR(1) generator.

## Reproduce a measured-waveform analysis

The public ADMIT measurement campaign provides five recordings from 2024. Each contains a synchronized voltage channel and two current channels, with 20,000 samples per channel at 500 kHz. Voltage is in kV and current is in A. The dominant DFT bin in all records is 50 Hz. The example uses 50 Hz as the fixed analysis reference. [Dataset and CC BY 4.0 license](https://doi.org/10.5281/zenodo.14723239)

Download `data_set_ADMIT.mat` from the dataset page and run the example from the PowerNoise repository. It works with the released PowerNoise 0.1.0 API. HDF5 support is required only for this example because the data are in MATLAB v7.3 format.

```bash
python -m pip install power-system-noise-statistics==0.1.0 h5py
python examples/admit_waveforms.py data_set_ADMIT.mat > admit_harmonics.csv
```

The script verifies the data file's pinned digest. It compares estimated peak amplitudes at orders 1, 3, 5 and 7 with separate DFT-bin calculations for all 15 channel records and reports RMS including DC. At 50 Hz the 0.04 s window represents two reference cycles, which makes the DFT a direct check of the fit. Measured selected-order THD ranges were 1.4723%–1.5583% for voltage, 11.7599%–12.0012% for current 1, and 5.1575%–5.2915% for current 2. The CSV reports THD as a fraction. On the first voltage record, RMS was 14.4251 kV and the 50 Hz peak was 20.3908 kV.

The example verifies the sampled-data workflow and peak-amplitude convention. The detector's null calibration requires a separate noise baseline and disturbance study. The file stays outside the repository and package. Data credit goes to Giovanni D'Avanzo, Alessandro Mingotti and Mario Luiso, *ADMIT Measurement Campaign – Voltage and Current Waveforms Dataset with 500 kHz Sampling Frequency*. [Data record](https://zenodo.org/records/14723239) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Interpreting the original study

The archived report describes the complete synthetic waveform and two narrower monitoring experiments. The amplitude-risk trials use a fundamental and white Gaussian noise. The detector trials use a fundamental, specified harmonics and white Gaussian noise, with or without one modeled transient. The reported detection probabilities apply to that narrower model.

The legacy MSE calculation uses a stationary-envelope approximation for AR(1) series that start at zero and are demeaned. The exact finite-record expectation uses `mean((h + τ)²)` for the deterministic contributions and the diagonal of the centered finite-record covariance for the stochastic envelope. The harmonic–transient cross term is nonzero for the archived parameters. The approximation is close for that example, and the output-checking script uses tolerances rather than treating it as an identity.

Check the repository's GitHub Actions results for the exact revision you use. The historical research scripts are preserved; the new API tests do not establish MATLAB/Python parity for all original results.
