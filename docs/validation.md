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

Check the repository's GitHub Actions results for the exact revision you use. The historical research scripts are preserved; the new API tests do not establish MATLAB/Python parity for all original results.
