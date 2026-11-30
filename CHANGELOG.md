# Changelog

## Unreleased

- Add opt-in constant-offset fitting and Gaussian residual tests calibrated for a known stationary AR(1) noise model.
- Stabilize Rice amplitude-error tails and scale energies before squaring to preserve representable results.
- Verify the detector against a dense Gaussian covariance reference and add a reproducible model-mismatch example.
- Add an example cross-checking harmonic amplitudes on the public ADMIT measurement dataset against DFT-bin amplitudes.

## 0.1.0 – 2026-11-29

- Document Python and MATLAB research workflows and fix output paths.
- Add a reusable Python API and CSV command-line tools.
- Separate new stationary AR(1) generator from original finite-record research implementation.
- Add numerical tests, example and contribution guidance.
- Preserve original research artifacts and numerical settings.
- Add a reproducible, batched detector benchmark with Wilson confidence intervals.
- Validate optional CSV timestamps against the declared sampling rate.
- Add issue templates, PR checklist and build/reproduction checks.
- Add MIT licensing for the new package, explicitly excluding legacy research artifacts, software citation metadata and distribution manifest.
