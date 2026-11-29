# Contributing

This project welcomes reproducibility reports and numerical-method feedback. New package contributions are intended for distribution under MIT; see [licensing scope](LICENSE-SCOPE.md). Submit only materials you have permission to contribute. Original research artifacts have separate, unconfirmed reuse rights.

1. Open an issue describing a reproducible problem or a concrete feature.
2. Describe your operating system, Python/MATLAB version, inputs, and expected versus actual results.
3. For Python changes, install the project with `python -m pip install -e ".[test]"`.
4. Run `python -m pytest -q`.
5. Keep original research scripts and outputs reproducible. Document changed assumptions and units.
6. For numerical changes, include an analytical reference or independently reproducible test; stochastic tests should use fixed seeds and justified tolerances.
7. Do not include credentials, personal data, or grid measurements without permission.

Keep pull requests small and focused. State which tests you actually ran and disclose known limitations.
