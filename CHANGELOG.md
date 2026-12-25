# Changelog

## 0.2.0

- **Corrected DRT:** `gamma` and `R_pol` were about 1.9 times too high in tests. Recalculate values from 0.1.0. Modified GCV and the L-curve corner were also wrong.
- DRT solves the distribution, R∞ and L together; automatic inductance setting; resistance per peak.
- Circuit fits take well under a second and report standard errors and undetermined parameters.
- BIC and the KK check use residuals relative to |Z|.
- Aborted measurements, decimal commas and ascending sweeps are read correctly; inductive points can be kept.
- GUI: Stop no longer kills a running thread, a new range clears older results, result plots fit the window, dark circuit diagram is readable.
- Exports continue the numbering instead of overwriting files from earlier sessions.
- CVXPY is no longer needed. PyQt5 5.15.12 is excluded because it can crash at startup on macOS.

## 0.1.0

- Use a CVXPY <1.9 solver stack on Windows while validating newer native dependencies.
- Initialize native optimization libraries before Qt for GUI startup and DRT.
- Support input files on a different Windows drive from the working directory.
- Allow Windows OS discovery before testing that engine imports launch no processes.
- CI uses Node.js 24 actions, UTF-8 Python output, an explicit Ubuntu 24.04
  runner, and a native solver import check before tests.

- GUI and interactive terminal interfaces using one shared numerical engine.
- Equivalent-circuit fitting with fixed or automatically selected branch counts and peak-guided fitting.
- KK residual checks, Gaussian-RBF DRT analysis, and numerical/plot exports.
- Explicit installation, optional GUI dependency, and descriptive package/module names.
- DRT controls mapped to supported engine arguments.
- Input validation, generated-input automated tests, and source packaging checks.
- User guides covering installation, workflows, formats, methods, and limitations.
