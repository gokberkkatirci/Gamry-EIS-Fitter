# Methods and limitations

This guide describes the implementation in version 0.2.0. The settings below are software defaults and search limits, not experimentally established operating limits for a particular material or cell.

## Circuit and conventions

With angular frequency ω = 2πf, the equivalent circuit is:

```text
Z(ω) = jωL + Rs + Σ Ri / [1 + (jωτi)^αi]
τi = (Ri Qi)^(1/αi)       Qi = τi^αi / Ri
```

Frequency is in Hz, impedance and resistance in Ω, inductance in H, and tau in seconds. CPE exponent α is dimensionless. Q has units S·s^α and is a capacitance in farads only when α = 1. A branch has impedance equivalent to a resistor in parallel with `1 / [Q(jω)^α]`.

The engine fits signed imaginary values as provided. For conventional capacitive data, Zimag is negative and the Nyquist ordinate is −Zimag. A display/filter heuristic infers the capacitive sign from the mean imaginary value of the lower half of the frequencies, then retains points of that sign. It neither sorts the data nor converts positive-imaginary capacitive inputs to the circuit's negative-imaginary convention. Use conventional Gamry signed data for fitting. The heuristic may be inappropriate for predominantly inductive or unusual spectra.

ECM uses the retained, selected capacitive points, so its series-inductance estimate may be poorly constrained. Keep the inductive points (`--keep-inductive`, or the checkbox in the frequency tab) when L or Rs matters. Combined/imaginary DRT uses raw points within the selected frequency interval; real-only DRT uses the selected filtered points. Component offsets in Nyquist plots are visualization choices; fit residuals refer to the total model.

## Fitting

Residuals are weighted by `1 / |Zmeasured|`. For given τ and α the circuit is linear in L, Rs and Ri. The search therefore screens many (τ, α) combinations, spread on a logarithmic τ axis, with a nonnegative linear solve for the rest. The best distinct candidates are refined with SciPy's bounded trust-region least squares and an analytic Jacobian. The random seed is fixed.

| Parameter | Search range |
| --- | --- |
| L | 0 to 0.001 H |
| Rs | 0 to `2 × max(abs(Zreal))` |
| Ri | 0 to `5 ×` the larger peak-to-peak range of Zreal and Zimag |
| τi | Three decades beyond `1/(2πfmax)` and `1/(2πfmin)`; for peak-guided fits, 1.5 decades around the selected peak |
| αi | 0.7 to 1.0 |

Standard errors come from the Jacobian at the solution. They assume that the circuit is right and the weighted residuals are independent; model error is not included. Parameters at a search limit have no error and are named in a note, as are resistances with an error above 50 %.

RMSE is in Ω; the relative RMSE is in percent of |Z|. R² uses the unweighted sums of squares. BIC is `2N × ln(S/2N) + k × ln(2N)`, where S is the weighted residual sum of squares and 2N counts real and imaginary values. The scan stops after three sizes without improvement and returns the smallest circuit within 2 of the lowest score. Best-R² selection adds no complexity penalty.

## KK residual check

A series resistance, an inductance and M RC branches with fixed, log-spaced τ are fitted by linear least squares, weighted by `1 / |Z|`. M runs up to three per decade and at most two thirds of the points; the smallest M within 10 % of the lowest mean residual is used. The pass flag means that the mean relative complex residual is below 1 %; the largest residual and its frequency are reported as well. Slow drift can stay below this limit. A pass does not establish linearity, stationarity, causality, or a unique physical model. Background: [1].

## DRT

The distribution γ(log10 τ) is a sum of Gaussian basis functions with FWHM = grid spacing / width coefficient, as in DRTtools [2, 3]. The grid extends one decade beyond the measured range, with `max(2N, 80)` nodes. Tikhonov regularization penalizes first or second differences. The distribution, R∞ and L are solved together in one least-squares problem, nonnegative by default. λ depends on the discretization and is not a physical quantity.

λ can be set by hand or chosen by GCV, modified GCV (ρ = 1.3 below 50 data values, otherwise 2 [4]), or the L-curve. The automatic inductance setting adds L only if points with a phase above about +3° exist.

`gamma` is the distribution in Ω per decade of τ; divide by ln 10 for γ(ln τ). `R_pol` is its integral. Peak resistances are integrals between neighboring minima. Peaks outside the measured frequencies are marked and should not be interpreted. Noise can create small side peaks. Imaginary-only data cannot identify R∞.

**Results from version 0.1.0:** `gamma` and `R_pol` were wrong there (about 1.9 times too high in the test case). Recalculate them.

## Verification limits

Automated tests use generated spectra with known parameters, parser edge cases, and the GUI. In the test circuit with 13 Ω polarization resistance, DRT returns 13.1 ± 0.2 Ω at 0.2 % noise. The tests do not validate an experimental setup, measurement protocol, or chemistry.

## References

[1] M. Schönleber, D. Klotz, E. Ivers-Tiffée, “A Method for Improving the Robustness of linear Kramers-Kronig Validity Tests,” *Electrochimica Acta*, 131, 20–27, 2014. DOI: [10.1016/j.electacta.2014.01.034](https://doi.org/10.1016/j.electacta.2014.01.034). Bibliographic record checked against the [institutional record](https://cris.technion.ac.il/en/publications/a-method-for-improving-the-robustness-of-linear-kramers-kronig-va/).

[2] T. H. Wan, M. Saccoccio, C. Chen, F. Ciucci, “Influence of the discretization methods on the distribution of relaxation times deconvolution: implementing radial basis functions with DRTtools,” *Electrochimica Acta*, 184, 483–499, 2015. DOI: [10.1016/j.electacta.2015.09.097](https://doi.org/10.1016/j.electacta.2015.09.097). Checked against the authors’ [DRTtools repository](https://github.com/ciuccislab/DRTtools).

[3] Wang et al., “DRTtools: Freely Accessible Distribution of Relaxation Times Analysis for Electrochemical Impedance Spectroscopy,” *ACS Electrochemistry*, 1(12), 2680–2689, 2025. DOI: [10.1021/acselectrochem.5c00334](https://pubs.acs.org/doi/10.1021/acselectrochem.5c00334).

[4] A. Maradesa, B. Py, T. H. Wan, M. B. Effat, F. Ciucci, “Selecting the Regularization Parameter in the Distribution of Relaxation Times,” *Journal of the Electrochemical Society*, 170, 030502, 2023. DOI: [10.1149/1945-7111/acbca4](https://doi.org/10.1149/1945-7111/acbca4).
