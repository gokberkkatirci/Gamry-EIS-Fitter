import numpy as np
import pytest

from eis_fitter import engine


def test_display_paths_across_windows_drives(monkeypatch):
    import ntpath
    from types import SimpleNamespace

    monkeypatch.setattr(engine, "os", SimpleNamespace(path=ntpath))
    assert engine.display_path(r"C:\data\input.DTA", r"D:\project") == r"C:\data\input.DTA"
    assert engine.display_path(r"C:\data\input.DTA", r"C:\data") == "input.DTA"


def test_parser_columns_and_order(dta_factory, spectrum):
    frequency, real, imag = spectrum
    rows = [[z, i, r, f] for i, (f, r, z) in enumerate(zip(frequency, real, imag))]
    path = dta_factory(("Zimag", "Pt", "Zreal", "Freq"), rows)
    for actual, expected in zip(engine.read_dta_file(path), spectrum):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("content, message", [
    ("not a table", "ZCURVE"),
    ("ZCURVE\tTABLE\n", "Incomplete"),
    ("ZCURVE\tTABLE\nFreq\tZreal\tOther\nunits\n1\t2\t3", "Required columns"),
    ("ZCURVE\tTABLE\nFreq\tZreal\tZimag\nunits\n1\tbad\t3", "Malformed"),
])
def test_parser_rejects_bad_tables(tmp_path, content, message):
    path = tmp_path / "invalid.DTA"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        engine.read_dta_file(path)


@pytest.mark.parametrize("row, message", [
    ([0, 0, 2, -1], "positive"),
    ([0, 1, float("nan"), -1], "finite"),
    ([0, 1, 2, float("inf")], "finite"),
])
def test_parser_rejects_invalid_values(dta_factory, row, message):
    with pytest.raises(ValueError, match=message):
        engine.read_dta_file(dta_factory(rows=[row] * 5))


def test_parser_too_few_and_duplicate_headers(dta_factory):
    with pytest.raises(ValueError, match="At least 5"):
        engine.read_dta_file(dta_factory(rows=[[0, 1, 2, -1]]))
    with pytest.raises(ValueError, match="occur once"):
        engine.read_dta_file(dta_factory(("Freq", "Freq", "Zreal", "Zimag")))


def test_spectrum_and_filter_guards(spectrum):
    frequency, real, imag = spectrum
    with pytest.raises(ValueError, match="equal lengths"):
        engine.validate_spectrum(frequency[:-1], real, imag)
    with pytest.raises(ValueError, match="one-dimensional"):
        engine.validate_spectrum([frequency], real, imag)
    with pytest.raises(ValueError, match="At least 5"):
        engine.filter_capacitive_region(frequency, real, np.zeros_like(imag))


def test_impedance_against_rc_limits(spectrum):
    frequency, real, imag = spectrum
    params = np.array([0, 2, 8, 0.05 / 8, 1.0])
    actual = engine.Z_model(2 * np.pi * frequency, params, 1)
    np.testing.assert_allclose(actual, real + 1j * imag, rtol=1e-13)
    np.testing.assert_allclose(engine.Z_voigt(np.array([1e-12]), 8, 0.05 / 8, 1), 8,
                               atol=1e-10)
    assert abs(engine.Z_voigt(np.array([1e15]), 8, 0.05 / 8, 1)[0]) < 1e-10
    np.testing.assert_allclose(engine.Z_inductor(np.array([10.0]), 0.01), [0.1j])


def test_tau_conversion_and_sort(spectrum):
    frequency = spectrum[0]
    tau_params = np.array([1e-6, 2, 8, 0.05, 0.85])
    q_params = engine._convert_tau_to_Q(tau_params, 1)
    assert q_params[3] == pytest.approx(0.05 ** 0.85 / 8)
    np.testing.assert_allclose(engine.Z_model(2 * np.pi * frequency, q_params, 1),
                               engine.Z_model_tau(2 * np.pi * frequency, tau_params, 1))
    blocks = np.array([0, 2, 4, 0.4 / 4, 1, 8, 0.05 / 8, 1])
    assert engine.sort_voigt_params(blocks, 2)[2] == 8


def add_noise(impedance, level, seed=1):
    rng = np.random.default_rng(seed)
    return impedance * (1 + level * (rng.standard_normal(len(impedance))
                                     + 1j * rng.standard_normal(len(impedance))))


@pytest.fixture
def two_arcs():
    """Rs = 2, arcs of 8 and 5 ohm: the polarization resistance is 13 ohm."""
    frequency = np.logspace(4, -2, 61)
    omega = 2 * np.pi * frequency
    impedance = (2 + 8 / (1 + (1j * omega * 0.05) ** 0.9)
                 + 5 / (1 + (1j * omega * 2.0) ** 0.85))
    return frequency, impedance


def split(frequency, impedance):
    return frequency, impedance.real, impedance.imag


def test_parser_stops_at_the_next_section(dta_factory, spectrum):
    path = dta_factory()
    with open(path, "a", encoding="latin-1") as handle:
        handle.write("EXPERIMENTABORTED\tTOGGLE\tT\tExperiment Aborted\n")
    for actual, expected in zip(engine.read_dta_file(path), spectrum):
        np.testing.assert_array_equal(actual, expected)


def test_parser_accepts_decimal_commas(dta_factory, spectrum):
    path = dta_factory()
    path.write_text(path.read_text(encoding="latin-1").replace(".", ","),
                    encoding="latin-1")
    for actual, expected in zip(engine.read_dta_file(path), spectrum):
        np.testing.assert_array_equal(actual, expected)


def test_filter_does_not_depend_on_sweep_direction():
    frequency = np.logspace(4, -1, 21)
    omega = 2 * np.pi * frequency
    impedance = 1j * omega * 1e-3 + 1 + 1 / (1 + 1j * omega * 0.1)
    down = engine.filter_capacitive_region(*split(frequency, impedance))
    up = engine.filter_capacitive_region(*split(frequency[::-1], impedance[::-1]))
    assert down[3] == up[3] == "negative"
    np.testing.assert_array_equal(down[0], up[0][::-1])
    assert (down[2] < 0).all()
    everything = engine.filter_capacitive_region(*split(frequency, impedance),
                                                 keep_inductive=True)
    assert len(everything[0]) == len(frequency) > len(down[0])


def test_small_fit_recovers_spectrum(spectrum):
    result = engine.fit_eis(*spectrum, 1, maxiter=180, popsize=10, n_restarts=1)
    params, fitted, base, branches, metrics = result
    assert metrics["rmse"] < 1e-3
    assert params[1] == pytest.approx(2, abs=1e-3)
    assert params[2] == pytest.approx(8, abs=1e-3)
    np.testing.assert_allclose(fitted, base + sum(branches))


def test_fit_of_a_milliohm_cell_with_inductance():
    frequency = np.logspace(4, -2, 61)
    omega = 2 * np.pi * frequency
    true = np.array([2e-7, 0.012, 0.004, 0.004, 0.9, 0.010, 0.3, 0.85])
    impedance = add_noise(engine.Z_model_tau(omega, true, 2), 0.002)
    params, *_, metrics = engine.fit_eis(*split(frequency, impedance), 2)
    expected = engine._convert_tau_to_Q(true, 2)
    # Within four standard errors of the known values, and errors of useful size
    assert (np.abs(params - expected) < 4 * metrics["stderr"]).all()
    assert (metrics["stderr"] < 0.1 * expected).all()
    assert metrics["rel_rmse_pct"] == pytest.approx(0.28, abs=0.06)
    assert not metrics["at_limit"]


def test_standard_errors_match_the_scatter_of_repeated_fits(two_arcs):
    frequency, clean = two_arcs
    fits = [engine.fit_eis(*split(frequency, add_noise(clean, 0.005, seed)), 2,
                           n_restarts=1) for seed in range(30)]
    values = np.array([fit[0] for fit in fits])
    predicted = np.array([fit[4]["stderr"] for fit in fits]).mean(axis=0)
    ratio = values.std(axis=0, ddof=1)[1:] / predicted[1:]
    assert (ratio > 0.6).all() and (ratio < 1.6).all()


def test_too_many_elements_are_reported(spectrum):
    with pytest.raises(ValueError, match="parameters"):
        engine.fit_eis(*(values[:5] for values in spectrum), 4)
    metrics = engine.fit_eis(*spectrum, 3)[4]
    assert metrics["warnings"]


def test_bic_scan_finds_the_number_of_elements(two_arcs):
    frequency, clean = two_arcs
    best, _, results = engine.auto_scan_voigt(
        *split(frequency, add_noise(clean, 0.005)), n_max=5)
    assert best == 2
    assert results[1]["metrics"]["bic"] > results[2]["metrics"]["bic"]


def test_peak_guided_fit(two_arcs):
    frequency, clean = two_arcs
    peaks = [{"freq": 1 / (2 * np.pi * tau)} for tau in (0.08, 1.2)]
    params = engine.manual_fit_eis(*split(frequency, clean), peaks)[0]
    np.testing.assert_allclose(params[[1, 2, 5]], [2, 8, 5], rtol=1e-3)


def test_analyses_can_be_stopped(spectrum):
    for run in (lambda: engine.fit_eis(*spectrum, 2, cancel=lambda: True),
                lambda: engine.kramers_kronig_test(*spectrum, cancel=lambda: True)):
        with pytest.raises(engine.FitCancelled):
            run()


def test_kk_separates_valid_and_inconsistent_data(two_arcs):
    frequency, clean = two_arcs
    valid = engine.kramers_kronig_test(*split(frequency, clean))
    assert valid["passed"] and valid["mean_res_pct"] < 0.05
    # Real and imaginary part that do not belong together
    broken = clean.real + 1.2j * clean.imag
    result = engine.kramers_kronig_test(*split(frequency, broken))
    assert not result["passed"]
    assert result["max_res_pct"] >= result["mean_res_pct"] > 1


@pytest.mark.parametrize("method", ["custom", "GCV", "mGCV", "LC"])
@pytest.mark.parametrize("noise", [0, 0.002, 0.01])
def test_drt_resistance_matches_the_circuit(two_arcs, method, noise):
    frequency, clean = two_arcs
    drt = engine.compute_drt(*split(frequency, add_noise(clean, noise)),
                             lambda_method=method)
    # Tolerances follow the scatter over many noise realizations
    assert drt["R_inf"] == pytest.approx(2, rel=0.02 + 6 * noise)
    assert drt["R_pol"] == pytest.approx(13, rel=0.03 + 8 * noise)
    # The plotted distribution itself integrates to the same resistance
    area = np.trapezoid(drt["gamma"], drt["log_tau"]) if hasattr(
        np, "trapezoid") else np.trapz(drt["gamma"], drt["log_tau"])
    assert area == pytest.approx(drt["R_pol"], rel=0.02)
    assert drt["gamma"].min() >= 0


@pytest.mark.parametrize("fwhm", [0.25, 0.5, 1.0])
def test_drt_resistance_does_not_depend_on_the_basis_width(two_arcs, fwhm):
    drt = engine.compute_drt(*split(*two_arcs), fwhm_coeff=fwhm)
    assert drt["R_pol"] == pytest.approx(13, rel=0.03)


def test_drt_peaks_and_inductance(two_arcs):
    frequency, clean = two_arcs
    impedance = add_noise(clean, 0.01) + 2j * np.pi * frequency * 1e-5
    drt = engine.compute_drt(*split(frequency, impedance), lambda_method="mGCV")
    assert drt["inductance"] == "with"      # chosen from the inductive points
    assert engine.compute_drt(*split(frequency, clean))["inductance"] == "without"
    assert drt["L_ind"] == pytest.approx(1e-5, rel=0.1)
    largest = sorted(engine.find_drt_peaks(drt), key=lambda p: -p["resistance"])[:2]
    assert largest[0]["resistance"] == pytest.approx(8, rel=0.1)
    assert largest[0]["tau"] == pytest.approx(0.05, rel=0.25)
    assert largest[1]["resistance"] == pytest.approx(5, rel=0.1)
    assert largest[1]["tau"] == pytest.approx(2, rel=0.25)


def test_drt_from_the_imaginary_part_only(two_arcs):
    drt = engine.compute_drt(*split(*two_arcs), data_use="imaginary")
    assert drt["R_inf"] == 0
    assert drt["R_pol"] == pytest.approx(13, rel=0.05)
    assert drt["r2"] > 0.99


def test_gcv_scores_against_the_definition():
    rng = np.random.default_rng(0)
    A, b = rng.standard_normal((60, 12)), rng.standard_normal(60)
    L, lam = engine._build_L_matrix(12), 0.3
    K = A @ np.linalg.solve(A.T @ A + lam * L.T @ L, A.T)
    residual = np.sum((b - K @ b) ** 2) / 60
    for rho in (1.0, 1.3, 2.0):
        expected = residual / (np.trace(np.eye(60) - rho * K) / 60) ** 2
        assert engine._compute_gcv(A, b, L, lam, rho) == pytest.approx(expected)
    # No degrees of freedom left: never the best choice
    assert engine._compute_gcv(A[:12], b[:12], L, 1e-12, 2.0) == np.inf


@pytest.mark.parametrize("options", [
    {"lambda_method": "other"}, {"data_use": "other"}, {"lambda_reg": 0},
    {"fwhm_coeff": 5}, {"reg_order": 3}, {"inductance_mode": "other"},
])
def test_drt_rejects_unknown_settings(spectrum, options):
    with pytest.raises(ValueError):
        engine.compute_drt(*spectrum, **options)


def test_result_numbers_continue(tmp_path):
    assert engine.next_result_index(tmp_path / "missing", "cell") == 1
    for name in ("cell_fit_3.png", "cell_DRT_data_7.csv", "cell_2_fit_9.png.bak",
                 "other_fit_12.png"):
        (tmp_path / name).touch()
    assert engine.next_result_index(tmp_path, "cell") == 8


def test_kk_drt_and_exports(spectrum, tmp_path):
    frequency, real, imag = spectrum
    kk = engine.kramers_kronig_test(*spectrum)
    assert kk["passed"]
    assert np.isfinite(kk["Z_kk"]).all()
    drt = engine.compute_drt(*spectrum, lambda_method="custom", lambda_reg=0.001)
    assert np.isfinite(drt["Z_fit"]).all()
    assert drt["gamma"].min() >= -1e-8
    assert drt["rmse"] < 0.1
    params = np.array([0, 2, 8, 0.05 / 8, 1])
    fitted = real + 1j * imag
    metrics = engine._compute_fit_metrics(real, imag, fitted, 0, 5)
    engine.export_csv(tmp_path / "fit.csv", *spectrum, fitted, params, 1, metrics, kk)
    engine.save_results_txt(tmp_path / "fit.txt", "input.DTA", frequency,
                            params, 1, metrics, kk)
    engine.export_drt_csv(tmp_path / "drt.csv", *spectrum, drt)
    engine.save_drt_results_txt(tmp_path / "drt.txt", "input.DTA", frequency, drt)
    assert all((tmp_path / name).stat().st_size > 100
               for name in ["fit.csv", "fit.txt", "drt.csv", "drt.txt"])
    fitted_params, *_, metrics = engine.fit_eis(*spectrum, 1)
    text = engine.format_params(fitted_params, 1, metrics)
    assert "\u00b1" in text and "tau ~ 5.0000e-02 s" in text
