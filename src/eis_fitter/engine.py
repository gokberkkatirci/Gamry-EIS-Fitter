"""EIS fitting, validation, DRT, plotting, and interactive workflow.

Circuit: L + Rs + sum(R || CPE). See docs/methods.md for conventions.
"""

from . import __version__

import csv
from datetime import datetime
import os
import re
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import least_squares, lsq_linear, minimize_scalar, nnls
from scipy.signal import find_peaks

# ---- Portable default font for all plots ----
plt.rcParams["font.family"] = "DejaVu Sans"

# ============================================================
# SECTION 1: Terminal Colors & Helpers
# ============================================================

class C:
    """ANSI color codes for terminal output."""
    HEADER = "\033[95m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    BOLD   = "\033[1m"
    DIM    = "\033[2m"
    UNDERLINE = "\033[4m"
    RESET  = "\033[0m"


def banner(text, color=C.CYAN, width=70):
    """Print a colored banner."""
    print(f"\n{color}{C.BOLD}{'=' * width}")
    print(f"  {text}")
    print(f"{'=' * width}{C.RESET}")


def section(text, color=C.YELLOW):
    """Print a colored section divider."""
    print(f"\n{color}{C.BOLD}{'-' * 60}")
    print(f"  {text}")
    print(f"{'-' * 60}{C.RESET}")


def info(text):
    print(f"  {C.CYAN}{text}{C.RESET}")


def success(text):
    print(f"  {C.GREEN}{C.BOLD}{text}{C.RESET}")


def warn(text):
    print(f"  {C.YELLOW}{text}{C.RESET}")


def error(text):
    print(f"  {C.RED}{C.BOLD}{text}{C.RESET}")


# ============================================================
# SECTION 2: Engineering Notation Helpers
# ============================================================

_ENG_PREFIXES = {
    -15: "f", -12: "p", -9: "n", -6: "\u03bc", -3: "m",
    0: "", 3: "k", 6: "M", 9: "G", 12: "T",
}


def eng_str(value, unit="", sigfigs=3):
    """
    Format a number in engineering notation.
    Examples: 4700  -> '4.70 k',  0.001 -> '1.00 m',  1e6 -> '1.00 M'
    """
    if value == 0:
        return f"0 {unit}".strip()
    sign = ""
    if value < 0:
        sign = "-"
        value = abs(value)
    exp = int(np.floor(np.log10(value) / 3) * 3)
    exp = max(-15, min(12, exp))  # clamp to known prefixes
    mantissa = value / 10**exp
    prefix = _ENG_PREFIXES.get(exp, f"e{exp}")
    fmt = f"{{:.{max(0, sigfigs - 1)}f}}"
    return f"{sign}{fmt.format(mantissa)} {prefix}{unit}".strip()


def apply_eng_format(ax, which="both"):
    """Apply engineering-notation tick formatter to an axis."""
    fmt = mticker.EngFormatter(places=1)
    if which in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
    if which in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)


# ============================================================
# SECTION 3: File Discovery & Selection
# ============================================================

def find_all_dta_files(root_dir="."):
    """Recursively find all .DTA files under root_dir."""
    dta_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.upper().endswith(".DTA"):
                dta_files.append(os.path.join(dirpath, f))
    dta_files.sort(key=lambda f: os.path.getmtime(f), reverse=True)
    return dta_files


def next_result_index(output_dir, base_name):
    """First number that no earlier export of this file uses."""
    pattern = re.compile(re.escape(base_name) + r"_.*?_?(\d+)\.(?:csv|txt|png)$",
                         re.IGNORECASE)
    used = [0]
    if os.path.isdir(output_dir):
        used += [int(match.group(1)) for name in os.listdir(output_dir)
                 if (match := pattern.match(name))]
    return max(used) + 1


def display_path(filepath, start="."):
    """Use a relative path when possible, or an absolute path across drives."""
    try:
        return os.path.relpath(filepath, start)
    except ValueError:
        # Windows cannot express a relative path between different drives.
        return os.path.abspath(filepath)


def display_file_list(dta_files):
    """Display a numbered list of DTA files."""
    banner("AVAILABLE .DTA FILES", C.BLUE)
    for i, fpath in enumerate(dta_files, start=1):
        num_color = C.GREEN if i % 2 == 0 else C.CYAN
        print(f"  {num_color}[{i:3d}]{C.RESET}  {display_path(fpath, '.')}")
    print(f"{C.BLUE}{C.BOLD}{'=' * 70}{C.RESET}")


def select_dta_file(dta_files):
    """Prompt user to pick a file by number."""
    while True:
        try:
            choice = int(input(
                f"\n  {C.BOLD}Enter file number (1-{len(dta_files)}): {C.RESET}"
            ))
            if 1 <= choice <= len(dta_files):
                return dta_files[choice - 1]
            warn("Invalid number, try again.")
        except ValueError:
            warn("Please enter a valid integer.")
        except EOFError:
            error("stdin not available.")
            print("  Run from terminal:  eis-fit")
            sys.exit(1)


# ============================================================
# SECTION 4: DTA File Reader
# ============================================================

def read_dta_file(filepath):
    """
    Read EIS data from a Gamry .DTA file.

    Decimal commas are accepted.  The table ends at an empty line or at the
    next keyword line, which Gamry writes when a measurement was aborted.
    Returns: freq (Hz), Zreal (Ohm), Zimag (Ohm) as numpy arrays.
    """
    with open(filepath, "r", encoding="latin-1") as handle:
        lines = handle.readlines()
    table = next((i for i, line in enumerate(lines)
                  if "ZCURVE" in line and "TABLE" in line), None)
    if table is None:
        raise ValueError("ZCURVE TABLE not found.")
    if len(lines) <= table + 3:
        raise ValueError("Incomplete ZCURVE table: header, units, and rows required.")
    headers = lines[table + 1].strip().split("\t")
    required = ("Freq", "Zreal", "Zimag")
    if any(headers.count(name) != 1 for name in required):
        raise ValueError("Required columns Freq, Zreal, Zimag must occur once.")
    columns = [headers.index(name) for name in required]
    rows = []
    for line_number, line in enumerate(lines[table + 3:], table + 4):
        if not line.strip():
            break
        fields = line.strip().split("\t")
        if not line[0].isspace() and re.match(r"[A-Za-z_]{2,}", fields[0]):
            break
        try:
            row = [float(fields[index].replace(",", ".")) for index in columns]
        except (ValueError, IndexError) as exc:
            raise ValueError(
                f"Malformed ZCURVE row at line {line_number}."
            ) from exc
        rows.append(row)
    values = np.asarray(rows, dtype=float)
    if not rows:
        raise ValueError("ZCURVE table has no data rows.")
    freq, zreal, zimag = validate_spectrum(*values.T)
    info(f"Read {len(freq)} data points from file.")
    info(f"Frequency range: {eng_str(freq.min(), 'Hz')} - "
         f"{eng_str(freq.max(), 'Hz')}")
    return freq, zreal, zimag


def validate_spectrum(freq, zreal, zimag, min_points=5):
    """Validate spectra without changing order, units, or sign convention."""
    arrays = tuple(np.asarray(value, dtype=float)
                   for value in (freq, zreal, zimag))
    if any(value.ndim != 1 for value in arrays):
        raise ValueError("Spectrum arrays must be one-dimensional.")
    if len({len(value) for value in arrays}) != 1:
        raise ValueError("Frequency and impedance arrays must have equal lengths.")
    if len(arrays[0]) < min_points:
        raise ValueError(f"At least {min_points} usable points are required.")
    if not all(np.isfinite(value).all() for value in arrays):
        raise ValueError("Frequency and impedance values must be finite.")
    if np.any(arrays[0] <= 0):
        raise ValueError("Frequencies must be positive (Hz).")
    return arrays


# ============================================================
# SECTION 5: Data Filtering (remove inductive region)
# ============================================================

def filter_capacitive_region(freq, zreal, zimag, keep_inductive=False):
    """
    Keep only the capacitive region of the Nyquist plot.
    Gamry convention: Zimag < 0 is capacitive.

    keep_inductive=True keeps every point.  Use it when the series inductance
    or the high-frequency intercept matters, as in low-resistance cells.
    """
    freq, zreal, zimag = validate_spectrum(freq, zreal, zimag)
    n = len(freq)
    # Lower half of the frequencies, whatever the sweep direction was.
    low_freq_half = freq <= np.median(freq)

    if np.mean(zimag[low_freq_half]) < 0:
        mask = zimag < 0
        sign_convention = "negative"
    else:
        mask = zimag > 0
        sign_convention = "positive"
        warn("Zimag is positive at low frequencies. The circuit and the DRT "
             "expect negative values for capacitive data.")
    if keep_inductive:
        mask = np.ones(n, dtype=bool)

    freq_f = freq[mask]
    zreal_f = zreal[mask]
    zimag_f = zimag[mask]

    info(f"Sign convention: capacitive Zimag is {sign_convention}.")
    info(f"Filtered to {len(freq_f)} capacitive points "
         f"(removed {n - len(freq_f)} inductive).")
    validate_spectrum(freq_f, zreal_f, zimag_f)
    return freq_f, zreal_f, zimag_f, sign_convention


# ============================================================
# SECTION 6: Impedance Model  L + Rs + N x (R || CPE)
# ============================================================

def Z_inductor(omega, L):
    return 1j * omega * L


def Z_cpe(omega, Q, alpha):
    return 1.0 / (Q * (1j * omega) ** alpha)


def Z_voigt(omega, R, Q, alpha):
    Zcpe = Z_cpe(omega, Q, alpha)
    return (R * Zcpe) / (R + Zcpe)


def Z_model(omega, params, n_voigt):
    """
    Full model: L + Rs + Sum_i(R_i || CPE_i)
    params = [L, Rs, R1, Q1, a1, ..., Rn, Qn, an]
    """
    L = params[0]
    Rs = params[1]
    Z = Z_inductor(omega, L) + Rs
    for i in range(n_voigt):
        idx = 2 + 3 * i
        Z += Z_voigt(omega, params[idx], params[idx + 1], params[idx + 2])
    return Z


def Z_model_components(omega, params, n_voigt):
    """Return total Z and each Voigt element's own impedance."""
    L = params[0]
    Rs = params[1]
    Z_base = Z_inductor(omega, L) + Rs
    Z_total = Z_base.copy()
    voigt_list = []
    for i in range(n_voigt):
        idx = 2 + 3 * i
        Zv = Z_voigt(omega, params[idx], params[idx + 1], params[idx + 2])
        voigt_list.append(Zv)
        Z_total += Zv
    return Z_total, Z_base, voigt_list


# ============================================================
# SECTION 7: Fitting Engine
# ============================================================
#
# For given time constants tau_i and exponents alpha_i the circuit is
# linear in L, Rs and R_i.  The search uses this:
#   1. Screen many (tau, alpha) combinations, spread evenly on a
#      logarithmic tau axis.  The best nonnegative L, Rs and R_i for each
#      combination come from a small least-squares problem.
#   2. Polish the best distinct candidates with a bounded trust-region
#      least-squares solver and the analytic Jacobian.
#   3. Return the best solution, its standard errors, and the parameters
#      that ended up at a search limit.
#
# Residuals are weighted by 1/|Z| throughout, so every frequency counts
# by its relative error.
# ============================================================

ALPHA_MIN, ALPHA_MAX = 0.7, 1.0
TAU_DECADES = 3.0          # search range beyond the measured frequencies
L_MAX = 1e-3               # H


class FitCancelled(Exception):
    """Raised when the caller asks a running analysis to stop."""


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise FitCancelled("Analysis stopped.")


def Z_model_tau(omega, params, n_voigt):
    """Circuit impedance with branches given as R, tau, alpha."""
    Z = 1j * omega * params[0] + params[1]
    for i in range(n_voigt):
        R, tau, alpha = params[2 + 3 * i:5 + 3 * i]
        Z = Z + R / (1.0 + (1j * omega * tau) ** alpha)
    return Z


def _model_jacobian(omega, params, n_voigt):
    """Complex derivatives of the model for L, Rs, R_i, log10(tau_i), alpha_i."""
    jac = np.empty((len(omega), 2 + 3 * n_voigt), dtype=complex)
    jac[:, 0] = 1j * omega
    jac[:, 1] = 1.0
    for i in range(n_voigt):
        R, tau, alpha = params[2 + 3 * i:5 + 3 * i]
        log_term = np.log(1j * omega * tau)
        power = np.exp(alpha * log_term)
        arc = 1.0 / (1.0 + power)
        jac[:, 2 + 3 * i] = arc
        jac[:, 3 + 3 * i] = -R * power * alpha * np.log(10.0) * arc ** 2
        jac[:, 4 + 3 * i] = -R * power * log_term * arc ** 2
    return jac


def _linear_start(omega, zreal, zimag, weight, log_tau, alpha):
    """Best nonnegative L, Rs and R_i for fixed tau and alpha."""
    columns = [1j * omega, np.ones(len(omega), dtype=complex)]
    columns += [1.0 / (1.0 + (1j * omega * 10.0 ** lt) ** a)
                for lt, a in zip(log_tau, alpha)]
    design = np.column_stack(columns) * weight[:, None]
    A = np.vstack([design.real, design.imag])
    b = np.concatenate([zreal * weight, zimag * weight])
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0] = 1.0
    solution, residual = nnls(A / scale, b)
    return solution / scale, residual ** 2


def _polish(omega, zreal, zimag, weight, start, n_voigt, tau_limits, max_nfev):
    """Refine one candidate; returns (cost, params in R/tau/alpha form)."""
    z_scale = max(np.ptp(zreal), 1e-3 * np.max(np.abs(zreal)), 1e-12)
    l_scale = z_scale / omega.max()
    measured = zreal + 1j * zimag
    scale = np.array([l_scale, z_scale] + [z_scale, 1.0, 1.0] * n_voigt)

    def unpack(x):
        params = x * scale
        params[3::3] = 10.0 ** x[3::3]
        return params

    def residuals(x):
        r = (Z_model_tau(omega, unpack(x), n_voigt) - measured) * weight
        return np.concatenate([r.real, r.imag])

    def jacobian(x):
        jac = _model_jacobian(omega, unpack(x), n_voigt) * scale * weight[:, None]
        return np.vstack([jac.real, jac.imag])

    r_max = 5.0 * max(np.ptp(zreal), np.ptp(zimag), 1e-12) / z_scale
    lower = [0.0, 0.0]
    upper = [L_MAX / l_scale, 2.0 * np.max(np.abs(zreal)) / z_scale]
    for lo, hi in tau_limits:
        lower += [0.0, lo, ALPHA_MIN]
        upper += [r_max, hi, ALPHA_MAX]
    lower, upper = np.array(lower), np.array(upper)
    x0 = np.array(start, dtype=float)
    x0[3::3] = np.log10(x0[3::3])
    others = np.ones(len(x0), dtype=bool)
    others[3::3] = False
    x0[others] = x0[others] / scale[others]
    margin = 1e-6 * (upper - lower)
    x0 = np.clip(x0, lower + margin, upper - margin)
    result = least_squares(residuals, x0, jac=jacobian, bounds=(lower, upper),
                           method="trf", x_scale="jac", ftol=1e-11, xtol=1e-11,
                           gtol=1e-11, max_nfev=max_nfev)
    return 2.0 * result.cost, unpack(result.x)


def _fit_circuit(freq, zreal, zimag, n_voigt, maxiter, popsize, n_restarts,
                 guesses=None, cancel=None):
    """Shared search for automatic and peak-guided fits."""
    n_params = 2 + 3 * n_voigt
    if 2 * len(freq) <= n_params:
        raise ValueError(
            f"{n_voigt} elements need {n_params} parameters, but "
            f"{len(freq)} points give only {2 * len(freq)} values. "
            "Use fewer elements or a wider frequency range.")
    omega = 2.0 * np.pi * freq
    weight = 1.0 / np.maximum(np.hypot(zreal, zimag), 1e-15)
    rng = np.random.default_rng(42)

    log_lo = -np.log10(omega.max())
    log_hi = -np.log10(omega.min())
    if guesses is None:
        tau_limits = [(log_lo - TAU_DECADES, log_hi + TAU_DECADES)] * n_voigt
        # Start inside the measured range, with half a decade of margin.
        lo, hi = log_lo - 0.5, log_hi + 0.5
        n_screen = max(20, popsize * 2 * n_voigt * max(1, n_restarts) // 2)
        grid = np.linspace(lo, hi, n_voigt + 2)[1:-1]
        candidates = [grid] + [np.sort(rng.uniform(lo, hi, n_voigt))
                               for _ in range(n_screen)]
    else:
        guesses = np.log10(np.asarray(guesses, dtype=float))
        tau_limits = [(g - 1.5, g + 1.5) for g in guesses]
        n_screen = max(20, popsize * max(1, n_restarts))
        candidates = [guesses] + [guesses + rng.uniform(-0.5, 0.5, n_voigt)
                                  for _ in range(n_screen)]

    screened = []
    for i, log_tau in enumerate(candidates):
        if i % 25 == 0:
            _check_cancel(cancel)
        alpha = (np.full(n_voigt, 0.9) if i == 0
                 else rng.uniform(ALPHA_MIN + 0.02, ALPHA_MAX - 0.02, n_voigt))
        linear, cost = _linear_start(omega, zreal, zimag, weight, log_tau, alpha)
        start = np.empty(n_params)
        start[:2] = linear[:2]
        start[2::3] = np.maximum(linear[2:], 1e-3 * max(linear[2:].max(), 1e-12))
        start[3::3] = 10.0 ** np.asarray(log_tau)
        start[4::3] = alpha
        screened.append((cost, i, start))
    screened.sort(key=lambda item: item[:2])
    # The first candidate (even spacing or the user's peaks) is always polished.
    n_polish = 4 * max(1, n_restarts)
    chosen = [item for item in screened if item[1] == 0]
    chosen += [item for item in screened if item[1] != 0][:n_polish]

    info(f"Fitting {n_voigt} Voigt element(s): {n_params} parameters, "
         f"{len(candidates)} candidates screened, {len(chosen)} refined.")
    best_cost, best, near_best = np.inf, None, 0
    for _, _, start in chosen:
        _check_cancel(cancel)
        try:
            cost, params = _polish(omega, zreal, zimag, weight, start, n_voigt,
                                   tau_limits, max(50, maxiter))
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(cost):
            continue
        if best is None or cost < best_cost * (1 - 1e-3):
            near_best = 1
        elif cost <= best_cost * (1 + 1e-3):
            near_best += 1
        if cost < best_cost:
            best_cost, best = cost, params
    if best is None:
        raise ValueError("No fit converged. Check the data and frequency range.")

    order = np.argsort(best[3::3])
    blocks = best[2:].reshape(n_voigt, 3)[order]
    limits = [tau_limits[i] for i in order]
    best = np.concatenate([best[:2], blocks.ravel()])
    params = _convert_tau_to_Q(best, n_voigt)
    Z_fit, Z_base, voigt_list = Z_model_components(omega, params, n_voigt)
    metrics = _compute_fit_metrics(zreal, zimag, Z_fit, best_cost, n_params)
    metrics["starts_agreeing"] = (near_best, len(chosen))
    metrics.update(_uncertainty(omega, best, n_voigt, weight, best_cost, limits))
    info(f"Best: relative RMSE = {metrics['rel_rmse_pct']:.3f} %,  "
         f"RMSE = {metrics['rmse']:.4e} Ohm,  R^2 = {metrics['r2']:.6f}")
    for message in metrics["warnings"]:
        warn(message)
    return params, Z_fit, Z_base, voigt_list, metrics


def _uncertainty(omega, tau_params, n_voigt, weight, cost, tau_limits):
    """Linearized standard errors and parameters stuck at a limit.

    The errors assume that the circuit is right and that the weighted
    residuals are independent.  Model error is not included.
    """
    names = ["L", "Rs"]
    for i in range(1, n_voigt + 1):
        names += [f"R{i}", f"tau{i}", f"a{i}"]
    r_values = tau_params[2::3]
    at_limit = np.zeros(len(names), dtype=bool)
    at_limit[0] = tau_params[0] * omega.max() < 1e-6 * r_values.max()
    at_limit[1] = tau_params[1] < 1e-6 * r_values.max()
    for i, (lo, hi) in enumerate(tau_limits):
        log_tau, alpha = np.log10(tau_params[3 + 3 * i]), tau_params[4 + 3 * i]
        at_limit[2 + 3 * i] = r_values[i] < 1e-5 * r_values.max()
        at_limit[3 + 3 * i] = min(log_tau - lo, hi - log_tau) < 1e-3
        at_limit[4 + 3 * i] = min(alpha - ALPHA_MIN, ALPHA_MAX - alpha) < 1e-4

    jac = _model_jacobian(omega, tau_params, n_voigt) * weight[:, None]
    jac = np.vstack([jac.real, jac.imag])
    free = ~at_limit
    dof = jac.shape[0] - int(free.sum())
    covariance = np.full((len(names), len(names)), np.nan)
    if dof > 0 and free.any():
        sub = jac[:, free]
        norm = np.linalg.norm(sub, axis=0)
        norm[norm == 0] = 1.0
        _, s, vt = np.linalg.svd(sub / norm, full_matrices=False)
        if s[-1] > 1e-10 * s[0]:
            inverse = (vt.T / s ** 2) @ vt / np.outer(norm, norm)
            covariance[np.ix_(free, free)] = inverse * cost / dof
    err = np.sqrt(np.diag(covariance))

    stderr = err.copy()          # same layout as the returned parameters
    tau_rel_err = err[3::3] * np.log(10.0)
    for i in range(n_voigt):
        # ln Q = alpha ln tau - ln R, with the full covariance of the branch
        idx = 2 + 3 * i
        R, tau, alpha = tau_params[idx:idx + 3]
        gradient = np.array([-1.0 / R if R > 0 else 0.0,
                             alpha * np.log(10.0), np.log(tau)])
        used = free[idx:idx + 3]
        block = covariance[idx:idx + 3, idx:idx + 3][np.ix_(used, used)]
        g = gradient[used]
        variance = g @ block @ g if used.any() else np.nan
        stderr[idx + 1] = tau ** alpha / R * np.sqrt(variance) if R > 0 else np.nan

    messages = []
    stuck = [name for name, flag in zip(names, at_limit)
             if flag and name not in ("L",) and not name.startswith("a")]
    if stuck:
        messages.append("At a search limit, not determined by the data: "
                        + ", ".join(stuck) + ".")
    loose = [names[2 + 3 * i] for i in range(n_voigt)
             if free[2 + 3 * i] and not err[2 + 3 * i] <= 0.5 * r_values[i]]
    if loose:
        messages.append("Poorly determined (error above 50 %): "
                        + ", ".join(loose) + ". Consider fewer elements.")
    return {"stderr": stderr, "tau_rel_err": tau_rel_err,
            "at_limit": [n for n, flag in zip(names, at_limit) if flag],
            "warnings": messages}


def _convert_tau_to_Q(params_tau, n_voigt):
    """Convert branches from R, tau, alpha to R, Q, alpha with Q = tau^alpha / R."""
    params = np.array(params_tau, dtype=float)
    for i in range(n_voigt):
        R, tau, alpha = params_tau[2 + 3 * i:5 + 3 * i]
        params[3 + 3 * i] = tau ** alpha / R if R > 1e-15 else 1e-12
    return params


def _compute_fit_metrics(zreal, zimag, Z_fit, best_cost, n_params):
    """Fit quality in ohms (rmse, r2) and relative to |Z| (cost, bic)."""
    squared = (zreal - Z_fit.real) ** 2 + (zimag - Z_fit.imag) ** 2
    ss_res = np.sum(squared)
    ss_tot = np.sum((zreal - zreal.mean())**2 + (zimag - zimag.mean())**2)
    relative = np.sum(squared / np.maximum(zreal ** 2 + zimag ** 2, 1e-30))
    n_obs = 2 * len(zreal)
    return {"cost": best_cost, "rmse": np.sqrt(ss_res / len(zreal)),
            "rel_rmse_pct": 100.0 * np.sqrt(relative / len(zreal)),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
            "n_params": n_params, "ss_res": ss_res,
            "bic": n_obs * np.log(relative / n_obs + 1e-30)
                   + n_params * np.log(n_obs)}


def fit_eis(freq, zreal, zimag, n_voigt,
            maxiter=400, popsize=25, n_restarts=5, cancel=None):
    """Fit L + Rs + n_voigt x (R || CPE).

    popsize and n_restarts set how many starting points are screened and
    refined; maxiter limits the evaluations of each refinement.  cancel is an
    optional function; the fit stops with FitCancelled when it returns True.

    Returns params [L, Rs, R1, Q1, a1, ...] sorted by time constant, the fitted
    impedance, its base part, the branch impedances, and a metrics dictionary
    with standard errors ("stderr") and warnings.
    """
    freq, zreal, zimag = validate_spectrum(freq, zreal, zimag)
    return _fit_circuit(freq, zreal, zimag, n_voigt, maxiter, popsize,
                        n_restarts, cancel=cancel)


# ============================================================
# SECTION 8: Auto-scan best number of Voigt elements
# ============================================================

def _scan_sizes(freq, zreal, zimag, n_min, n_max, cancel, stop_early):
    """Fit increasing numbers of elements; optionally stop when BIC keeps rising."""
    n_max = min(n_max, (2 * len(freq) - 3) // 3)
    results = {}
    for n in range(n_min, max(n_min, n_max) + 1):
        params, Z_fit, Z_base, voigt_list, metrics = fit_eis(
            freq, zreal, zimag, n, n_restarts=4, cancel=cancel)
        results[n] = {"params": params, "Z_fit": Z_fit, "Z_base": Z_base,
                      "voigt_list": voigt_list, "metrics": metrics}
        print(f"    n={n:2d}  |  BIC = {metrics['bic']:+.2f}  |  "
              f"R^2 = {metrics['r2']:.6f}  |  "
              f"rel. RMSE = {metrics['rel_rmse_pct']:.3f} %")
        lowest = min(results, key=lambda k: results[k]["metrics"]["bic"])
        if stop_early and n - lowest >= 3:
            info("BIC has not improved for three sizes; stopping the scan.")
            break
    return results


def auto_scan_voigt(freq, zreal, zimag, n_min=1, n_max=10, cancel=None):
    """Choose the number of elements by BIC.

    Scores within 2 of the lowest are treated as equal; the smallest of these
    circuits is returned.
    """
    banner(f"AUTO-SCAN (BIC): {n_min} to {n_max} Voigt elements", C.HEADER)
    results = _scan_sizes(freq, zreal, zimag, n_min, n_max, cancel, True)
    lowest = min(r["metrics"]["bic"] for r in results.values())
    best_n = min(n for n, r in results.items()
                 if r["metrics"]["bic"] <= lowest + 2.0)
    success(f">>> Best model by BIC: {best_n} Voigt elements <<<")
    return best_n, results[best_n], results


def auto_best_r2(freq, zreal, zimag, n_min=1, n_max=10, cancel=None):
    """Choose the highest R^2.  This has no penalty for extra elements."""
    banner(f"AUTO (best R^2): {n_min} to {n_max} Voigt elements", C.HEADER)
    results = _scan_sizes(freq, zreal, zimag, n_min, n_max, cancel, False)
    best_n = max(results, key=lambda k: results[k]["metrics"]["r2"])
    success(f">>> Best model by R^2: {best_n} Voigt elements "
            f"(R^2 = {results[best_n]['metrics']['r2']:.8f}) <<<")
    warn("R^2 almost always favors more elements. Compare with the BIC scan.")
    return best_n, results[best_n], results


# ============================================================
# SECTION 9: Pretty-Print & Sort Parameters
# ============================================================

def sort_voigt_params(params, n_voigt):
    """Sort Voigt elements by ZARC time constant tau (ascending).

    The ZARC element Z = R / (1 + (jωτ)^α) with
    Q = τ^α / R  gives the correct inverse  τ = (R·Q)^(1/α).
    The simpler relation τ = R·Q holds only for α = 1.
    """
    voigt_blocks = []
    for i in range(n_voigt):
        idx = 2 + 3 * i
        R, Q, a = params[idx], params[idx + 1], params[idx + 2]
        tau = branch_tau(R, Q, a)
        voigt_blocks.append((tau, R, Q, a))
    voigt_blocks.sort(key=lambda x: x[0])
    new_params = list(params[:2])
    for _, R, Q, a in voigt_blocks:
        new_params.extend([R, Q, a])
    return np.array(new_params)


def relative_residuals(zreal, zimag, Z_fit):
    """Real and imaginary residuals in percent of the measured |Z|."""
    magnitude = np.maximum(np.hypot(zreal, zimag), 1e-15)
    return (100.0 * (zreal - Z_fit.real) / magnitude,
            100.0 * (zimag - Z_fit.imag) / magnitude)


def branch_tau(R, Q, alpha):
    """Time constant of an R || CPE branch: (R*Q)^(1/alpha)."""
    product = R * Q
    return product ** (1.0 / alpha) if product > 0 and alpha > 0 else 0.0


def format_params(params, n_voigt, metrics=None):
    """Format parameters for display, with standard errors if available."""
    stderr = (metrics or {}).get("stderr")

    def error(index, fmt):
        if stderr is None:
            return ""
        value = stderr[index]
        return f" \u00b1 {value:{fmt}}" if np.isfinite(value) else " (at limit)"

    lines = [
        f"  L   = {params[0]:.4e}{error(0, '.1e')} H",
        f"  Rs  = {params[1]:.6g}{error(1, '.2g')} Ohm",
    ]
    for i in range(n_voigt):
        idx = 2 + 3 * i
        R, Q, a = params[idx:idx + 3]
        tau = branch_tau(R, Q, a)
        f_char = 1.0 / (2.0 * np.pi * tau) if tau > 0 else np.inf
        lines.append(
            f"  R{i+1}  = {R:.6g}{error(idx, '.2g')} Ohm,  "
            f"Q{i+1} = {Q:.4e}{error(idx + 1, '.1e')},  "
            f"a{i+1} = {a:.4f}{error(idx + 2, '.1g')}  "
            f"(tau ~ {tau:.4e} s, f_c ~ {eng_str(f_char, 'Hz')})")
    return "\n".join(lines)


# ============================================================
# SECTION 10: Kramers-Kronig Validation (Extended Lin-KK)
# ============================================================
#
# The data are fitted with a model that always obeys the relations:
#   Z_KK(w) = R_inf + Sum_{k=1}^{M} R_k / (1 + jw*tau_k) + jw*L
# with fixed, log-spaced tau_k.  R_inf, R_k and L follow from linear least
# squares.  Structured residuals point to drift, nonlinearity or artifacts.
# A small residual alone does not prove that a measurement is valid.
#
# Schoenleber et al., Electrochim. Acta 2014, 131, 20.
# ============================================================

def _kk_build_matrix(omega, taus):
    """
    Build the 2N x (M+2) design matrix for the extended Lin-KK fit.

    Columns: [R_inf, R_1, R_2, ..., R_M, L]
    Rows:    [Zreal(w_1)..Zreal(w_N), Zimag(w_1)..Zimag(w_N)]
    """
    N = len(omega)
    M = len(taus)
    A = np.zeros((2 * N, M + 2))
    A[:N, 0] = 1.0
    wt = omega[:, None] * np.asarray(taus)[None, :]
    A[:N, 1:M + 1] = 1.0 / (1.0 + wt ** 2)
    A[N:, 1:M + 1] = -wt / (1.0 + wt ** 2)
    A[N:, M + 1] = omega
    return A


def _kk_fit_single(omega, zreal, zimag, n_rc):
    """
    Linear Kramers-Kronig fit with n_rc RC elements.

    Every row is weighted by 1/|Z|, the same measure the residuals are
    reported in.  Time constants are log-spaced over the measured range plus
    one decade on each side.

    Returns: coeffs, taus, Z_kk, res_real_pct, res_imag_pct, mean_res_pct
             coeffs = [R_inf, R_1..R_M, L]
    """
    N = len(omega)
    taus = np.logspace(-np.log10(omega.max()) - 1.0,
                       -np.log10(omega.min()) + 1.0, n_rc)
    A = _kk_build_matrix(omega, taus)
    Z_mag = np.maximum(np.hypot(zreal, zimag), 1e-15)
    weight = np.concatenate([1.0 / Z_mag, 1.0 / Z_mag])
    weighted = A * weight[:, None]
    scale = np.linalg.norm(weighted, axis=0)
    scale[scale == 0] = 1.0
    x, _, _, _ = np.linalg.lstsq(
        weighted / scale, np.concatenate([zreal, zimag]) * weight, rcond=None)
    x = x / scale

    fitted = A @ x
    Z_kk = fitted[:N] + 1j * fitted[N:]
    res_real_pct = 100.0 * (zreal - Z_kk.real) / Z_mag
    res_imag_pct = 100.0 * (zimag - Z_kk.imag) / Z_mag
    mean_res_pct = np.mean(np.hypot(res_real_pct, res_imag_pct))
    return x, taus, Z_kk, res_real_pct, res_imag_pct, mean_res_pct


def kramers_kronig_test(freq, zreal, zimag, limit_pct=1.0, cancel=None):
    """
    Linear Kramers-Kronig test with an automatic number of RC elements.

    M runs up to three elements per decade of time constants, enough to follow
    any smooth spectrum, and to at most two thirds of the N points.  The
    smallest M within 10 % of the lowest mean residual is used.

    Returns a dict with n_rc, R_coeffs, taus, Z_kk, res_real_pct,
    res_imag_pct, mean_res_pct, max_res_pct, max_res_freq, and passed
    (True if the mean residual is below limit_pct).
    """
    freq, zreal, zimag = validate_spectrum(freq, zreal, zimag)
    omega = 2.0 * np.pi * freq
    N = len(freq)
    decades = np.log10(freq.max() / freq.min()) + 2.0
    M_max = max(3, min(int(np.ceil(3 * decades)), 2 * N // 3))

    banner("KRAMERS-KRONIG VALIDATION (Lin-KK)", C.HEADER)
    info(f"Scanning M = 3 .. {M_max} RC elements ...")

    fits = []
    for m in range(3, M_max + 1):
        _check_cancel(cancel)
        fits.append((m,) + _kk_fit_single(omega, zreal, zimag, m))
    lowest = min(fit[6] for fit in fits)
    m, x, taus, Z_kk, res_real, res_imag, mean_res = next(
        fit for fit in fits if fit[6] <= max(1.1 * lowest, 0.01))
    total = np.hypot(res_real, res_imag)
    worst = int(np.argmax(total))
    result = {
        "n_rc": m, "R_coeffs": x, "taus": taus, "Z_kk": Z_kk,
        "res_real_pct": res_real, "res_imag_pct": res_imag,
        "mean_res_pct": mean_res, "max_res_pct": total[worst],
        "max_res_freq": freq[worst],
        "limit_pct": limit_pct, "passed": bool(mean_res < limit_pct),
    }
    status_color = C.GREEN if result["passed"] else C.RED
    print()
    print(f"  {status_color}{C.BOLD}KK Result: "
          f"{'PASS' if result['passed'] else 'FAIL'}  (M = {m} RC elements, "
          f"mean |res| = {mean_res:.4f} %, largest {total[worst]:.3f} % at "
          f"{eng_str(freq[worst], 'Hz')}){C.RESET}")
    if result["passed"]:
        success("KK residual criterion met; inspect residuals and measurement assumptions.")
    else:
        warn("Data may NOT be fully KK-compliant. Check residual plot.")
    return result


def format_kk_results(kk):
    """Format KK results for text output."""
    lines = [
        "  KK Method   : Lin-KK (extended tau + inductance, weighted by 1/|Z|)",
        f"  RC elements : {kk['n_rc']}",
        f"  Mean |res|  : {kk['mean_res_pct']:.4f} %",
    ]
    if "max_res_pct" in kk:
        lines.append(f"  Max |res|   : {kk['max_res_pct']:.4f} % at "
                     f"{eng_str(kk['max_res_freq'], 'Hz')}")
    lines.append(f"  Status      : {'PASS' if kk['passed'] else 'FAIL'}")
    return "\n".join(lines)


# ============================================================
# SECTION 11: Interactive Frequency Range Selection
# ============================================================

def _nyquist_sign(zimag, sign_conv):
    """Return y-values for Nyquist: -Zimag for negative convention."""
    return -zimag if sign_conv == "negative" else zimag


def select_frequency_range(freq, zreal, zimag, sign_conv, title_extra=""):
    """
    Show Nyquist plot; user clicks 2 points to define the frequency range.
    Frequency annotations use engineering notation.
    Returns boolean mask of selected indices.
    """
    y_nq = _nyquist_sign(zimag, sign_conv)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(zreal, y_nq, "o", ms=6, color="royalblue", picker=5)
    ax.set_xlabel("Z' (Ohm)", fontsize=12)
    ylabel = "-Z'' (Ohm)" if sign_conv == "negative" else "Z'' (Ohm)"
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(
        f"Click 2 points to select frequency range\n{title_extra}",
        fontsize=13, fontweight="bold")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3, ls="--")

    # Engineering-format axis ticks
    apply_eng_format(ax, "both")

    # Annotate every Nth point with freq in engineering notation
    step = max(1, len(freq) // 15)
    for i in range(0, len(freq), step):
        ax.annotate(
            eng_str(freq[i], "Hz"), (zreal[i], y_nq[i]),
            fontsize=7.5, color="dimgray", alpha=0.85,
            textcoords="offset points", xytext=(5, 5))

    instruction_text = ax.text(
        0.5, 0.02,
        "Click on the START point of your region of interest",
        transform=ax.transAxes, ha="center", fontsize=11,
        fontweight="bold", color="red",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                  alpha=0.9))

    fig.tight_layout()

    clicked_points = []

    def find_nearest(cx, cy):
        x_range = max(zreal.max() - zreal.min(), 1e-12)
        y_range = max(y_nq.max() - y_nq.min(), 1e-12)
        dist = ((zreal - cx) / x_range)**2 + ((y_nq - cy) / y_range)**2
        return np.argmin(dist)

    def on_click(event):
        if event.inaxes != ax or event.button != 1:
            return
        if len(clicked_points) >= 2:
            return

        idx = find_nearest(event.xdata, event.ydata)
        clicked_points.append(idx)

        color = "red" if len(clicked_points) == 1 else "green"
        label_txt = "START" if len(clicked_points) == 1 else "END"
        ax.plot(zreal[idx], y_nq[idx], "X", ms=15, color=color,
                markeredgecolor="black", markeredgewidth=1.5,
                label=f"{label_txt}: {eng_str(freq[idx], 'Hz')}",
                zorder=10)
        ax.legend(fontsize=8, loc="upper right", framealpha=0.8)

        if len(clicked_points) == 1:
            instruction_text.set_text(
                "Now click on the END point of your region")
            instruction_text.set_color("green")
            fig.canvas.draw_idle()
        elif len(clicked_points) == 2:
            idx1, idx2 = sorted(clicked_points)
            ax.plot(zreal[idx1:idx2+1], y_nq[idx1:idx2+1],
                    "o", ms=8, mfc="none", mec="lime", mew=2,
                    label="Selected region", zorder=6)
            instruction_text.set_text(
                "Region selected! Close this window to continue.")
            instruction_text.set_color("darkgreen")
            ax.legend(fontsize=8, loc="upper right", framealpha=0.8)
            fig.canvas.draw_idle()

    cid = fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show(block=True)
    fig.canvas.mpl_disconnect(cid)
    plt.close(fig)

    if len(clicked_points) < 2:
        warn("Less than 2 points clicked -- using all data.")
        return np.ones(len(freq), dtype=bool)

    idx1, idx2 = sorted(clicked_points)
    mask = np.zeros(len(freq), dtype=bool)
    mask[idx1:idx2+1] = True

    f_lo, f_hi = freq[mask].min(), freq[mask].max()
    success(f"Selected {mask.sum()} points: "
            f"{eng_str(f_lo, 'Hz')} - {eng_str(f_hi, 'Hz')}")
    return mask


# ============================================================
# SECTION 12: Plotting  (overlapping arcs)
# ============================================================
#
# Individual arcs are drawn using a *characteristic-
# frequency offset* so that convoluted (overlapping) arcs appear
# correctly on the Nyquist plot.
#
# For each Voigt element k (sorted by tau, smallest first):
#   offset_k = Rs + SUM_{j<k} Re( Z_j(omega_char_k) )
#
# where omega_char_k = 1/tau_k is the characteristic angular
# frequency of element k.  This evaluates how much each preceding
# arc has relaxed AT THE FREQUENCY WHERE ARC k PEAKS.
#
# Behaviour:
#   - Well-separated arcs (tau_k >> tau_{k-1}):
#       preceding arcs are fully relaxed at omega_char_k, so
#       Re(Z_j) ~ R_j  =>  offset reduces to Rs + SUM R_j
#       (the sequential DC offset).
#
#   - Overlapping arcs (tau_k ~ tau_{k-1}):
#       preceding arcs are only partially relaxed, so
#       Re(Z_j) < R_j  =>  offset is SMALLER, and the arcs
#       overlap on the Z' axis, matching the physical reality.
#
# Component offsets are a plotting convention; only the summed model
# is fitted to the impedance data.
# ============================================================

def _annotate_freq_on_nyquist(ax, freq, xvals, yvals, step=None):
    """Add engineering-format frequency annotations to a Nyquist plot."""
    if step is None:
        step = max(1, len(freq) // 12)
    for i in range(0, len(freq), step):
        ax.annotate(
            eng_str(freq[i], "Hz"), (xvals[i], yvals[i]),
            fontsize=7.5, color="dimgray", alpha=0.85,
            textcoords="offset points", xytext=(4, 4))


# ---- ECM Circuit Diagram Drawing Helpers ----

def _draw_inductor_coil(ax, x0, y0, width, amp, n_bumps, lw, color):
    """Draw inductor symbol as a series of bumps above the wire."""
    t = np.linspace(0, n_bumps * np.pi, n_bumps * 30 + 1)
    x_pts = x0 + (t / (n_bumps * np.pi)) * width
    y_pts = y0 + amp * np.abs(np.sin(t))
    ax.plot(x_pts, y_pts, '-', lw=lw, color=color, solid_capstyle='round')


def _draw_zigzag(ax, x0, y0, width, amp, n_teeth, lw, color):
    """Draw a zigzag (resistor) symbol."""
    flat = width * 0.12
    body = width - 2 * flat
    seg = body / (2 * n_teeth)

    pts_x = [x0, x0 + flat]
    pts_y = [y0, y0]
    for i in range(2 * n_teeth):
        pts_x.append(x0 + flat + (i + 0.5) * seg)
        pts_y.append(y0 + amp * (1 if i % 2 == 0 else -1))
    pts_x.extend([x0 + width - flat, x0 + width])
    pts_y.extend([y0, y0])
    ax.plot(pts_x, pts_y, '-', lw=lw, color=color, solid_capstyle='round')


def _draw_cpe_plates(ax, x_center, y0, gap_half, plate_h, lw, color):
    """Draw CPE symbol: two parallel plates, one tilted."""
    # Left plate (straight vertical)
    ax.plot([x_center - gap_half, x_center - gap_half],
            [y0 - plate_h, y0 + plate_h],
            '-', lw=lw + 0.8, color=color, solid_capstyle='butt')
    # Right plate (tilted for CPE)
    tilt = plate_h * 0.35
    ax.plot([x_center + gap_half, x_center + gap_half],
            [y0 - plate_h + tilt, y0 + plate_h - tilt],
            '-', lw=lw + 0.8, color=color, solid_capstyle='butt')


def _draw_ecm_circuit(ax, n_voigt, params, dark=False):
    """Draw the equivalent circuit diagram: L + Rs + N×(R‖CPE).

    Draws on the given axes with proper scaling for n_voigt elements.
    """
    ax.set_axis_off()

    # Layout constants
    wire_y = 0.50
    lead = 0.20
    L_w = 0.55
    Rs_w = 0.55
    V_w = 0.80          # total width per Voigt element
    gap = 0.18
    branch_dy = 0.24    # vertical offset for parallel branches
    lw = 1.6
    if dark:
        clr, blue, red, green = '#c9c9d8', '#7fc4f0', '#f1948a', '#73d99a'
    else:
        clr, blue, red, green = '#333333', '#1a5276', '#922B21', '#196F3D'

    total_w = (lead + L_w + gap + Rs_w
               + n_voigt * (gap + V_w) + gap + lead)

    ax.set_xlim(-0.08, total_w + 0.08)
    ax.set_ylim(0.05, 0.95)

    x = 0.0

    # ---- Start terminal ----
    ax.plot(x, wire_y, 'o', ms=5, color=clr, zorder=5)
    ax.plot([x, x + lead], [wire_y, wire_y], '-', lw=lw, color=clr)
    x += lead

    # ---- Inductor L ----
    _draw_inductor_coil(ax, x, wire_y, L_w, 0.065, 4, lw, clr)
    ax.text(x + L_w / 2, wire_y + 0.17, 'L', ha='center', va='bottom',
            fontsize=10, fontweight='bold', color=blue)
    ax.text(x + L_w / 2, wire_y - 0.13, eng_str(params[0], 'H'),
            ha='center', va='top', fontsize=8, color=blue,
            fontfamily='monospace')
    x += L_w

    # ---- Wire gap ----
    ax.plot([x, x + gap], [wire_y, wire_y], '-', lw=lw, color=clr)
    x += gap

    # ---- Rs resistor ----
    _draw_zigzag(ax, x, wire_y, Rs_w, 0.055, 5, lw, clr)
    ax.text(x + Rs_w / 2, wire_y + 0.16, 'Rs', ha='center', va='bottom',
            fontsize=10, fontweight='bold', color=red)
    ax.text(x + Rs_w / 2, wire_y - 0.13,
            eng_str(params[1], '\u03a9'),
            ha='center', va='top', fontsize=8, color=red,
            fontfamily='monospace')
    x += Rs_w

    # ---- Voigt elements ----
    for i in range(n_voigt):
        idx = 2 + 3 * i
        Ri = params[idx]
        Qi = params[idx + 1]
        ai = params[idx + 2]

        # Wire gap to junction
        ax.plot([x, x + gap], [wire_y, wire_y], '-', lw=lw, color=clr)
        x += gap

        jx_start = x
        jx_end = x + V_w
        y_top = wire_y + branch_dy
        y_bot = wire_y - branch_dy

        # Vertical junction lines (left & right)
        ax.plot([jx_start, jx_start], [y_bot, y_top],
                '-', lw=lw, color=clr)
        ax.plot([jx_end, jx_end], [y_bot, y_top],
                '-', lw=lw, color=clr)

        # ---- Top branch: Resistor Ri ----
        r_margin = 0.10
        r_w = V_w - 2 * r_margin
        ax.plot([jx_start, jx_start + r_margin], [y_top, y_top],
                '-', lw=lw, color=clr)
        _draw_zigzag(ax, jx_start + r_margin, y_top, r_w, 0.045, 4,
                     lw, blue)
        ax.plot([jx_end - r_margin, jx_end], [y_top, y_top],
                '-', lw=lw, color=clr)
        ax.text(jx_start + V_w / 2, y_top + 0.24,
                f'R{i+1}', ha='center', va='bottom',
                fontsize=9, fontweight='bold', color=blue)
        ax.text(jx_start + V_w / 2, y_top + 0.14,
                eng_str(Ri, '\u03a9'), ha='center', va='bottom',
                fontsize=7, color=blue, fontfamily='monospace')

        # ---- Bottom branch: CPE ----
        c_wire_l = V_w * 0.35
        c_wire_r = V_w * 0.35
        ax.plot([jx_start, jx_start + c_wire_l], [y_bot, y_bot],
                '-', lw=lw, color=clr)
        _draw_cpe_plates(ax, jx_start + V_w / 2, y_bot,
                         0.045, 0.065, lw, green)
        ax.plot([jx_end - c_wire_r, jx_end], [y_bot, y_bot],
                '-', lw=lw, color=clr)
        ax.text(jx_start + V_w / 2, y_bot - 0.18,
                f'CPE{i+1}', ha='center', va='top',
                fontsize=9, fontweight='bold', color=green)
        ax.text(jx_start + V_w / 2, y_bot - 0.28,
                f'Q={Qi:.1e}  \u03b1={ai:.3f}',
                ha='center', va='top', fontsize=6.5, color=green,
                fontfamily='monospace')

        x = jx_end

    # ---- End terminal ----
    ax.plot([x, x + gap + lead], [wire_y, wire_y], '-', lw=lw, color=clr)
    ax.plot(x + gap + lead, wire_y, 'o', ms=5, color=clr, zorder=5)


def plot_fit_with_components(freq, zreal, zimag, Z_fit, Z_base, voigt_list,
                             params, n_voigt, metrics, sign_conv,
                             kk_result=None, save_path=None,
                             data_file=None):
    """
    Extended figure with:
      Top row:      Settings table (left/center) + ECM circuit diagram (right)
      Middle row:   Nyquist (left) + Bode (right)
      Bottom row:   Circuit-model residuals (left) + KK residuals (right)
    Left-aligned suptitle.
    """
    omega = 2.0 * np.pi * freq
    colors = plt.cm.tab10(np.linspace(0, 0.7, max(n_voigt, 1)))
    has_kk = kk_result is not None

    # ---- Adaptive figure size (fits 2K 24" screen) ----
    fig_w = max(19, 17 + n_voigt * 1.0)
    fig_h = 10.5
    fig = plt.figure(figsize=(fig_w, fig_h))

    gs = GridSpec(3, 2, figure=fig,
                  height_ratios=[0.45, 1.3, 0.7],
                  hspace=0.35, wspace=0.28)

    # ---- Centered suptitle (includes data file name if provided) ----
    _title_file = ''
    if data_file:
        _title_file = f'\n{os.path.basename(data_file)}'
    fig.suptitle(
        f"ECM Fit Results \u2014 L + Rs + {n_voigt}\u00d7(R\u2016CPE)"
        f"{_title_file}",
        fontsize=14, fontweight='bold',
        x=0.50, ha='center', va='top')

    # ---- Top-left: Settings table ----
    ax_tbl = fig.add_subplot(gs[0, 0])
    ax_tbl.set_axis_off()

    # Build table data
    tbl_data = [
        ['Model',          f'L + Rs + {n_voigt}\u00d7(R\u2016CPE)'],
        ['Voigt elements', f'{n_voigt}'],
        ['Parameters',     f'{metrics["n_params"]}'],
        ['Data points',    f'{len(freq)}'],
        ['Freq. range',    f'{eng_str(freq.min(), "Hz")} \u2013 '
                           f'{eng_str(freq.max(), "Hz")}'],
        ['RMSE',           eng_str(metrics["rmse"], "\u03a9")],
        ['R\u00b2',        f'{metrics["r2"]:.6f}'],
    ]
    if 'bic' in metrics:
        tbl_data.append(['BIC', f'{metrics["bic"]:.2f}'])
    if has_kk:
        kk_status = 'PASS' if kk_result['passed'] else 'FAIL'
        tbl_data.append(['KK status',
                         f'{kk_status}  (M={kk_result["n_rc"]}, '
                         f'res={kk_result["mean_res_pct"]:.3f}%)'])

    tbl = ax_tbl.table(
        cellText=tbl_data,
        colLabels=['Setting', 'Value'],
        cellLoc='center', colLoc='center',
        loc='center',
        colWidths=[0.38, 0.58])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.35)

    # Style the table
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor('#cccccc')
        if row == 0:
            cell.set_facecolor('#2c3e50')
            cell.set_text_props(color='white', fontweight='bold',
                                fontsize=9)
        elif row % 2 == 0:
            cell.set_facecolor('#f2f3f4')
        else:
            cell.set_facecolor('#ffffff')
        if col == 0 and row > 0:
            cell.set_text_props(fontweight='bold', fontsize=8)

    # (no separate title — column headers "Setting"/"Value" are enough)

    # ---- Top-right: ECM circuit diagram ----
    ax_circ = fig.add_subplot(gs[0, 1])
    _draw_ecm_circuit(ax_circ, n_voigt, params)
    # (no subtitle — the circuit diagram is self-explanatory)

    # ---- Existing 4 subplots (unchanged content) ----
    ax1 = fig.add_subplot(gs[1, 0])   # Nyquist
    ax2 = fig.add_subplot(gs[1, 1])   # Bode
    ax3 = fig.add_subplot(gs[2, 0])   # Circuit residuals
    ax4 = fig.add_subplot(gs[2, 1])   # KK residuals

    # ---- 1) Nyquist ----
    y_meas = _nyquist_sign(zimag, sign_conv)
    y_fit = _nyquist_sign(Z_fit.imag, sign_conv)

    ax1.plot(zreal, y_meas, "o", ms=6, mfc="none", mec="dimgray",
             mew=1.5, label="Measured", zorder=2, alpha=0.85)
    ax1.plot(Z_fit.real, y_fit, "-", lw=3, color="black",
             label="Circuit Fit", zorder=5)

    # KK fit on Nyquist
    if has_kk:
        y_kk = _nyquist_sign(kk_result["Z_kk"].imag, sign_conv)
        ax1.plot(kk_result["Z_kk"].real, y_kk, "--", lw=2,
                 color="magenta",
                 label=f"KK Fit (M={kk_result['n_rc']})",
                 zorder=4, alpha=0.8)

    # ---- Individual arcs with characteristic-frequency offset ----
    # Dense frequency sweep for smooth arc curves
    omega_fine = np.logspace(
        np.log10(omega.min()), np.log10(omega.max()), 500)
    zreal_lo = zreal.min()
    zreal_hi = zreal.max()

    # Pre-compute each Voigt element's dense impedance and tau
    arc_data = []
    for i in range(n_voigt):
        idx = 2 + 3 * i
        Ri = params[idx]
        Qi = params[idx + 1]
        ai = params[idx + 2]
        tau_i = branch_tau(Ri, Qi, ai)
        Zv_fine = Z_voigt(omega_fine, Ri, Qi, ai)
        arc_data.append((Ri, Qi, ai, tau_i, Zv_fine))

    # Draw each arc with its characteristic-frequency offset
    Rs = params[1]
    for i in range(n_voigt):
        Ri, Qi, ai, tau_i, Zv_fine_i = arc_data[i]

        # Characteristic angular frequency for this arc
        omega_char_i = (1.0 / tau_i) if tau_i > 1e-30 else omega_fine[0]

        # Offset = Rs + cumulative real impedance of all preceding
        # arcs evaluated at THIS arc's characteristic frequency.
        real_offset = Rs
        for j in range(i):
            Rj, Qj, aj, _, _ = arc_data[j]
            Zj_at_char = Z_voigt(np.array([omega_char_i]), Rj, Qj, aj)
            real_offset += Zj_at_char.real[0]

        # Arc curve: individual semicircle at the computed offset
        x_arc = real_offset + Zv_fine_i.real
        y_arc = _nyquist_sign(Zv_fine_i.imag, sign_conv)

        # Clip arcs so they don't extend beyond the measured data range
        arc_mask = (x_arc >= zreal_lo) & (x_arc <= zreal_hi)
        xm = x_arc[arc_mask]
        ym = y_arc[arc_mask]

        # Semi-transparent fill to visualise overlap zones
        if len(xm) > 2:
            ax1.fill_between(xm, 0, ym, color=colors[i], alpha=0.10,
                             zorder=1)
        ax1.plot(xm, ym, "--", lw=1.5, color=colors[i],
                 label=f"R{i+1} = {eng_str(Ri, 'Ohm')}, a = {ai:.3f}",
                 zorder=3, alpha=0.85)

    # Frequency annotations on Nyquist
    _annotate_freq_on_nyquist(ax1, freq, zreal, y_meas)

    ylabel_nq = "-Z'' (Ohm)" if sign_conv == "negative" else "Z'' (Ohm)"
    ax1.set_xlabel("Z' (Ohm)", fontsize=11)
    ax1.set_ylabel(ylabel_nq, fontsize=11)
    ax1.set_title(f"Nyquist - L+Rs+{n_voigt}x(R||CPE)",
                  fontsize=11, fontweight="bold")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.grid(True, alpha=0.3, ls="--")
    ax1.legend(fontsize=8, loc="upper right", framealpha=0.8)
    apply_eng_format(ax1, "both")

    # Lock axes to measured data range
    x_pad = (zreal.max() - zreal.min()) * 0.05 + 1e-9
    y_pad = (y_meas.max() - y_meas.min()) * 0.05 + 1e-9
    ax1.set_xlim(zreal.min() - x_pad, zreal.max() + x_pad)
    ax1.set_ylim(y_meas.min() - y_pad, y_meas.max() + y_pad)

    # Parameter text box
    txt = format_params(params, n_voigt, metrics)
    txt += f"\n\n  RMSE = {metrics['rmse']:.4e} Ohm"
    txt += f"\n  R^2  = {metrics['r2']:.6f}"
    if "bic" in metrics:
        txt += f"\n  BIC  = {metrics['bic']:.2f}"
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.85)
    ax1.text(0.02, 0.98, txt, transform=ax1.transAxes, fontsize=6,
             verticalalignment="top", fontfamily="monospace", bbox=props)

    # ---- 2) Bode ----
    Zmod_m = np.sqrt(zreal**2 + zimag**2)
    Zph_m = np.degrees(np.arctan2(zimag, zreal))
    Zmod_f = np.abs(Z_fit)
    Zph_f = np.degrees(np.arctan2(Z_fit.imag, Z_fit.real))

    ax2.set_xlabel("Frequency (Hz)", fontsize=11)
    ax2.set_xscale("log")
    ax2.set_ylabel("|Z| (Ohm)", fontsize=11, color="tab:blue")
    ax2.loglog(freq, Zmod_m, "o", ms=4, color="tab:blue",
               label="|Z| meas", alpha=0.6)
    ax2.loglog(freq, Zmod_f, "-", lw=2.5, color="navy",
               label="|Z| circuit fit")
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    if has_kk:
        Zmod_kk = np.abs(kk_result["Z_kk"])
        ax2.loglog(freq, Zmod_kk, "--", lw=1.5, color="magenta",
                   label=f"|Z| KK (M={kk_result['n_rc']})", alpha=0.8)

    ax2b = ax2.twinx()
    ax2b.set_ylabel("Phase (deg)", fontsize=11, color="tab:red")
    ax2b.semilogx(freq, Zph_m, "s", ms=3, color="tab:red",
                  label="Phase meas", alpha=0.6)
    ax2b.semilogx(freq, Zph_f, "-", lw=2.5, color="darkred",
                  label="Phase circuit")
    if has_kk:
        Zph_kk = np.degrees(np.arctan2(kk_result["Z_kk"].imag,
                                       kk_result["Z_kk"].real))
        ax2b.semilogx(freq, Zph_kk, "--", lw=1.5, color="orchid",
                       label="Phase KK", alpha=0.8)
    ax2b.tick_params(axis="y", labelcolor="tab:red")

    ax2.set_title("Bode Plot", fontsize=11, fontweight="bold")
    ax2.grid(True, alpha=0.3, ls="--")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8, framealpha=0.8)
    apply_eng_format(ax2, "x")
    apply_eng_format(ax2, "y")

    # ---- 3) Circuit-model residuals ----
    res_real, res_imag = relative_residuals(zreal, zimag, Z_fit)
    ax3.semilogx(freq, res_real, "o-", ms=3, color="steelblue",
                 label="Zreal res. %")
    ax3.semilogx(freq, res_imag, "s-", ms=3, color="tomato",
                 label="Zimag res. %")
    ax3.axhline(0, color="black", lw=0.8, ls="--")
    ax3.set_xlabel("Frequency (Hz)", fontsize=11)
    ax3.set_ylabel("Relative Residual (%)", fontsize=11)
    ax3.set_title("Circuit Fit Residuals", fontsize=11, fontweight="bold")
    ax3.legend(fontsize=8, loc="upper right", framealpha=0.8)
    ax3.grid(True, alpha=0.3, ls="--")
    apply_eng_format(ax3, "x")

    # ---- 4) KK residuals (%) ----
    if has_kk:
        ax4.semilogx(freq, kk_result["res_real_pct"], "o-", ms=3,
                      color="steelblue", label="KK Zreal res. %")
        ax4.semilogx(freq, kk_result["res_imag_pct"], "s-", ms=3,
                      color="tomato", label="KK Zimag res. %")
        ax4.axhline(0, color="black", lw=0.8, ls="--")
        ax4.axhline(1.0, color="gray", lw=0.6, ls=":", alpha=0.5)
        ax4.axhline(-1.0, color="gray", lw=0.6, ls=":", alpha=0.5)
        status_txt = ("PASS" if kk_result["passed"] else "FAIL")
        status_clr = "green" if kk_result["passed"] else "red"
        ax4.text(0.98, 0.98,
                 f"KK: {status_txt}\nM={kk_result['n_rc']}\n"
                 f"mean |res|={kk_result['mean_res_pct']:.3f}%\n"
                 f"max |res|={kk_result['max_res_pct']:.3f}%",
                 transform=ax4.transAxes, fontsize=7,
                 ha="right", va="top",
                 color=status_clr, fontweight="bold",
                 bbox=dict(boxstyle="round", facecolor="white",
                           alpha=0.8))
    else:
        ax4.text(0.5, 0.5, "No KK data", transform=ax4.transAxes,
                 ha="center", va="center", fontsize=12, color="gray")
    ax4.set_xlabel("Frequency (Hz)", fontsize=11)
    ax4.set_ylabel("Relative Residual (%)", fontsize=11)
    ax4.set_title("KK Residuals", fontsize=11, fontweight="bold")
    ax4.legend(fontsize=8, loc="upper right", framealpha=0.8)
    ax4.grid(True, alpha=0.3, ls="--")
    apply_eng_format(ax4, "x")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        success(f"Plot saved to: {save_path}")

    plt.show(block=True)
    plt.close(fig)


# ============================================================
# SECTION 13: CSV Export
# ============================================================

def export_csv(filepath, freq, zreal, zimag, Z_fit, params, n_voigt,
               metrics, kk_result=None):
    """Export measured, fitted, and KK data to CSV."""
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"# EIS Fitter {__version__} - Fit Results"])
        w.writerow([f"# Model: L + Rs + {n_voigt}x(R||CPE)"])
        for line in format_params(params, n_voigt, metrics).split("\n"):
            w.writerow(["# " + line.strip().replace("\u00b1", "+/-")])
        w.writerow([f"# RMSE = {metrics['rmse']:.6e} Ohm"])
        w.writerow([f"# R^2  = {metrics['r2']:.6f}"])
        for message in metrics.get("warnings", []):
            w.writerow([f"# Note: {message}"])
        if "bic" in metrics:
            w.writerow([f"# BIC  = {metrics['bic']:.2f}"])
        if kk_result:
            w.writerow([f"# KK: M={kk_result['n_rc']}, "
                         f"mean_res={kk_result['mean_res_pct']:.4f}%, "
                         f"{'PASS' if kk_result['passed'] else 'FAIL'}"])
        w.writerow([])

        header = ["Freq_Hz", "Zreal_meas", "Zimag_meas",
                   "Zreal_fit", "Zimag_fit",
                   "Residual_real", "Residual_imag"]
        if kk_result:
            header += ["Zreal_KK", "Zimag_KK",
                       "KK_res_real_%", "KK_res_imag_%"]
        w.writerow(header)

        for i in range(len(freq)):
            row = [
                f"{freq[i]:.6e}", f"{zreal[i]:.6e}", f"{zimag[i]:.6e}",
                f"{Z_fit.real[i]:.6e}", f"{Z_fit.imag[i]:.6e}",
                f"{zreal[i] - Z_fit.real[i]:.6e}",
                f"{zimag[i] - Z_fit.imag[i]:.6e}",
            ]
            if kk_result:
                row += [
                    f"{kk_result['Z_kk'].real[i]:.6e}",
                    f"{kk_result['Z_kk'].imag[i]:.6e}",
                    f"{kk_result['res_real_pct'][i]:.4f}",
                    f"{kk_result['res_imag_pct'][i]:.4f}",
                ]
            w.writerow(row)
    success(f"CSV exported to: {filepath}")


# ============================================================
# SECTION 14: Save text results
# ============================================================

def save_results_txt(filepath, chosen_file, freq, params, n_voigt,
                     metrics, kk_result=None):
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"EIS Fitter {__version__} - FIT RESULTS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Data file  : {display_path(chosen_file, '.')}\n")
        f.write(f"Model      : L + Rs + {n_voigt}x(R||CPE)\n")
        f.write(f"Data points: {len(freq)}\n")
        f.write(f"Freq range : {eng_str(freq.min(), 'Hz')} - "
                f"{eng_str(freq.max(), 'Hz')}\n\n")
        f.write("PARAMETERS (sorted by time constant):\n")
        f.write(format_params(params, n_voigt, metrics) + "\n\n")
        f.write(f"RMSE = {metrics['rmse']:.6e} Ohm\n")
        if "rel_rmse_pct" in metrics:
            f.write(f"Relative RMSE = {metrics['rel_rmse_pct']:.3f} % of |Z|\n")
        f.write(f"R^2  = {metrics['r2']:.6f}\n")
        if "bic" in metrics:
            f.write(f"BIC  = {metrics['bic']:.2f}\n")
        if "stderr" in metrics:
            f.write("\nErrors are standard errors for this circuit; they do not "
                    "include model error.\n")
        for message in metrics.get("warnings", []):
            f.write(f"Note: {message}\n")
        if kk_result:
            f.write("\n" + "-" * 40 + "\n")
            f.write("KRAMERS-KRONIG VALIDATION:\n")
            f.write(format_kk_results(kk_result) + "\n")
        f.write("=" * 60 + "\n")
    success(f"Results saved to: {filepath}")


# ============================================================
# SECTION 15: Persistent Fit Log (includes KK)
# ============================================================

def log_fit_action(log_path, chosen_file, method_label, params, n_voigt,
                   metrics, kk_result=None):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("-" * 70 + "\n")
        f.write(f"[{now}]\n")
        f.write(f"File   : {display_path(chosen_file, '.')}\n")
        f.write(f"Method : {method_label}\n")
        f.write(f"Model  : L + Rs + {n_voigt}x(R||CPE)\n")
        f.write(format_params(params, n_voigt, metrics) + "\n")
        f.write(f"  RMSE = {metrics['rmse']:.6e} Ohm\n")
        f.write(f"  R^2  = {metrics['r2']:.6f}\n")
        if "bic" in metrics:
            f.write(f"  BIC  = {metrics['bic']:.2f}\n")
        if kk_result:
            f.write("  --- Kramers-Kronig ---\n")
            f.write(format_kk_results(kk_result) + "\n")
        f.write("\n")
    info(f"Logged to: {log_path}")


def log_kk_standalone(log_path, chosen_file, kk_result, freq):
    """Log a standalone KK validation entry (before circuit fitting)."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("-" * 70 + "\n")
        f.write(f"[{now}]\n")
        f.write(f"File   : {display_path(chosen_file, '.')}\n")
        f.write("Method : Kramers-Kronig validation (Lin-KK, extended)\n")
        f.write(f"Freq   : {eng_str(freq.min(), 'Hz')} - "
                f"{eng_str(freq.max(), 'Hz')}  ({len(freq)} pts)\n")
        f.write(format_kk_results(kk_result) + "\n")
        f.write("\n")
    info(f"KK result logged to: {log_path}")


# ============================================================
# SECTION 15.5: DRT Analysis (Distribution of Relaxation Times)
# ============================================================
#
#   Z(f) = R_inf + j*omega*L + integral gamma(log10 tau)
#          / (1 + j*2*pi*f*tau) d(log10 tau)
#
# gamma is a sum of overlapping Gaussian basis functions.  Their
# coefficients are found with Tikhonov regularization and, by default,
# are not allowed to be negative.  Definitions follow DRTtools:
#   - width of a basis function: FWHM = grid spacing / FWHM coefficient
#   - lambda by GCV, modified GCV (mGCV), or the L-curve
#
# Wan et al., Electrochim. Acta 2015, 184, 483.
# Maradesa et al., J. Electrochem. Soc. 2023, 170, 030502.
# ============================================================

LOG_LAMBDA_RANGE = (-7.0, 2.0)


def _rbf_epsilon(delta, fwhm_coeff):
    """Shape factor of a Gaussian with FWHM = delta / fwhm_coeff."""
    return 2.0 * np.sqrt(np.log(2.0)) * fwhm_coeff / delta


def _build_drt_A_matrix(omega, log_tau_grid, epsilon):
    """
    Integrals of every basis function with the real and imaginary kernel:
      A_re[n, m] = integral phi_m / (1 + (omega_n*tau)^2) d(log10 tau)
      A_im[n, m] = integral phi_m * (-omega_n*tau) / (1 + (omega_n*tau)^2)
    evaluated with the trapezoidal rule on a fine grid.
    """
    delta = log_tau_grid[1] - log_tau_grid[0]
    # Beyond 4/epsilon a Gaussian has dropped to 1e-7 of its height.
    pad = 4.0 / epsilon
    step = min(delta / 4.0, 1.0 / (4.0 * epsilon))
    span = log_tau_grid[-1] - log_tau_grid[0] + 2.0 * pad
    fine = np.linspace(log_tau_grid[0] - pad, log_tau_grid[-1] + pad,
                       int(np.ceil(span / step)) + 1)
    weights = np.full(len(fine), fine[1] - fine[0])
    weights[[0, -1]] /= 2.0
    phi = np.exp(-(epsilon * (fine[None, :] - log_tau_grid[:, None])) ** 2)
    phi_w = (phi * weights).T
    wt = omega[:, None] * 10.0 ** fine[None, :]
    return (1.0 / (1.0 + wt ** 2)) @ phi_w, (-wt / (1.0 + wt ** 2)) @ phi_w


def _build_L_matrix(n, order=2):
    """Finite-difference matrix of the given order."""
    if order not in (1, 2):
        raise ValueError("Derivative order must be 1 or 2.")
    return np.diff(np.eye(n), n=order, axis=0)


def _solve_tikhonov(A, b, L, lam, non_negative=True):
    """
    Minimize ||A x - b||^2 + lam * ||L x||^2, with x >= 0 if requested.

    Both problems are solved as one stacked least-squares system, which avoids
    squaring the condition number of A.
    """
    stacked = np.vstack([A, np.sqrt(lam) * L])
    target = np.concatenate([b, np.zeros(L.shape[0])])
    scale = np.linalg.norm(stacked, axis=0)
    scale[scale == 0] = 1.0
    if non_negative:
        try:
            x, _ = nnls(stacked / scale, target, maxiter=30 * stacked.shape[1])
        except RuntimeError:
            x = lsq_linear(stacked / scale, target, bounds=(0, np.inf)).x
    else:
        x = np.linalg.lstsq(stacked / scale, target, rcond=None)[0]
    return x / scale


def _hat_trace_and_rss(A, b, L, lam):
    """Trace of the smoothing matrix and residual sum of squares."""
    stacked = np.vstack([A, np.sqrt(lam) * L])
    q, _ = np.linalg.qr(stacked)
    q_data = q[:A.shape[0]]
    residual = b - q_data @ (q_data.T @ b)
    return np.sum(q_data ** 2), np.sum(residual ** 2)


def _compute_gcv(A, b, L, lam, rho=1.0):
    """GCV score; rho > 1 gives the modified GCV, which penalizes roughness more."""
    n = A.shape[0]
    trace, rss = _hat_trace_and_rss(A, b, L, lam)
    remaining = n - rho * trace
    if remaining <= 0:
        return np.inf
    return (rss / n) / (remaining / n) ** 2


def _select_lambda_gcv(A, b, L, method="mGCV"):
    """Minimize the GCV or mGCV score over lambda."""
    rho = 1.0
    if method == "mGCV":
        rho = 1.3 if A.shape[0] < 50 else 2.0
    lo, hi = LOG_LAMBDA_RANGE

    def score(log_lam):
        return _compute_gcv(A, b, L, 10.0 ** log_lam, rho)

    grid = np.linspace(lo, hi, 37)
    scores = np.array([score(value) for value in grid])
    if not np.isfinite(scores).any():
        warn(f"{method} found no valid lambda; using 1e-3.")
        return 1e-3
    best = int(np.argmin(scores))
    step = grid[1] - grid[0]
    refined = minimize_scalar(
        score, method="bounded", options={"xatol": 1e-2},
        bounds=(max(lo, grid[best] - step), min(hi, grid[best] + step)))
    log_lam = refined.x if refined.fun <= scores[best] else grid[best]
    if best in (0, len(grid) - 1):
        warn(f"{method} stopped at the edge of the lambda range. "
             "Compare with a custom lambda.")
    return 10.0 ** log_lam


def _select_lambda_lcurve(A, b, L, n_points=60):
    """Corner of the L-curve: largest positive curvature."""
    log_lams = np.linspace(*LOG_LAMBDA_RANGE, n_points)
    rho_vals, eta_vals = [], []
    for log_lam in log_lams:
        x = _solve_tikhonov(A, b, L, 10.0 ** log_lam, non_negative=False)
        rho_vals.append(np.log10(np.linalg.norm(b - A @ x) + 1e-30))
        eta_vals.append(np.log10(np.linalg.norm(L @ x) + 1e-30))
    dr, de = np.gradient(rho_vals), np.gradient(eta_vals)
    curvature = ((dr * np.gradient(de) - de * np.gradient(dr))
                 / np.maximum(dr ** 2 + de ** 2, 1e-30) ** 1.5)
    return 10.0 ** log_lams[int(np.argmax(curvature[2:-2])) + 2]


def compute_drt(freq, zreal, zimag,
                lambda_reg=1e-3, lambda_method="custom",
                rbf_type="gaussian", fwhm_coeff=0.5,
                reg_order=2, data_use="combined",
                inductance_mode="auto",
                non_negative=True):
    """
    Distribution of relaxation times with Tikhonov regularization.

    Parameters
    ----------
    freq, zreal, zimag : 1-D arrays
        Frequency (Hz) and impedance (Ohm), Zimag negative if capacitive.
    lambda_reg : float
        Regularization parameter for lambda_method='custom'.
    lambda_method : str
        'custom', 'GCV', 'mGCV', or 'LC' (L-curve).
    fwhm_coeff : float
        Width of the basis functions: FWHM = grid spacing / fwhm_coeff.
        Values above 1 leave gaps between the basis functions.
    reg_order : int
        Order (1 or 2) of the penalized difference.
    data_use : str
        'combined', 'real', or 'imaginary'.
    inductance_mode : str
        'with' or 'without' a series inductance, or 'auto': with it only if
        the data contain clearly inductive points (phase above +3 degrees).
        A term that the data do not need makes R_inf less certain.
    non_negative : bool
        Keep the distribution, R_inf and L at or above zero.

    Returns
    -------
    dict with the distribution gamma (Ohm per decade of tau) on log_tau / tau,
    the basis coefficients, R_inf, L_ind, R_pol (integral of gamma), Z_fit,
    rmse, r2, lambda_used, and the settings.
    """
    freq, zreal, zimag = validate_spectrum(freq, zreal, zimag)
    if rbf_type != "gaussian":
        raise ValueError("Only the 'gaussian' basis is available.")
    if not 0.05 <= fwhm_coeff <= 2.0:
        raise ValueError("fwhm_coeff must be between 0.05 and 2.")
    if data_use not in ("combined", "real", "imaginary"):
        raise ValueError(f"Unknown data_use: {data_use}")
    if lambda_method not in ("custom", "GCV", "mGCV", "LC"):
        raise ValueError(f"Unknown lambda_method: {lambda_method}")
    if inductance_mode not in ("auto", "with", "without"):
        raise ValueError(f"Unknown inductance_mode: {inductance_mode}")
    if inductance_mode == "auto":
        # 5 % of |Z| is a phase of about +3 degrees, clear of ordinary noise.
        inductive = zimag > 0.05 * np.hypot(zreal, zimag)
        inductance_mode = "with" if inductive.any() else "without"
    omega = 2.0 * np.pi * freq
    N = len(freq)

    n_tau = max(2 * N, 80)
    log_tau = np.linspace(-np.log10(omega.max()) - 1.0,
                          -np.log10(omega.min()) + 1.0, n_tau)
    delta = log_tau[1] - log_tau[0]
    epsilon = _rbf_epsilon(delta, fwhm_coeff)
    A_re, A_im = _build_drt_A_matrix(omega, log_tau, epsilon)

    # Extra columns: series resistance (real part) and inductance (imaginary).
    use_real = data_use in ("combined", "real")
    use_imag = data_use in ("combined", "imaginary")
    has_R = use_real
    has_L = inductance_mode == "with" and use_imag
    parts, targets = [], []
    zeros, ones = np.zeros((N, 1)), np.ones((N, 1))
    if use_real:
        parts.append(np.hstack([A_re] + [ones] * has_R + [zeros] * has_L))
        targets.append(zreal)
    if use_imag:
        parts.append(np.hstack([A_im] + [zeros] * has_R
                               + [omega[:, None]] * has_L))
        targets.append(zimag)
    A = np.vstack(parts)
    b = np.concatenate(targets)
    L_matrix = np.zeros((n_tau - reg_order, A.shape[1]))
    L_matrix[:, :n_tau] = _build_L_matrix(n_tau, reg_order)

    if lambda_method == "custom":
        if not lambda_reg > 0:
            raise ValueError("lambda must be positive.")
        lam = float(lambda_reg)
    elif lambda_method == "LC":
        lam = _select_lambda_lcurve(A, b, L_matrix)
    else:
        lam = _select_lambda_gcv(A, b, L_matrix, lambda_method)

    # One joint problem: distribution, series resistance and inductance.
    x = _solve_tikhonov(A, b, L_matrix, lam, non_negative)
    coefficients = x[:n_tau]
    R_inf = float(x[n_tau]) if has_R else 0.0
    L_ind = float(x[-1]) if has_L else 0.0

    basis = np.exp(-(epsilon * (log_tau[:, None] - log_tau[None, :])) ** 2)
    gamma = basis @ coefficients
    R_pol = float(np.sum(coefficients) * np.sqrt(np.pi) / epsilon)

    Z_fit = (A_re @ coefficients + R_inf
             + 1j * (A_im @ coefficients + omega * L_ind))
    # Imaginary data cannot fix the series resistance: compare that part only.
    squared = ((zreal - Z_fit.real) ** 2 * use_real
               + (zimag - Z_fit.imag) ** 2 * use_imag)
    total = (np.sum((zreal - zreal.mean()) ** 2) * use_real
             + np.sum((zimag - zimag.mean()) ** 2) * use_imag)
    rmse = np.sqrt(np.sum(squared) / N)
    r2 = 1.0 - np.sum(squared) / total if total > 0 else 0.0

    result = {
        "gamma": gamma, "coefficients": coefficients,
        "log_tau": log_tau, "tau": 10.0 ** log_tau,
        "tau_range": (1.0 / omega.max(), 1.0 / omega.min()),
        "R_inf": R_inf, "L_ind": L_ind, "R_pol": R_pol,
        "Z_fit": Z_fit, "rmse": rmse, "r2": r2,
        "lambda_used": lam, "lambda_method": lambda_method,
        "reg_order": reg_order, "data_use": data_use,
        "rbf_type": rbf_type, "fwhm_coeff": fwhm_coeff,
        "inductance": inductance_mode, "non_negative": non_negative,
    }
    success(f"DRT computed: R_inf = {R_inf:.4e} Ohm, "
            f"R_pol = {R_pol:.4e} Ohm, lambda = {lam:.2e}")
    info(f"  RMSE = {rmse:.4e} Ohm,  R^2 = {r2:.6f}")
    return result


def find_drt_peaks(drt_result):
    """Peaks of the distribution, each with the resistance under it.

    The resistance is the integral of gamma between the neighboring minima.
    Returns a list of dicts with index, tau, freq, gamma, resistance, and
    measured (False if the peak lies outside the measured frequencies).
    """
    gamma, log_tau = drt_result["gamma"], drt_result["log_tau"]
    tau_lo, tau_hi = drt_result["tau_range"]
    if not gamma.max() > 0:
        return []
    found, _ = find_peaks(gamma, height=0.02 * gamma.max(), distance=3,
                          prominence=0.01 * gamma.max())
    edges = [0]
    edges += [a + int(np.argmin(gamma[a:b + 1])) for a, b in zip(found, found[1:])]
    edges.append(len(gamma) - 1)
    return [{"index": int(p), "tau": 10.0 ** log_tau[p],
             "freq": 1.0 / (2.0 * np.pi * 10.0 ** log_tau[p]),
             "gamma": gamma[p],
             "measured": bool(tau_lo <= 10.0 ** log_tau[p] <= tau_hi),
             "resistance": float(trapezoid(gamma[lo:hi + 1], log_tau[lo:hi + 1]))}
            for p, lo, hi in zip(found, edges, edges[1:])]


def _prompt_drt_parameters():
    """Interactive terminal prompts for DRT analysis settings."""
    banner("DRT ANALYSIS PARAMETERS", C.HEADER)

    # 1) Regularisation parameter selection method
    print(f"\n  {C.BOLD}Regularisation parameter selection:{C.RESET}")
    print("    [1] Custom lambda (manual)")
    print("    [2] GCV  (generalised cross-validation)")
    print("    [3] mGCV (modified GCV, recommended)")
    print("    [4] LC   (L-curve)")
    lam_choice = input(f"  {C.BOLD}  Choice [3]: {C.RESET}").strip()
    lam_methods = {"1": "custom", "2": "GCV", "3": "mGCV", "4": "LC"}
    lambda_method = lam_methods.get(lam_choice, "mGCV")

    lambda_reg = 1e-3
    if lambda_method == "custom":
        try:
            val = input(f"  {C.BOLD}  Lambda value [1e-3]: {C.RESET}").strip()
            if val:
                lambda_reg = float(val)
        except ValueError:
            lambda_reg = 1e-3

    # 2) Regularisation derivative order
    print(f"\n  {C.BOLD}Regularisation derivative order:{C.RESET}")
    print("    [1] 1st order")
    print("    [2] 2nd order (recommended)")
    ord_choice = input(f"  {C.BOLD}  Choice [2]: {C.RESET}").strip()
    reg_order = 1 if ord_choice == "1" else 2

    # 3) Data use
    print(f"\n  {C.BOLD}Data use:{C.RESET}")
    print("    [1] Combined Re-Im (recommended)")
    print("    [2] Real part only")
    print("    [3] Imaginary part only")
    du_choice = input(f"  {C.BOLD}  Choice [1]: {C.RESET}").strip()
    data_uses = {"1": "combined", "2": "real", "3": "imaginary"}
    data_use = data_uses.get(du_choice, "combined")

    # 4) Inductance
    print(f"\n  {C.BOLD}Inductance handling:{C.RESET}")
    print("    [1] Automatic: only if the data contain inductive points")
    print("    [2] With inductance")
    print("    [3] Without inductance")
    ind_choice = input(f"  {C.BOLD}  Choice [1]: {C.RESET}").strip()
    inductance_mode = {"2": "with", "3": "without"}.get(ind_choice, "auto")

    # 5) FWHM coefficient
    fwhm_coeff = 0.5
    try:
        val = input(f"\n  {C.BOLD}FWHM coefficient [0.5]: "
                    f"{C.RESET}").strip()
        if val:
            fwhm_coeff = float(val)
            fwhm_coeff = max(0.05, min(1.0, fwhm_coeff))
    except ValueError:
        fwhm_coeff = 0.5

    # 6) Non-negativity
    print(f"\n  {C.BOLD}Non-negativity constraint on gamma:{C.RESET}")
    print("    [1] Yes (recommended)")
    print("    [2] No")
    nn_choice = input(f"  {C.BOLD}  Choice [1]: {C.RESET}").strip()
    non_negative = nn_choice != "2"

    settings = {
        "lambda_reg":      lambda_reg,
        "lambda_method":   lambda_method,
        "reg_order":       reg_order,
        "data_use":        data_use,
        "inductance_mode": inductance_mode,
        "fwhm_coeff":      fwhm_coeff,
        "non_negative":    non_negative,
    }

    # Print summary
    section("DRT SETTINGS SUMMARY", C.GREEN)
    print(f"  Lambda method     : {lambda_method}"
          + (f" (lambda = {lambda_reg:.2e})"
             if lambda_method == "custom" else ""))
    print(f"  Reg. derivative   : {reg_order}{'st' if reg_order == 1 else 'nd'} order")
    print(f"  Data use          : {data_use}")
    print(f"  Inductance        : {inductance_mode}")
    print(f"  FWHM coefficient  : {fwhm_coeff}")
    print(f"  Non-negativity    : {'Yes' if non_negative else 'No'}")
    print(f"{C.GREEN}{'-' * 60}{C.RESET}")

    return settings


def plot_drt_results(freq, zreal, zimag, drt_result, sign_conv,
                     save_path=None, data_file=None):
    """
    Plot DRT analysis results in a 3-row layout (similar to ECM fit):
      Top row:      Settings table (left) + empty (right)
      Middle row:   DRT spectrum (left) + Nyquist (right)  [larger]
      Bottom row:   Bode (left) + Residuals (right)        [smaller]
    """
    gamma = drt_result["gamma"]
    log_tau = drt_result["log_tau"]
    Z_fit = drt_result["Z_fit"]
    R_inf = drt_result["R_inf"]
    R_pol = drt_result["R_pol"]
    lam = drt_result["lambda_used"]
    rmse = drt_result["rmse"]
    r2 = drt_result["r2"]

    # ---- Adaptive figure size ----
    fig_w = 19
    fig_h = 11.5
    fig = plt.figure(figsize=(fig_w, fig_h))

    gs = GridSpec(3, 2, figure=fig,
                  height_ratios=[0.40, 1.40, 0.55],
                  hspace=0.35, wspace=0.28)

    # ---- Suptitle with file name ----
    _title_file = ''
    if data_file:
        _title_file = f'\n{os.path.basename(data_file)}'
    fig.suptitle(
        f"Distribution of Relaxation Times (DRT) Analysis"
        f"{_title_file}",
        fontsize=14, fontweight='bold',
        x=0.50, ha='center', va='top')

    # ---- Top-right: Settings table (no header) ----
    ax_tbl = fig.add_subplot(gs[0, 1])
    ax_tbl.set_axis_off()

    # Build table data — DRT settings and fit parameters
    lam_method = drt_result.get("lambda_method", "N/A")
    reg_order = drt_result.get("reg_order", 2)
    data_use = drt_result.get("data_use", "combined")
    inductance = drt_result.get("inductance", "N/A")
    fwhm_coeff = drt_result.get("fwhm_coeff", 0.5)
    non_neg = drt_result.get("non_negative", True)
    L_ind = drt_result.get("L_ind", 0.0)

    ord_label = f"{reg_order}{'st' if reg_order == 1 else 'nd'} derivative"
    lam_display = f"{lam_method}"
    if lam_method == "custom":
        lam_display += f" (\u03bb = {lam:.2e})"
    else:
        lam_display += f" \u2192 \u03bb = {lam:.2e}"

    tbl_data = [
        ['Model',             'DRT (Tikhonov + Gaussian RBF)'],
        ['\u03bb selection',  lam_display],
        ['Regularisation',    ord_label],
        ['Data use',          data_use],
        ['Inductance',        inductance],
        ['FWHM coeff.',       f'{fwhm_coeff}'],
        ['Non-negativity',    'Yes' if non_neg else 'No'],
        ['R\u221e',           eng_str(R_inf, "\u03a9")],
        ['R_pol',             eng_str(R_pol, "\u03a9")],
        ['L_ind',             eng_str(L_ind, "H")],
        ['RMSE',              eng_str(rmse, "\u03a9")],
        ['R\u00b2',           f'{r2:.6f}'],
    ]

    tbl = ax_tbl.table(
        cellText=tbl_data,
        cellLoc='center',
        loc='center',
        colWidths=[0.35, 0.62])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.25)

    # Style the table (no header row)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor('#cccccc')
        if row % 2 == 0:
            cell.set_facecolor('#f2f3f4')
        else:
            cell.set_facecolor('#ffffff')
        if col == 0:
            cell.set_text_props(fontweight='bold', fontsize=8)

    # ---- Top-left: empty ----
    ax_tbl_l = fig.add_subplot(gs[0, 0])
    ax_tbl_l.set_axis_off()

    # ---- Middle & bottom subplots ----
    ax1 = fig.add_subplot(gs[1, 0])   # DRT spectrum
    ax2 = fig.add_subplot(gs[1, 1])   # Nyquist
    ax3 = fig.add_subplot(gs[2, 0])   # Bode
    ax4 = fig.add_subplot(gs[2, 1])   # Residuals

    # ---- 1) DRT spectrum ----
    ax1.fill_between(log_tau, 0, gamma, color="steelblue", alpha=0.3)
    ax1.plot(log_tau, gamma, "-", lw=2, color="navy",
             label=r"$\gamma(\log\tau)$")
    ax1.set_xlabel(r"$\log_{10}(\tau\,/\,\mathrm{s})$", fontsize=12)
    ax1.set_ylabel(r"$\gamma\;(\Omega$ per decade of $\tau)$", fontsize=12)
    # Gray: time constants outside the measured frequencies
    tau_lo, tau_hi = np.log10(drt_result["tau_range"])
    for edges in ((log_tau[0], tau_lo), (tau_hi, log_tau[-1])):
        ax1.axvspan(*edges, color="gray", alpha=0.15, lw=0, zorder=0)
    ax1.set_title("DRT Spectrum (gray: outside the measured range)",
                  fontsize=11, fontweight="bold")
    ax1.set_xlim(log_tau[0], log_tau[-1])
    ax1.set_ylim(bottom=0, top=gamma.max() * 1.35 if gamma.max() > 0 else 1)
    ax1.grid(True, alpha=0.3, ls="--")

    # Add secondary x-axis showing frequency
    ax1_top = ax1.twiny()
    ax1_top.set_xlim(ax1.get_xlim())
    # Place tick labels at a few representative positions
    tick_positions = np.linspace(log_tau[0], log_tau[-1], 7)
    tick_freqs = 1.0 / (2.0 * np.pi * 10.0 ** tick_positions)
    ax1_top.set_xticks(tick_positions)
    ax1_top.set_xticklabels([eng_str(f, "Hz") for f in tick_freqs],
                             fontsize=7)
    ax1_top.set_xlabel("Frequency", fontsize=9, color="gray")

    # Mark peaks with the resistance under each of them
    peaks = find_drt_peaks(drt_result)
    peak_colors_drt = plt.cm.tab10(np.linspace(0, 0.9, max(len(peaks), 1)))
    for color, peak in zip(peak_colors_drt, peaks):
        if not peak["measured"]:
            continue
        ax1.annotate(
            f"R={eng_str(peak['resistance'], 'Ohm')}\n"
            f"\u03c4={eng_str(peak['tau'], 's')}\n"
            f"f={eng_str(peak['freq'], 'Hz')}",
            (np.log10(peak["tau"]), peak["gamma"]),
            fontsize=7, fontweight="bold", color=color,
            textcoords="offset points", xytext=(0, 12), ha="center",
            arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.2",
                      facecolor="white", alpha=0.8))

    # Info box
    info_txt = (f"R\u221e = {eng_str(R_inf, 'Ohm')}\n"
                f"R_pol = {eng_str(R_pol, 'Ohm')}\n"
                f"\u03bb = {lam:.2e}\n"
                f"RMSE = {rmse:.4e}\n"
                f"R\u00b2 = {r2:.6f}\n"
                f"Peaks: {len(peaks)}")
    ax1.text(0.98, 0.98, info_txt, transform=ax1.transAxes,
             fontsize=7, ha="right", va="top",
             fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85))

    ax1.legend(fontsize=9, loc="upper left", framealpha=0.8)

    # ---- 2) Nyquist ----
    y_meas = _nyquist_sign(zimag, sign_conv)
    y_fit = _nyquist_sign(Z_fit.imag, sign_conv)

    ax2.plot(zreal, y_meas, "o", ms=6, mfc="none", mec="dimgray",
             mew=1.5, label="Measured", zorder=2, alpha=0.85)
    ax2.plot(Z_fit.real, y_fit, "-", lw=2.5, color="crimson",
             label="DRT Fit", zorder=5)

    ylabel_nq = "-Z'' (\u03a9)" if sign_conv == "negative" else "Z'' (\u03a9)"
    ax2.set_xlabel("Z' (\u03a9)", fontsize=11)
    ax2.set_ylabel(ylabel_nq, fontsize=11)
    ax2.set_title("Nyquist Plot (DRT Fit)", fontsize=11, fontweight="bold")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.grid(True, alpha=0.3, ls="--")
    ax2.legend(fontsize=8, loc="upper right", framealpha=0.8)
    apply_eng_format(ax2, "both")

    # Lock Nyquist axes to measured data range
    x_pad = (zreal.max() - zreal.min()) * 0.05 + 1e-9
    y_pad = (y_meas.max() - y_meas.min()) * 0.05 + 1e-9
    ax2.set_xlim(zreal.min() - x_pad, zreal.max() + x_pad)
    ax2.set_ylim(y_meas.min() - y_pad, y_meas.max() + y_pad)

    _annotate_freq_on_nyquist(ax2, freq, zreal, y_meas)

    # ---- 3) Bode ----
    Zmod_m = np.sqrt(zreal ** 2 + zimag ** 2)
    Zph_m = np.degrees(np.arctan2(zimag, zreal))
    Zmod_f = np.abs(Z_fit)
    Zph_f = np.degrees(np.arctan2(Z_fit.imag, Z_fit.real))

    ax3.set_xlabel("Frequency (Hz)", fontsize=11)
    ax3.set_xscale("log")
    ax3.set_ylabel("|Z| (\u03a9)", fontsize=11, color="tab:blue")
    ax3.loglog(freq, Zmod_m, "o", ms=4, color="tab:blue",
               label="|Z| meas", alpha=0.6)
    ax3.loglog(freq, Zmod_f, "-", lw=2.5, color="navy",
               label="|Z| DRT fit")
    ax3.tick_params(axis="y", labelcolor="tab:blue")

    ax3b = ax3.twinx()
    ax3b.set_ylabel("Phase (\u00b0)", fontsize=11, color="tab:red")
    ax3b.semilogx(freq, Zph_m, "s", ms=3, color="tab:red",
                  label="Phase meas", alpha=0.6)
    ax3b.semilogx(freq, Zph_f, "-", lw=2.5, color="darkred",
                  label="Phase DRT")
    ax3b.tick_params(axis="y", labelcolor="tab:red")

    ax3.set_title("Bode Plot (DRT Fit)", fontsize=11, fontweight="bold")
    ax3.grid(True, alpha=0.3, ls="--")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8, framealpha=0.8)
    apply_eng_format(ax3, "x")
    apply_eng_format(ax3, "y")

    # ---- 4) Residuals ----
    res_real_pct, res_imag_pct = relative_residuals(zreal, zimag, Z_fit)

    ax4.semilogx(freq, res_real_pct, "o-", ms=3, color="steelblue",
                 label="Z' residual %")
    ax4.semilogx(freq, res_imag_pct, "s-", ms=3, color="tomato",
                 label="Z'' residual %")
    ax4.axhline(0, color="black", lw=0.8, ls="--")
    ax4.axhline(1.0, color="gray", lw=0.6, ls=":", alpha=0.5)
    ax4.axhline(-1.0, color="gray", lw=0.6, ls=":", alpha=0.5)
    ax4.set_xlabel("Frequency (Hz)", fontsize=11)
    ax4.set_ylabel("Relative Residual (%)", fontsize=11)
    ax4.set_title("DRT Fit Residuals", fontsize=11, fontweight="bold")
    ax4.legend(fontsize=8, loc="upper right", framealpha=0.8)
    ax4.grid(True, alpha=0.3, ls="--")
    apply_eng_format(ax4, "x")

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        success(f"DRT plot saved to: {save_path}")

    plt.show(block=True)
    plt.close(fig)


def export_drt_csv(filepath, freq, zreal, zimag, drt_result):
    """Export DRT results to CSV."""
    gamma = drt_result["gamma"]
    log_tau = drt_result["log_tau"]
    tau = drt_result["tau"]
    Z_fit = drt_result["Z_fit"]

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"# EIS Fitter {__version__} - DRT Analysis Results"])
        w.writerow([f"# R_inf = {drt_result['R_inf']:.6e} Ohm"])
        w.writerow([f"# R_pol = {drt_result['R_pol']:.6e} Ohm"])
        w.writerow([f"# L_ind = {drt_result['L_ind']:.6e} H"])
        w.writerow([f"# Lambda = {drt_result['lambda_used']:.6e}"])
        w.writerow([f"# RMSE = {drt_result['rmse']:.6e} Ohm"])
        w.writerow([f"# R^2  = {drt_result['r2']:.6f}"])
        w.writerow([f"# Reg. order = {drt_result['reg_order']}"])
        w.writerow([f"# Data use = {drt_result['data_use']}"])
        w.writerow([f"# FWHM coeff = {drt_result['fwhm_coeff']}"])
        w.writerow([])

        # Part 1: DRT spectrum
        w.writerow(["# --- DRT Spectrum ---"])
        w.writerow(["log_tau", "tau_s", "gamma_Ohm_per_decade", "f_Hz"])
        for i in range(len(gamma)):
            f_i = 1.0 / (2.0 * np.pi * tau[i])
            w.writerow([f"{log_tau[i]:.6e}", f"{tau[i]:.6e}",
                         f"{gamma[i]:.6e}", f"{f_i:.6e}"])
        w.writerow([])

        # Part 2: Impedance fit
        w.writerow(["# --- Impedance Fit ---"])
        w.writerow(["Freq_Hz", "Zreal_meas", "Zimag_meas",
                     "Zreal_DRT_fit", "Zimag_DRT_fit",
                     "Residual_real", "Residual_imag"])
        for i in range(len(freq)):
            w.writerow([
                f"{freq[i]:.6e}", f"{zreal[i]:.6e}", f"{zimag[i]:.6e}",
                f"{Z_fit.real[i]:.6e}", f"{Z_fit.imag[i]:.6e}",
                f"{zreal[i] - Z_fit.real[i]:.6e}",
                f"{zimag[i] - Z_fit.imag[i]:.6e}",
            ])
    success(f"DRT CSV exported to: {filepath}")


def save_drt_results_txt(filepath, chosen_file, freq, drt_result):
    """Save DRT results summary to text file."""
    peaks = find_drt_peaks(drt_result)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"EIS Fitter {__version__} - DRT ANALYSIS RESULTS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Data file  : {display_path(chosen_file, '.')}\n")
        f.write(f"Data points: {len(freq)}\n")
        f.write(f"Freq range : {eng_str(freq.min(), 'Hz')} - "
                f"{eng_str(freq.max(), 'Hz')}\n\n")

        f.write("SETTINGS:\n")
        f.write(f"  Lambda method    : {drt_result.get('lambda_method', 'N/A')}\n")
        f.write(f"  Lambda used      : {drt_result['lambda_used']:.6e}\n")
        f.write(f"  Reg. order       : {drt_result['reg_order']}\n")
        f.write(f"  Data use         : {drt_result['data_use']}\n")
        f.write(f"  Inductance       : {drt_result['inductance']}\n")
        f.write(f"  RBF type         : {drt_result['rbf_type']}\n")
        f.write(f"  FWHM coefficient : {drt_result['fwhm_coeff']}\n")
        f.write(f"  Non-negativity   : {drt_result['non_negative']}\n\n")

        f.write("RESULTS:\n")
        f.write(f"  R_inf            : {drt_result['R_inf']:.6e} Ohm\n")
        f.write(f"  R_pol            : {drt_result['R_pol']:.6e} Ohm\n")
        f.write(f"  L_ind            : {drt_result['L_ind']:.6e} H\n")
        f.write(f"  RMSE             : {drt_result['rmse']:.6e} Ohm\n")
        f.write(f"  R^2              : {drt_result['r2']:.6f}\n\n")

        f.write(f"IDENTIFIED PEAKS ({len(peaks)}):\n")
        for number, peak in enumerate(peaks, start=1):
            f.write(f"  Peak {number}: tau = {peak['tau']:.4e} s, "
                    f"f = {eng_str(peak['freq'], 'Hz')}, "
                    f"R = {peak['resistance']:.4e} Ohm, "
                    f"gamma = {peak['gamma']:.4e} Ohm/decade"
                    f"{'' if peak['measured'] else '  [outside measured range]'}\n")
        f.write("\n" + "=" * 60 + "\n")
    success(f"DRT results saved to: {filepath}")


def log_drt_action(log_path, chosen_file, freq, drt_result):
    """Log DRT analysis to the persistent fit log."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("-" * 70 + "\n")
        f.write(f"[{now}]\n")
        f.write(f"File   : {display_path(chosen_file, '.')}\n")
        f.write("Method : DRT Analysis (Tikhonov + Gaussian RBF)\n")
        f.write(f"Freq   : {eng_str(freq.min(), 'Hz')} - "
                f"{eng_str(freq.max(), 'Hz')}  ({len(freq)} pts)\n")
        f.write(f"  Lambda     = {drt_result['lambda_used']:.4e}\n")
        f.write(f"  R_inf      = {drt_result['R_inf']:.6e} Ohm\n")
        f.write(f"  R_pol      = {drt_result['R_pol']:.6e} Ohm\n")
        f.write(f"  RMSE       = {drt_result['rmse']:.6f} Ohm\n")
        f.write(f"  R^2        = {drt_result['r2']:.6f}\n")
        f.write("\n")
    info(f"DRT result logged to: {log_path}")


# ============================================================
# SECTION 16: Main
# ============================================================

# ============================================================
# SECTION 16-A: Manual Fitting (peak-guided initial guess)
# ============================================================
#
# The user visually identifies semi-circle peaks on the Nyquist
# plot.  Each clicked point provides:
#   - The y-coordinate (-Z'') gives an estimate of R/2 for that arc
#     (exact for alpha=1; a reasonable starting point otherwise).
#   - The nearest data frequency gives f_char, hence tau = 1/(2*pi*f_char).
#   - The x-coordinate (Z') constrains the offset / Rs.
#
# These estimates are used as a warm-start for a bounded local
# optimiser (L-BFGS-B) plus a narrow-range Differential Evolution
# to refine the fit, which converges much faster than the blind
# global search because the initial guess is already in the right
# basin of attraction.
# ============================================================

def select_semicircle_peaks(freq, zreal, zimag, sign_conv, n_peaks=None):
    """
    Show Nyquist plot; user clicks on the tops of semi-circles.

    If n_peaks is None (default), the user can click 1-10 peaks freely
    and close the window when done.  If n_peaks is an integer, exactly
    that many clicks are expected.

    Right-click undoes the last clicked peak.

    Returns a list of dicts with keys:
      'idx'       - nearest data-point index
      'freq'      - frequency at that point
      'zreal'     - Z' at that point
      'zimag_abs' - |Z''| at that point (always positive = arc height)
    """
    max_peaks = n_peaks if n_peaks is not None else 10
    free_mode = n_peaks is None  # user decides how many

    y_nq = _nyquist_sign(zimag, sign_conv)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(zreal, y_nq, "o-", ms=6, color="royalblue",
            mfc="white", mec="royalblue", lw=1, picker=5)
    ax.set_xlabel("Z' (Ohm)", fontsize=12)
    ylabel = "-Z'' (Ohm)" if sign_conv == "negative" else "Z'' (Ohm)"
    ax.set_ylabel(ylabel, fontsize=12)

    if free_mode:
        ax.set_title(
            "MANUAL FIT: Click on the TOP of each semi-circle\n"
            "(1-10 peaks, right-click to undo, close window when done)",
            fontsize=13, fontweight="bold")
    else:
        ax.set_title(
            f"Click on the TOP of {n_peaks} semi-circle(s)\n"
            f"(right-click to undo last peak)",
            fontsize=13, fontweight="bold")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3, ls="--")
    apply_eng_format(ax, "both")

    # Annotate frequencies
    step = max(1, len(freq) // 15)
    for i in range(0, len(freq), step):
        ax.annotate(
            eng_str(freq[i], "Hz"), (zreal[i], y_nq[i]),
            fontsize=7.5, color="dimgray", alpha=0.85,
            textcoords="offset points", xytext=(5, 5))

    if free_mode:
        init_msg = ("Left-click on semi-circle peaks (1-10).\n"
                    "Right-click to undo. Close window when done.")
    else:
        init_msg = f"Click peak 1 of {max_peaks}"

    instruction_text = ax.text(
        0.5, 0.02, init_msg,
        transform=ax.transAxes, ha="center", fontsize=11,
        fontweight="bold", color="red",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                  alpha=0.9))

    # Counter text in top-right corner showing how many peaks selected
    counter_text = ax.text(
        0.98, 0.98, "Peaks: 0",
        transform=ax.transAxes, ha="right", va="top", fontsize=12,
        fontweight="bold", color="purple",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  alpha=0.85))

    fig.tight_layout()

    clicked_peaks = []       # list of data-point indices
    peak_artists = []        # list of (marker_artist, line_artist) for undo
    peak_colors = plt.cm.tab10(np.linspace(0, 0.9, max_peaks))

    def find_nearest(cx, cy):
        x_range = max(zreal.max() - zreal.min(), 1e-12)
        y_range = max(y_nq.max() - y_nq.min(), 1e-12)
        dist = ((zreal - cx) / x_range)**2 + ((y_nq - cy) / y_range)**2
        return np.argmin(dist)

    def update_instruction():
        n = len(clicked_peaks)
        counter_text.set_text(f"Peaks: {n}")
        if free_mode:
            if n == 0:
                instruction_text.set_text(
                    "Left-click on semi-circle peaks (1-10).\n"
                    "Right-click to undo. Close window when done.")
                instruction_text.set_color("red")
            elif n < max_peaks:
                instruction_text.set_text(
                    f"{n} peak(s) selected. Click more or "
                    f"close window to fit.\n"
                    f"Right-click to undo last peak.")
                instruction_text.set_color("darkorange")
            else:
                instruction_text.set_text(
                    f"Maximum {max_peaks} peaks selected! "
                    f"Close window to continue.")
                instruction_text.set_color("darkgreen")
        else:
            remaining = max_peaks - n
            if remaining > 0:
                instruction_text.set_text(
                    f"Click peak {n + 1} of {max_peaks}")
                instruction_text.set_color("red")
            else:
                instruction_text.set_text(
                    f"All {max_peaks} peak(s) selected! "
                    f"Close window to continue.")
                instruction_text.set_color("darkgreen")

    def on_click(event):
        if event.inaxes != ax:
            return

        # Right-click = undo last peak
        if event.button == 3 and len(clicked_peaks) > 0:
            clicked_peaks.pop()
            marker_art, line_art = peak_artists.pop()
            marker_art.remove()
            line_art[0].remove()
            # Rebuild legend
            ax.legend(fontsize=8, loc="upper right", framealpha=0.8)
            update_instruction()
            fig.canvas.draw_idle()
            return

        # Left-click = add peak
        if event.button != 1:
            return
        if len(clicked_peaks) >= max_peaks:
            return

        idx = find_nearest(event.xdata, event.ydata)
        peak_num = len(clicked_peaks) + 1
        color = peak_colors[peak_num - 1]

        clicked_peaks.append(idx)

        marker = ax.plot(zreal[idx], y_nq[idx], "v", ms=14, color=color,
                         markeredgecolor="black", markeredgewidth=1.5,
                         label=f"Peak {peak_num}: "
                               f"{eng_str(freq[idx], 'Hz')}",
                         zorder=10)
        vline = ax.plot([zreal[idx], zreal[idx]], [0, y_nq[idx]],
                        "--", lw=1, color=color, alpha=0.5, zorder=5)
        peak_artists.append((marker[0], vline))
        ax.legend(fontsize=8, loc="upper right", framealpha=0.8)
        update_instruction()
        fig.canvas.draw_idle()

    cid = fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show(block=True)
    fig.canvas.mpl_disconnect(cid)
    plt.close(fig)

    # Build peak info list
    peaks = []
    for idx in clicked_peaks:
        peaks.append({
            "idx": idx,
            "freq": freq[idx],
            "zreal": zreal[idx],
            "zimag_abs": abs(zimag[idx]),
        })

    # Sort peaks by frequency descending (highest freq = fastest tau first)
    peaks.sort(key=lambda p: p["freq"], reverse=True)
    return peaks


# ============================================================
# SECTION 16-B: Bode Phase Analysis (phase-peak-guided fitting)
# ============================================================
#
# Each ZARC element produces a local extremum (dip / most negative)
# in the phase angle at its characteristic frequency f_c = 1/(2πτ).
# The user clicks on these convex inflection points on the Bode
# phase plot.  From each clicked point:
#   - The x-coordinate gives f_char → tau = 1/(2π f_char).
#   - The corresponding |Z''| at that frequency gives R ≈ 2|Z''|.
#
# The resulting peak-info list has the same format as the Nyquist
# manual mode, so manual_fit_eis() is reused for the actual fit.
# ============================================================

def select_bode_phase_peaks(freq, zreal, zimag, sign_conv):
    """
    Show Bode phase plot; user clicks on the convex points (local
    phase extrema) that correspond to individual RC arcs.  1-10
    peaks, right-click to undo, close window when done.

    Returns a list of dicts compatible with manual_fit_eis():
      'idx', 'freq', 'zreal', 'zimag_abs'
    """
    max_peaks = 10

    # Compute phase angle in degrees
    phase_deg = np.degrees(np.arctan2(zimag, zreal))

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.semilogx(freq, phase_deg, "o-", ms=5, color="darkred",
                mfc="white", mec="darkred", lw=1.2, picker=5)
    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ax.set_ylabel("Phase Angle (°)", fontsize=12)
    ax.set_title(
        "BODE PHASE ANALYSIS: Click on convex points "
        "(phase dips / extrema)\n"
        "(1-10 peaks, right-click to undo, close window when done)",
        fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, ls="--")
    apply_eng_format(ax, "x")

    # Add a secondary y-axis showing |Z| for reference
    ax2 = ax.twinx()
    Zmod = np.sqrt(zreal**2 + zimag**2)
    ax2.loglog(freq, Zmod, "-", lw=1, color="steelblue", alpha=0.3,
               label="|Z|")
    ax2.set_ylabel("|Z| (Ohm)", fontsize=10, color="steelblue",
                   alpha=0.5)
    ax2.tick_params(axis="y", labelcolor="steelblue")
    # Make twin axis transparent to mouse events so clicks reach ax
    ax2.set_zorder(ax.get_zorder() - 1)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)  # let ax2 background show through

    instruction_text = ax.text(
        0.5, 0.02,
        "Left-click on phase dips/extrema (1-10).\n"
        "Right-click to undo. Close window when done.",
        transform=ax.transAxes, ha="center", fontsize=11,
        fontweight="bold", color="red",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                  alpha=0.9))

    counter_text = ax.text(
        0.98, 0.98, "Peaks: 0",
        transform=ax.transAxes, ha="right", va="top", fontsize=12,
        fontweight="bold", color="purple",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  alpha=0.85))

    fig.tight_layout()

    clicked_peaks = []
    peak_artists = []
    peak_colors = plt.cm.tab10(np.linspace(0, 0.9, max_peaks))

    # Use log-frequency for nearest-point search (x is log-scaled)
    log_freq = np.log10(np.clip(freq, 1e-30, None))

    def find_nearest(cx, cy):
        """Find nearest data point in log-freq vs phase space."""
        log_cx = np.log10(max(cx, 1e-30))
        x_range = max(log_freq.max() - log_freq.min(), 1e-12)
        y_range = max(phase_deg.max() - phase_deg.min(), 1e-12)
        dist = ((log_freq - log_cx) / x_range)**2 + \
               ((phase_deg - cy) / y_range)**2
        return np.argmin(dist)

    def update_instruction():
        n = len(clicked_peaks)
        counter_text.set_text(f"Peaks: {n}")
        if n == 0:
            instruction_text.set_text(
                "Left-click on phase dips/extrema (1-10).\n"
                "Right-click to undo. Close window when done.")
            instruction_text.set_color("red")
        elif n < max_peaks:
            instruction_text.set_text(
                f"{n} peak(s) selected. Click more or "
                f"close window to fit.\n"
                f"Right-click to undo last peak.")
            instruction_text.set_color("darkorange")
        else:
            instruction_text.set_text(
                f"Maximum {max_peaks} peaks selected! "
                f"Close window to continue.")
            instruction_text.set_color("darkgreen")

    def on_click(event):
        if event.inaxes != ax:
            return

        # Right-click = undo
        if event.button == 3 and len(clicked_peaks) > 0:
            clicked_peaks.pop()
            marker_art, vline_art = peak_artists.pop()
            marker_art.remove()
            vline_art[0].remove()
            ax.legend(fontsize=8, loc="upper left", framealpha=0.8)
            update_instruction()
            fig.canvas.draw_idle()
            return

        if event.button != 1:
            return
        if len(clicked_peaks) >= max_peaks:
            return

        idx = find_nearest(event.xdata, event.ydata)
        peak_num = len(clicked_peaks) + 1
        color = peak_colors[peak_num - 1]

        clicked_peaks.append(idx)

        marker = ax.plot(
            freq[idx], phase_deg[idx], "v", ms=14, color=color,
            markeredgecolor="black", markeredgewidth=1.5,
            label=f"Peak {peak_num}: {eng_str(freq[idx], 'Hz')} "
                  f"({phase_deg[idx]:.1f}°)",
            zorder=10)
        vline = ax.plot(
            [freq[idx], freq[idx]],
            [ax.get_ylim()[0], phase_deg[idx]],
            "--", lw=1, color=color, alpha=0.5, zorder=5)
        peak_artists.append((marker[0], vline))
        ax.legend(fontsize=8, loc="upper left", framealpha=0.8)
        update_instruction()
        fig.canvas.draw_idle()

    cid = fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show(block=True)
    fig.canvas.mpl_disconnect(cid)
    plt.close(fig)

    # Build peak info list (same format as Nyquist manual mode)
    peaks = []
    for idx in clicked_peaks:
        peaks.append({
            "idx": idx,
            "freq": freq[idx],
            "zreal": zreal[idx],
            "zimag_abs": abs(zimag[idx]),
        })

    # Sort by frequency descending (highest freq = fastest tau first)
    peaks.sort(key=lambda p: p["freq"], reverse=True)
    return peaks


def manual_fit_eis(freq, zreal, zimag, peaks, n_voigt=None,
                   maxiter=400, popsize=25, n_restarts=5, cancel=None):
    """
    Fit with one element per selected peak.

    Each time constant may move by 1.5 decades around the selected peak
    frequency.  Resistances and exponents are found by the fit.

    Returns: params, Z_fit, Z_base, voigt_list, metrics (as fit_eis)
    """
    freq, zreal, zimag = validate_spectrum(freq, zreal, zimag)
    if not peaks:
        raise ValueError("Select at least one peak.")
    for i, peak in enumerate(peaks, start=1):
        info(f"  Peak {i}: f_char ~ {eng_str(peak['freq'], 'Hz')}")
    guesses = [1.0 / (2.0 * np.pi * peak["freq"]) for peak in peaks]
    return _fit_circuit(freq, zreal, zimag, len(peaks), maxiter, popsize,
                        n_restarts, guesses=guesses, cancel=cancel)



def print_fit_menu():
    section("FITTING OPTIONS", C.CYAN)
    print(f"  {C.BOLD}{C.GREEN}[N]{C.RESET}  Enter a number (1-10) "
          f"for fixed Voigt elements")
    print(f"  {C.BOLD}{C.YELLOW}[B]{C.RESET}  BIC auto-scan "
          f"(1-10 elements, pick best by BIC)")
    print(f"  {C.BOLD}{C.YELLOW}[A]{C.RESET}  Auto best-R^2 scan "
          f"(1-10 elements)")
    print(f"  {C.BOLD}{C.HEADER}[M]{C.RESET}  Manual fitting "
          f"(click semi-circle peaks on Nyquist)")
    print(f"  {C.BOLD}{C.HEADER}[P]{C.RESET}  Bode phase analysis "
          f"(click phase dips on Bode plot)")
    print(f"  {C.BOLD}{C.UNDERLINE}[D]{C.RESET}  "
          f"{C.BOLD}DRT analysis{C.RESET}  "
          f"(Distribution of Relaxation Times)")
    print(f"  {C.BOLD}{C.RED}[R]{C.RESET}  Re-select frequency range "
          f"(re-runs KK)")
    print(f"  {C.BOLD}{C.BLUE}[F]{C.RESET}  Load a different data file")
    print(f"  {C.BOLD}{C.DIM}[Q]{C.RESET}  Quit")
    print(f"{C.CYAN}{'-' * 60}{C.RESET}")


def main(data_dir=".", output_dir="EIS_Fit_Results", keep_inductive=False):
    banner(f"EIS Fitter {__version__}", C.CYAN)
    print(f"  {C.DIM}Model: L + Rs + N x (R || CPE)  "
          f"[overlapping arcs supported]{C.RESET}")
    print(f"  {C.DIM}Kramers-Kronig check, standard errors, "
          f"relaxation times{C.RESET}")

    # Shared output directory & log file
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "fit_log.txt")

    # ================================================================
    # OUTER LOOP: file selection  (restart here when user picks [F])
    # ================================================================
    while True:
        # 1) Find and list .DTA files
        dta_files = find_all_dta_files(data_dir)
        if not dta_files:
            error("No .DTA files found in the current directory tree!")
            return 1
        display_file_list(dta_files)

        # 2) User selects a file
        chosen_file = select_dta_file(dta_files)
        success(f"Selected: {display_path(chosen_file, '.')}")

        # 3) Read data
        freq, zreal, zimag = read_dta_file(chosen_file)

        # 4) Filter out inductive region
        freq_f, zreal_f, zimag_f, sign_conv = filter_capacitive_region(
            freq, zreal, zimag, keep_inductive=keep_inductive)

        base_name = os.path.splitext(os.path.basename(chosen_file))[0]
        # Continue after earlier exports so that no result is overwritten.
        fit_count = next_result_index(output_dir, base_name) - 1

        # 5) Interactive frequency range selection
        info("Select your frequency range of interest on the "
             "Nyquist plot...")
        info("Click START and END points, then close the window.")
        sel_mask = select_frequency_range(
            freq_f, zreal_f, zimag_f, sign_conv,
            title_extra=os.path.basename(chosen_file))

        freq_sel = freq_f[sel_mask]
        zreal_sel = zreal_f[sel_mask]
        zimag_sel = zimag_f[sel_mask]
        validate_spectrum(freq_sel, zreal_sel, zimag_sel)
        success(f"Working with {len(freq_sel)} data points "
                f"({eng_str(freq_sel.min(), 'Hz')} - "
                f"{eng_str(freq_sel.max(), 'Hz')})")

        # 6) Kramers-Kronig validation on selected data
        kk_result = kramers_kronig_test(freq_sel, zreal_sel, zimag_sel)
        log_kk_standalone(log_path, chosen_file, kk_result, freq_sel)

        # ============================================================
        # INNER LOOP: fitting (another method / [R] / [F] / [Q])
        # ============================================================
        switch_file = False
        while True:
            print_fit_menu()

            try:
                user_input = input(
                    f"  {C.BOLD}Your choice: {C.RESET}").strip().lower()
            except EOFError:
                warn("No input available, exiting.")
                print(f"\n  {C.DIM}All fit results logged in: "
                      f"{log_path}{C.RESET}")
                return

            # --- Quit ---
            if user_input in ("q", "quit", "exit"):
                print(f"\n  {C.GREEN}{C.BOLD}Goodbye!{C.RESET}")
                print(f"\n  {C.DIM}All fit results logged in: "
                      f"{log_path}{C.RESET}")
                return

            # --- Load a different data file ---
            if user_input == "f":
                banner("SWITCHING DATA FILE", C.BLUE)
                switch_file = True
                break

            # --- Re-select frequency range ---
            if user_input == "r":
                info("Re-selecting frequency range...")
                sel_mask = select_frequency_range(
                    freq_f, zreal_f, zimag_f, sign_conv,
                    title_extra=os.path.basename(chosen_file))
                freq_sel = freq_f[sel_mask]
                zreal_sel = zreal_f[sel_mask]
                zimag_sel = zimag_f[sel_mask]
                validate_spectrum(freq_sel, zreal_sel, zimag_sel)
                success(
                    f"Now working with {len(freq_sel)} points "
                    f"({eng_str(freq_sel.min(), 'Hz')} - "
                    f"{eng_str(freq_sel.max(), 'Hz')})")
                kk_result = kramers_kronig_test(
                    freq_sel, zreal_sel, zimag_sel)
                log_kk_standalone(log_path, chosen_file,
                                  kk_result, freq_sel)
                continue

            # --- BIC auto-scan ---
            if user_input == "b":
                best_n, best_result, _ = auto_scan_voigt(
                    freq_sel, zreal_sel, zimag_sel,
                    n_min=1, n_max=10)
                params = best_result["params"]
                Z_fit = best_result["Z_fit"]
                Z_base = best_result["Z_base"]
                voigt_list = best_result["voigt_list"]
                metrics = best_result["metrics"]
                n_voigt = best_n
                method_label = f"bic(chose {best_n})"

            # --- Auto best R^2 ---
            elif user_input == "a":
                best_n, best_result, _ = auto_best_r2(
                    freq_sel, zreal_sel, zimag_sel,
                    n_min=1, n_max=10)
                params = best_result["params"]
                Z_fit = best_result["Z_fit"]
                Z_base = best_result["Z_base"]
                voigt_list = best_result["voigt_list"]
                metrics = best_result["metrics"]
                n_voigt = best_n
                method_label = f"auto(best-R^2, chose {best_n})"

            # --- Manual fitting (click semi-circle peaks) ---
            elif user_input == "m":
                banner("MANUAL FITTING (peak-guided)", C.HEADER)
                info("Opening Nyquist plot — click on the TOP of "
                     "each semi-circle peak (1-10).")
                info("Right-click to undo the last peak. "
                     "Close the window when done.")

                # Go directly to interactive peak selection
                # (no terminal prompt — everything is on the plot)
                peaks = select_semicircle_peaks(
                    freq_sel, zreal_sel, zimag_sel,
                    sign_conv)  # n_peaks=None → free mode

                n_voigt = len(peaks)

                if n_voigt == 0:
                    warn("No peaks selected. Aborting manual fit.")
                    continue

                success(f"{n_voigt} peak(s) selected — "
                        f"fitting {n_voigt} Voigt element(s) ...")

                params, Z_fit, Z_base, voigt_list, metrics = \
                    manual_fit_eis(
                        freq_sel, zreal_sel, zimag_sel,
                        peaks, n_voigt)
                method_label = f"manual-peaks(N={n_voigt})"

            # --- Bode phase analysis (click phase dips) ---
            elif user_input == "p":
                banner("BODE PHASE ANALYSIS (phase-guided)",
                       C.HEADER)
                info("Opening Bode phase plot — click on the "
                     "convex points / phase dips (1-10).")
                info("Right-click to undo the last peak. "
                     "Close the window when done.")

                peaks = select_bode_phase_peaks(
                    freq_sel, zreal_sel, zimag_sel,
                    sign_conv)

                n_voigt = len(peaks)

                if n_voigt == 0:
                    warn("No phase peaks selected. "
                         "Aborting Bode phase fit.")
                    continue

                success(f"{n_voigt} phase peak(s) selected — "
                        f"fitting {n_voigt} Voigt element(s) ...")

                params, Z_fit, Z_base, voigt_list, metrics = \
                    manual_fit_eis(
                        freq_sel, zreal_sel, zimag_sel,
                        peaks, n_voigt)
                method_label = f"bode-phase(N={n_voigt})"

            # --- DRT Analysis ---
            elif user_input == "d":
                banner("DRT ANALYSIS (Distribution of Relaxation "
                       "Times)", C.HEADER)
                info("Method: Tikhonov regularisation + Gaussian "
                     "RBF discretisation")
                info("Ref: Wang et al., ACS Electrochem. 2025, "
                     "1, 2680-2689")

                # Prompt for DRT parameters
                drt_settings = _prompt_drt_parameters()

                # For combined/imaginary DRT, include the full
                # unfiltered spectrum (with inductive region)
                # within the user's selected frequency range.
                # The jωL term in the DRT model absorbs the
                # inductive contribution cleanly.  For real-part
                # only, inductive data has no effect so we keep
                # using the capacitive-filtered selection.
                if drt_settings["data_use"] in (
                        "combined", "imaginary"):
                    f_lo = freq_sel.min()
                    f_hi = freq_sel.max()
                    drt_mask = ((freq >= f_lo) &
                                (freq <= f_hi))
                    freq_drt = freq[drt_mask]
                    zreal_drt = zreal[drt_mask]
                    zimag_drt = zimag[drt_mask]
                    info(f"DRT using full spectrum "
                         f"(incl. inductive region): "
                         f"{len(freq_drt)} pts")
                else:
                    freq_drt = freq_sel
                    zreal_drt = zreal_sel
                    zimag_drt = zimag_sel

                # Compute DRT
                info("Computing DRT ...")
                drt_result = compute_drt(
                    freq_drt, zreal_drt, zimag_drt,
                    lambda_reg=drt_settings["lambda_reg"],
                    lambda_method=drt_settings["lambda_method"],
                    rbf_type="gaussian",
                    fwhm_coeff=drt_settings["fwhm_coeff"],
                    reg_order=drt_settings["reg_order"],
                    data_use=drt_settings["data_use"],
                    inductance_mode=drt_settings[
                        "inductance_mode"],
                    non_negative=drt_settings["non_negative"],
                )
                # Log DRT
                log_drt_action(log_path, chosen_file,
                               freq_drt, drt_result)

                # Plot DRT results
                fit_count += 1
                drt_plot_path = os.path.join(
                    output_dir,
                    f"{base_name}_DRT_{fit_count}.png")
                info("Showing DRT results ...")
                plot_drt_results(
                    freq_drt, zreal_drt, zimag_drt,
                    drt_result, sign_conv,
                    save_path=drt_plot_path,
                    data_file=chosen_file)

                # Save DRT text results
                drt_txt_path = os.path.join(
                    output_dir,
                    f"{base_name}_DRT_results_{fit_count}.txt")
                save_drt_results_txt(
                    drt_txt_path, chosen_file,
                    freq_drt, drt_result)

                # Export DRT CSV
                drt_csv_path = os.path.join(
                    output_dir,
                    f"{base_name}_DRT_data_{fit_count}.csv")
                export_drt_csv(
                    drt_csv_path, freq_drt, zreal_drt,
                    zimag_drt, drt_result)

                # DRT is a standalone analysis — skip the
                # circuit-fit post-processing below.
                continue

            # --- Fixed number of Voigt elements ---
            else:
                try:
                    n_voigt = max(1, min(10, int(user_input)))
                except ValueError:
                    warn(f"Unknown option '{user_input}'. "
                         f"Enter a number, B, A, M, P, D, R, "
                         f"F, or Q.")
                    continue
                params, Z_fit, Z_base, voigt_list, metrics = fit_eis(
                    freq_sel, zreal_sel, zimag_sel, n_voigt)
                method_label = f"fixed(N={n_voigt})"

            # Params are already sorted by tau inside fit_eis/manual_fit_eis

            # Print results
            banner(
                f"FITTED PARAMETERS  ({n_voigt} Voigt, sorted by tau)",
                C.GREEN)
            print(format_params(params, n_voigt, metrics))
            print(f"\n  {C.BOLD}RMSE = {metrics['rmse']:.4e} Ohm "
                  f"({metrics['rel_rmse_pct']:.3f} % of |Z|){C.RESET}")
            print(f"  {C.BOLD}R^2  = {metrics['r2']:.6f}{C.RESET}")
            if "bic" in metrics:
                print(f"  {C.BOLD}BIC  = {metrics['bic']:.2f}"
                      f"{C.RESET}")
            print(f"{C.GREEN}{'=' * 70}{C.RESET}")

            # Log (includes KK)
            log_fit_action(log_path, chosen_file, method_label,
                           params, n_voigt, metrics, kk_result)

            # Plot with components + KK overlay + save
            fit_count += 1
            plot_path = os.path.join(
                output_dir, f"{base_name}_fit_{fit_count}.png")
            info("Showing fit with overlapping arcs + KK overlay ...")
            plot_fit_with_components(
                freq_sel, zreal_sel, zimag_sel,
                Z_fit, Z_base, voigt_list,
                params, n_voigt, metrics, sign_conv,
                kk_result=kk_result, save_path=plot_path,
                data_file=chosen_file)

            # Save text results
            txt_path = os.path.join(
                output_dir,
                f"{base_name}_results_{fit_count}.txt")
            save_results_txt(txt_path, chosen_file, freq_sel,
                             params, n_voigt, metrics, kk_result)

            # Export CSV
            csv_path = os.path.join(
                output_dir,
                f"{base_name}_data_{fit_count}.csv")
            export_csv(csv_path, freq_sel, zreal_sel, zimag_sel,
                       Z_fit, params, n_voigt, metrics, kk_result)

        # If inner loop ended without [F], should not reach here
        # because [Q] does 'return'.  Safety guard:
        if not switch_file:
            break



