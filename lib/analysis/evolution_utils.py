"""Utilities for layer-wise activation-evolution analysis.

Functions here are pure / stateless so they can be unit-tested.
"""
from __future__ import annotations
import re, json
from pathlib import Path
from typing import Dict, List, Tuple, Sequence, Any
from collections import defaultdict

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

import math
import numpy as np
from scipy.optimize import curve_fit, minimize, least_squares

from plot_utils_llm import MODEL_TITLE_DICT

mpl.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

IGNORE_STEPS_FOR_FIT = 0

# -------------------------------------------------
# 1.  Data ingestion utilities
# -------------------------------------------------
def load_stats_dir(stats_dir: Path) -> Dict[int, np.ndarray]:
    """
    Read every file in *stats_dir* and return
        {step: array(shape=(4, layer_size))}
    where each array is already *mean-pooled over the batch dim*.
    """

    stats: Dict[int, np.ndarray] = {}
    for f in sorted(stats_dir.iterdir()):
        if not f.stem.startswith('exp2'):
            continue
        step_match = re.search(r"(?:step|ckpt_)(\d+)", f.name)
        if not step_match:
            print(f"Skipping {f.name} – no 'stepXXXX' or 'ckpt_XXX' in name")
            continue
        
        # necessary to parse the stats files
        def array(x):
            return x
        
        step = int(step_match.group(1))

        if 'step' in f.name and step < 1000 and step > 0:
            print(f"Skipping {f.name} – too much data density in lower checkpoints of pythia")
            continue

        data = np.array(eval(f.read_text()), dtype=np.float32)
        # data shape originally: (batch, 4, layer_size)
        if data.ndim == 3:      # [B, 4, L]
            mins = data.min(axis=0)
            maxs = data.max(axis=0)
            means = data.mean(axis=0)   # -> (4, L)
            stds = data.std(axis=0)
        stats[step] = {
            "mean": means,
            "min":  mins,
            "max":  maxs,
            "std":  stds,
        }

    if not stats:
        raise RuntimeError(f"No usable files found in {stats_dir}")

    return stats

def view_data_by_layer(
    stats: Dict[int, np.ndarray],
) -> Dict[int, Dict[str, List[Tuple[float, int]]]]:
    """
    This function takes a data dictionary with the data fromm load_stats_dir and transposes it, to view in the following dimensions:
        - Layer number: zero indexed
        - Kind of time series. Str in: ("top1", "top2", "top3", "median")
        - List of tuples: (value, training step)
    """
    kinds = ("top1", "top2", "top3", "median")
    layer_size = next(iter(stats.values()))["mean"].shape[1]
    pbl = {layer_id: {k: [] for k in kinds} for layer_id in range(layer_size)}

    for step, arr in stats.items():            # arr shape (4, L)
        mean = arr["mean"]
        std  = arr["std"]
        for i in range(layer_size):
            for idx, k in enumerate(kinds):
                pbl[i].setdefault(f"{k}_mean", []).append((mean[idx, i], step))
                pbl[i].setdefault(f"{k}_std",  []).append((std[idx,  i], step))


    # chronological order → prettier plots
    for i in range(layer_size):
        for k in kinds:
            pbl[i][f"{k}_mean"].sort(key=lambda t: t[1])
            pbl[i][f"{k}_std"].sort(key=lambda t: t[1])

    return pbl


def _to_json_serializable(obj: Any) -> Any:
    """
    Recursively walk through obj.  
    - dict → convert each key/value  
    - list/tuple → convert each element (tuples become lists)  
    - np.ndarray → obj.tolist()  
    - everything else → returned unchanged
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {_to_json_serializable(k): _to_json_serializable(v) for k, v in obj.items() if k not in ['x_fit', 'y_fit']}
    elif isinstance(obj, list):
        return [_to_json_serializable(v) for v in obj]
    elif isinstance(obj, tuple):
        return [_to_json_serializable(v) for v in obj]
    else:
        return obj
    
# -------------------------------------------------
# 2.  Curve-fitting utilities
# -------------------------------------------------

# Model registry: define name, param names, model function, jacobian, p0 builder, bounds
MODELS: Dict[str, Dict[str, Any]] = {}

def register_model(
    name: str,
    param_names: Tuple[str, ...],
    func: Any,
    jac: Any,
    p0_builder: Any,
    bounds: Tuple[Tuple[float, ...], Tuple[float, ...]],
    loss: str = 'least_squares'
) -> None:
    """
    Register a model under `name` with:
      - param_names: tuple of parameter names
      - func(x, *params) -> y
      - jac(x, *params) -> jacobian
      - p0_builder(x, y) -> initial parameter guess tuple
      - bounds: (lower_bounds, upper_bounds)
    """
    MODELS[name] = {
        "param_names": param_names,
        "func": func,
        "jac": jac,
        "p0": p0_builder,
        "bounds": bounds,
        "loss": loss
    }

def _normalise(arr):
    "Normalizes an array of values. Useful for all models"
    mu, sigma = arr.mean(), arr.std() or 1.0
    return (arr - mu) / sigma, mu, sigma

# Original parametrization
def _model_orig(x, A, lam, gamma, t0, K):
    """
    f(x) = A * exp(-λ * (γ * x + t₀)) * log(γ * x + t₀) + K
    """
    g = gamma * x + t0
    return A * np.exp(- lam * g) * np.log(g) + K

def _jac_orig(x, A, lam, gamma, t0, K):
    """
    Jacobian of the original model:
    Returns ∂f/∂A, ∂f/∂λ, ∂f/∂γ, ∂f/∂t₀, ∂f/∂K
    """
    g = gamma * x + t0
    dF_dA = np.exp(-lam * g) * np.log(g)
    dF_dlam = -A * g * np.exp(-lam * g) * np.log(g)
    dF_dgamma = A * np.exp(-lam * g) * (-lam * np.log(g) + 1 / g) * x
    dF_dt0 = A * np.exp(-lam * g) * (-lam * np.log(g) + 1 / g)
    dF_dK = np.ones_like(x)
    return np.vstack((dF_dA, dF_dlam, dF_dgamma, dF_dt0, dF_dK)).T

def _p0_orig(x, y):
    """
    Initial parameter guess:
    A   = range of y
    λ   = inverse std of x
    γ   = inverse range of x
    t₀  = 1.0
    K   = midrange of y
    """
    A   = y.ptp()
    lam   = 1.0 / (x.std() or 1.0)
    gamma   = 1.0 / (x.ptp() or 1.0)
    t0  = 1.0
    K   = y.min() + A / 2
    return (A, lam, gamma, t0, K)

register_model(
    name="original",
    param_names=("A", "λ", "γ", "t0", "K"),
    func=_model_orig,
    jac=_jac_orig,
    p0_builder=_p0_orig,
    bounds=([
        -np.inf, 0, 0, -np.inf, -np.inf
    ], [
        np.inf, np.inf, np.inf, np.inf, np.inf
    ])
)

register_model(
    name="original_regularized",
    param_names=("A", "λ", "γ", "t0", "K"),
    func=_model_orig,
    jac=_jac_orig,
    p0_builder=_p0_orig,
    bounds=([
        -np.inf, 0, 0, -np.inf, -np.inf
    ], [
        np.inf, np.inf, np.inf, np.inf, np.inf
    ]),
    loss='lsq_custom'
)

# Re-parameterized model with greek-style notation:
def _model_reparam(x, A_1, A_2, beta, tau0, K):
    """
    f(x) = exp(-β * x) * (A_1 * log(x + τ0) + A_2) + K
    """
    E = np.exp(-beta * x)
    return E * (A_1 * np.log(x + tau0) + A_2) + K

def _jac_reparam(x, A_1, A_2, beta, tau0, K):
    """
    Jacobian of the reparameterized model:
    Returns ∂f/∂A_1, ∂f/∂A_2, ∂f/∂β, ∂f/∂τ0, ∂f/∂K
    """
    E = np.exp(-beta * x)
    L = np.log(x + tau0)

    dA_1 = E * L
    dA_2 = E
    dbeta = -x * E * (A_1 * L + A_2)
    dtau0 = A_1 * E / (x + tau0)
    dK = np.ones_like(x)
    return np.vstack((dA_1, dA_2, dbeta, dtau0, dK)).T

def _p0_reparam(x, y):
    # Build initial guess based on original parametrization
    A, lam, gamma, t0, K = _p0_orig(x, y)
    
    # Reparameterization:
    # f(x) = A * exp(-λ * (γ x + t0)) * log(γ x + t0) + K
    #      = A' * exp(-β x) * log(x + τ0) + A_2 * exp(-β x) + K
    
    beta = lam * gamma                    # decay rate
    tau0 = t0 / gamma                   # horizontal shift
    A_1 = A * np.exp(-lam * t0)      # log amplitude
    A_2 = A_1 * np.log(gamma)          # pure exp amplitude
    return (A_1, A_2, beta, tau0, K)

register_model(
    name="reparam",
    param_names=("A_1", "A_2", "β", "τ0", "K"),
    func=_model_reparam,
    jac=_jac_reparam,
    p0_builder=_p0_reparam,
    bounds=([
        -np.inf, -np.inf, 0.0, -np.inf, -np.inf
    ], [
        np.inf, np.inf, np.inf, np.inf, np.inf
    ])
)

"""register_model(
    name="reparam_hard_bounds",
    param_names=("A_1", "A_2", "β", "τ0", "K"),
    func=_model_reparam,
    jac=_jac_reparam,
    p0_builder=_p0_reparam,
    bounds=([
        -1e+4, -1e+4, 0.0, -1e+4, -1e+4
    ], [
        1e+4, 1e+4, 1e+4, 1e+4, 1e+4
    ]),
    #loss='param_cost'
)"""

register_model(
    name="reparam_regularized",
    param_names=("A_1", "A_2", "β", "τ0", "K"),
    func=_model_reparam,
    jac=_jac_reparam,
    p0_builder=_p0_reparam,
    bounds=([
        -np.inf, -np.inf, 0.0, -np.inf, -np.inf
    ], [
        np.inf, np.inf, np.inf, np.inf, np.inf
    ]),
    loss='lsq_custom'
)

# No-decay model (B=0)
def _model_no_decay(x, a, c, d):
    return a * np.log(x + c) + d

def _jac_no_decay(x, a, c, d):
    dF_da = np.log(x + c)
    dF_dc = a / (x + c)
    dF_dd = np.ones_like(x)
    return np.vstack((dF_da, dF_dc, dF_dd)).T


def _p0_no_decay(x, y):
    a0, _, c0, d0, _ = _p0_orig(x, y)
    # B=0, so same A0, A1_0, G0, d0
    return (a0, c0, d0)

"""register_model(
    name="no_decay",
    param_names=("a", "c", "d"),
    func=_model_no_decay,
    jac=_jac_no_decay,
    p0_builder=_p0_no_decay,
    bounds=([
        -np.inf, 1e-6, -np.inf
    ], [
        np.inf, np.inf, np.inf
    ])
)"""

# -------------------------------------------------
# Generic numeric Jacobian generator
# -------------------------------------------------
def _numeric_jac(func, eps: float = 1e-6):
    """
    Returns a jacobian function for `func` via central finite differences.
    """
    def jac(x: np.ndarray, *params: float) -> np.ndarray:
        y0 = func(x, *params)
        J = []
        for i in range(len(params)):
            up = list(params)
            dn = list(params)
            up[i] += eps
            dn[i] -= eps
            y_up = func(x, *up)
            y_dn = func(x, *dn)
            deriv = (y_up - y_dn) / (2 * eps)
            J.append(deriv)
        return np.vstack(J).T
    return jac

def first_order_step_response(t: np.ndarray, K: float, tau: float) -> np.ndarray:
    return K * (1 - np.exp(-t / tau))


def _jac_first_order(t: np.ndarray, K: float, tau: float) -> np.ndarray:
    dK = 1 - np.exp(-t / tau)
    dtau = K * (t / tau**2) * np.exp(-t / tau)
    return np.vstack((dK, dtau)).T


def _p0_first_order(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    return (
        np.max(y),             # K
        0.5 * np.max(x)        # tau
    )

"""register_model(
    name="step1",
    param_names=("K", "tau"),
    func=first_order_step_response,
    jac=_jac_first_order,
    p0_builder=_p0_first_order,
    bounds=([0, 0], [np.inf, np.inf]),
)"""

# Second-order step response
def second_order_step_response(t: np.ndarray, K: float, omega_n: float, zeta: float) -> np.ndarray:
    # Underdamped
    if zeta < 1:
        omega_d = omega_n * np.sqrt(1 - zeta**2)
        return K * (1 - (1 / np.sqrt(1 - zeta**2)) * np.exp(-zeta * omega_n * t)
                    * np.sin(omega_d * t + np.arccos(zeta)))
    # Critically damped
    elif np.isclose(zeta, 1.0):
        return K * (1 - np.exp(-omega_n * t) * (1 + omega_n * t))
    # Overdamped
    else:
        r1 = -omega_n * (zeta - np.sqrt(zeta**2 - 1))
        r2 = -omega_n * (zeta + np.sqrt(zeta**2 - 1))
        return K * (1 - (np.exp(r1 * t) * (r2 / (r2 - r1)) + np.exp(r2 * t) * (r1 / (r1 - r2))))

_jac_second_order = _numeric_jac(second_order_step_response)

def _p0_second_order(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    # initialize from first-order fit
    K0, tau0 = _p0_first_order(x, y)
    return (
        K0,             # K
        1.0 / tau0,     # omega_n
        0.5             # zeta
    )

register_model(
    name="step2",
    param_names=("K", "omega_n", "zeta"),
    func=second_order_step_response,
    jac=_jac_second_order,
    p0_builder=_p0_second_order,
    bounds=([0, 0, 0], [np.inf, np.inf, 2.0]),
)

# Generalized fit function
def fit_dataset(
    x: np.ndarray,
    y: np.ndarray,
    *,
    maxfev: int = 200_000,
) -> Dict[str, Dict[str, Any]]:
    """
    Fit all registered models to (x, y).
    Returns a dict mapping model_name -> {"popt", "pcov", "r2", "x_fit", "y_fit", "residuals"}.
    """
    # 1. Filter and normalise
    mask = x >= IGNORE_STEPS_FOR_FIT
    if mask.sum() < 5:
        raise ValueError("Fewer than 5 data points after filtering")
    x, y = x[mask], y[mask]
    x_n, mu_x, sigma_x = _normalise(x)
    y_n, mu_y, sigma_y = _normalise(y)

    results: Dict[str, Dict[str, Any]] = {}
    x_fit = np.linspace(x.min(), x.max(), 500)

    for name, spec in MODELS.items():
        param_names = spec["param_names"]
        # build normalized wrappers
        def model_n(xn, *params):
            x_orig = xn * sigma_x + mu_x
            y_val = spec["func"](x_orig, *params)
            return (y_val - mu_y) / sigma_y
        def jac_n(xn, *params):
            x_orig = xn * sigma_x + mu_x
            return spec["jac"](x_orig, *params) / sigma_y
        # initial guess and bounds
        p0 = spec["p0"](x, y)
        bounds = spec["bounds"]

        if spec['loss'] == 'least_squares':
            popt, pcov = curve_fit(
                model_n, x_n, y_n,
                p0=p0, jac=jac_n,
                bounds=bounds,
                maxfev=maxfev
            )
        elif spec['loss'] == 'param_cost':
            # cost function: mean squared error in normalized space
            def cost(params):
                pred_n = model_n(x_n, *params)
                return np.mean((pred_n - y_n) ** 2)

            # gradient of cost w.r.t. params
            def grad(params):
                resid = model_n(x_n, *params) - y_n                 # (N,)
                J     = jac_n(x_n, *params)                         # (N, P)
                return 2.0 * (J.T @ resid) / resid.size             # (P,)

            res = minimize(
                cost,
                x0=p0,
                jac=grad,
                bounds=list(zip(*spec['bounds'])),
                method="BFGS",
            )
            popt = res.x
            pcov = None

        elif spec['loss'] == 'lsq_custom':

            lam      = 1e-11                      # strength of penalty

            def residuals(p):
                # data part
                r_data = model_n(x_n, *p) - y_n
                # L2 regularisation part
                r_reg  = np.sqrt(lam) * (p)
                return np.concatenate([r_data, r_reg])

            # gradient of cost w.r.t. params
            def grad(params):
                residuals_grad = - 10000000 * lam * np.ones((len(params), len(params)))                                    
                return np.concatenate([jac_n(x_n, *params), residuals_grad], axis=0)                         # (N, P)
            
            res = least_squares(
                residuals, 
                p0,
                jac=grad,
                bounds=bounds)

            popt = res.x
            pcov = None


        # diagnostics
        y_fit = spec["func"](x_fit, *popt)
        resid = y - spec["func"](x, *popt)
        r2 = 1 - resid.dot(resid) / ((y - y.mean())**2).sum()
        aic = len(y) * np.log(resid.dot(resid) / len(y)) + 2 * len(popt)
        results[name] = {
            "param_names": param_names,
            "popt": popt,
            "pcov": pcov,
            "r2": r2,
            "aic": aic,
            "x_fit": x_fit,
            "y_fit": y_fit,
            "residuals": resid,
        }

    return results

def fit_layers(
    pbl: Dict[int, Dict[str, List[Tuple[float, int]]]],
    kind: str = "top1_mean", 
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Fit *topn / median* ratio for every layer in `pbl`.

    Returns
    -------
    params :  dict of shape {name: (L,)}
              names = ('a','b','c','d','f')
    r2      :  (L,)  coefficient of determination for each layer
    """
    L = len(pbl)
    results = [{} for _ in range(L)]

    for i in range(L):
        med     = pbl[i]["median_mean"]
        top     = pbl[i][kind]
        ratio   = [(t/m, step) for (m, step), (t, _) in zip(med, top) if m != 0]
        y = np.array([r[0] for r in ratio], dtype=float)
        x = np.array([r[1] for r in ratio], dtype=float)

        results[i] = fit_dataset(x, y)

    return results

def _get_best_fit_from_results(results: list):
    """Return best-model params, name and r² per layer."""
    model_best = []
    for layer_result in results:
        best_r2   = -np.inf
        best_name = None
        
        for model_name, fit in layer_result.items():
            if fit["r2"] > best_r2:
                best_r2   = fit["r2"]
                best_name = model_name
                best_p    = {k: v for k, v in zip(fit["param_names"], fit["popt"])}
        model_best.append(best_name)
    return model_best


# -------------------------------------------------
# 3.  Plotting wrappers (reuse existing helpers)
# -------------------------------------------------

def _kfmt(x, _pos=None):
    """Tick-label formatter: 0 → 0 k, 20000 → 20 k, 150000 → 150 k."""
    return f"{x/1000:.0f}k"

def _int_step(x, _pos=None):
    return str(int(x))

def plot_all(
    patterns_by_layer,
    model_code: str,
    model_name: str,
    out_dir: Path,
    config: dict
):
    """
    Replicates the three notebook plots *plus* the curve-fit panel for layer 0.
    Delegates most heavy lifting to existing `plot_utils_llm`; only the new
    “ratio + fit” graphic is drawn here.
    """

    out_dir.mkdir(parents=True, exist_ok=True)

    x_axis_formatter = _kfmt if config.get('k_ticks', False) else _int_step

    # ---------- 1 · median & top-3 time-series (per layer) ----------
    # same logic as notebook but wrapped in a helper:
    _plot_time_series(patterns_by_layer, out_dir / "time_series_magnitudes.png",
                      MODEL_TITLE_DICT.get(model_code, model_name), x_axis_formatter)
    
    _plot_ratio_time_series(patterns_by_layer,
                            out_dir / "time_series_ratio.png",
                            MODEL_TITLE_DICT.get(model_code, model_name), x_axis_formatter)

    # ---------- 2 · ratio curves + fit for layer 0, mid, and last ----------
    _plot_ratio_fit_layer_n(patterns_by_layer[0], out_dir / "ratio_fit_layer_0.png",
                           MODEL_TITLE_DICT.get(model_code, model_name), x_axis_formatter, layer_id = 0,)
    mid_n = len(patterns_by_layer)//2
    _plot_ratio_fit_layer_n(patterns_by_layer[mid_n], out_dir / f"ratio_fit_layer_{mid_n}.png",
                           MODEL_TITLE_DICT.get(model_code, model_name), x_axis_formatter, layer_id = mid_n)
    last_n = len(patterns_by_layer) - 1
    _plot_ratio_fit_layer_n(patterns_by_layer[last_n], out_dir / f"ratio_fit_layer_{last_n}.png",
                           MODEL_TITLE_DICT.get(model_code, model_name), x_axis_formatter, layer_id = last_n)
    

    # ---------- 3 · layer‑wise fit parameters + R² ----------
    results  = fit_layers(patterns_by_layer, kind="top1_mean")
    best_model_per_layer = _get_best_fit_from_results(results)

    # ——— dump to JSON for later analysis ———
    with open(out_dir / "layer_fit_params.json", "w") as fp:
        json.dump(_to_json_serializable(results), fp, indent=2)

    from collections import defaultdict
    param_grid   = defaultdict(lambda: defaultdict(list))
    layers_grid  = defaultdict(list)
    chosen_grid  = defaultdict(list)

    # now for each model, collect its params and call a filtered plot
    for layer_idx, layer_result in enumerate(results):
        human_layer = layer_idx + 1                         # 1-based for plots
        for model_name, fit in layer_result.items():
            # store parameter values
            for pname, val in zip(fit["param_names"], fit["popt"]):
                param_grid[model_name][pname].append(val)
            # store layer index
            layers_grid[model_name].append(human_layer)
            # “chosen” mask: True if this model was the best for that layer
            chosen_grid[model_name].append(
                model_name == best_model_per_layer[layer_idx]
            )

        for model_name in param_grid.keys():
            params_to_plot = {
                pname: np.asarray(vals) for pname, vals in param_grid[model_name].items()
            }
            layers = layers_grid[model_name]
            chosen = chosen_grid[model_name]

            outfile = out_dir / f"param_grid_{model_name}.png"
            title   = MODEL_TITLE_DICT.get(model_name, model_name)   # pretty label

            _plot_param_grid(
                params_to_plot,
                outfile,
                title,
                layers=layers,
                chosen=chosen,          # new argument in the updated _plot_param_grid
            )


    r2_dict: Dict[str, List[float]] = {}
    aic_dict: Dict[str, List[float]] = {}
    for layer_id, model_map in enumerate(results):
        for model_name, metrics in model_map.items():
            # ensure a list exists for this model
            r2_dict.setdefault(model_name, []).append(metrics['r2'])
            aic_dict.setdefault(model_name, []).append(metrics['aic'])

    _plot_r2(r2_dict,
             out_dir / "param_r2.png",
             MODEL_TITLE_DICT.get(model_code, model_name))
    _plot_aic(aic_dict,
             out_dir / "param_aic.png",
             MODEL_TITLE_DICT.get(model_code, model_name), invert=True)


def _plot_time_series(pbl, outfile, title, x_axis_formatter):
    """
    Show Top-k curves (left y-axis) and Median (right y-axis) for every layer.

    * 18x14 in canvas, 8 pt tick labels
    * x-ticks formatted as 0 k, 60 k, …
    * median plotted on `ax.twinx()` with its own scale
    """

    L = len(pbl)
    n = math.ceil(math.sqrt(L))              # rows = cols
    fig, axs = plt.subplots(n, n, figsize=(18, 14), sharex=False)
    fig.suptitle(title, fontsize=20, y=0.97)

    kinds_left   = ("top1", "top2", "top3")  # left axis
    colours_left = ("C0",   "C1",   "C2")
    colour_med   = "k"                        # right axis (median)

    for i in range(L):
        ax  = axs[i // n, i % n]
        dat = pbl[i]

        # ---------- left axis : Top-k ----------
        for k, c in zip(kinds_left, colours_left):
            # unpack mean & std at each step
            mean_vals, steps = zip(*dat[f"{k}_mean"])
            std_vals, _        = zip(*dat[f"{k}_std"])
            mean_vals = np.array(mean_vals)
            std_vals  = np.array(std_vals)
            ax.plot(steps, mean_vals, color=c, lw=1.1)
            ax.fill_between(
                steps,
                mean_vals - std_vals,
                mean_vals + std_vals,
                color=c,
                alpha=0.2,
                linewidth=0,
            )

        ax.set_title(f"Layer {i+1}", fontsize=9, pad=2)
        ax.tick_params(labelsize=8, length=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.xaxis.set_major_formatter(x_axis_formatter)
        ax.grid(True, linewidth=0.3, alpha=0.45)

        # ---------- right axis : Median ----------
        values_m, steps_m = zip(*dat["median_mean"])
        std_m, _    = zip(*dat["median_std"])
        values_m = np.array(values_m)
        std_m  = np.array(std_m)
        ax_r = ax.twinx()
        ax_r.plot(steps_m, values_m, color=colour_med, lw=1.1)
        ax_r.fill_between(
            steps_m,
            values_m - std_m,
            values_m + std_m,
            color=colour_med,
            alpha=0.2,
            linewidth=0,
        )
        ax_r.tick_params(labelsize=8, length=2, colors=colour_med)
        ax_r.spines["right"].set_color(colour_med)

        # give the median axis a sensible min/max
        ymin, ymax = min(values_m), max(values_m)
        if ymax == ymin:                      # constant line – avoid zero range
            ymax += 1.0
        pad = 0.1 * (ymax - ymin)
        ax_r.set_ylim(ymin - pad, ymax + pad)

    # hide empty panels if n² > L
    for j in range(L, n*n):
        axs[j // n, j % n].axis("off")

    # -------- global legend --------
    handles = [Line2D([0], [0], color=c, lw=2, label=lbl.capitalize())
               for c, lbl in zip(colours_left, kinds_left)]
    handles.append(Line2D([0], [0], color=colour_med, lw=2, label="Median"))
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.01), fontsize=10)

    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)

# --------------------------------------------------------------------------
# NEW helper : ratio curves (Top‑k / Median) for every layer
# --------------------------------------------------------------------------
def _plot_ratio_time_series(pbl, outfile, title, x_axis_formatter):
    """
    Make an NxN grid; for each layer plot
        •  (Top1 / Median)
        •  (Top2 / Median)
        •  (Top3 / Median)
    on the same y-axis, shading ±1σ around each curve.
    """
    L = len(pbl)
    n = math.ceil(math.sqrt(L))
    fig, axs = plt.subplots(n, n, figsize=(18, 14), sharex=False)
    fig.suptitle(title + " - Top k / Median", fontsize=20, y=0.97)

    kinds   = ("top1", "top2", "top3")
    colours = ("C0",   "C1",   "C2")

    for i in range(L):
        ax  = axs[i // n, i % n]
        dat = pbl[i]

        # shared x-axis: steps from the median series
        steps    = np.array([step for (_, step) in dat["median_mean"]], dtype=float)
        med_mean = np.array([val  for (val, _) in dat["median_mean"]], dtype=float)

        for k, c in zip(kinds, colours):
            top_mean  = np.array([val  for (val, _) in dat[f"{k}_mean"]], dtype=float)
            top_std   = np.array([val  for (val, _) in dat[f"{k}_std"]],  dtype=float)
            ratio_mean = np.divide(top_mean, med_mean, where=med_mean != 0)
            ratio_std  = top_std / med_mean

            ax.plot(   steps, ratio_mean, color=c, lw=1.1)
            ax.fill_between(
                steps,
                ratio_mean - ratio_std,
                ratio_mean + ratio_std,
                color=c,
                alpha=0.2,
                linewidth=0,
            )

        ax.set_title(f"Layer {i+1}", fontsize=9, pad=2)
        ax.tick_params(labelsize=8, length=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.xaxis.set_major_formatter(x_axis_formatter)
        ax.grid(True, linewidth=0.3, alpha=0.45)

    # hide empty panels
    for j in range(L, n * n):
        axs[j // n, j % n].axis("off")

    # global legend
    handles = [
        Line2D([0], [0], color=c, lw=2, label=k.capitalize())
        for k, c in zip(kinds, colours)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.01), fontsize=10)

    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)



def _plot_ratio_fit_layer_n(layer_dict, outfile, title, x_axis_formatter, layer_id=0):
    """
    Plot the Top-k/Median ratios and best-model fit for a single layer,
    showing each datapoint with ±1σ error bars.
    """
    # 1) Build mean ± std ratio series
    steps    = np.array([step for (_, step) in layer_dict["median_mean"]], dtype=float)
    med_mean = np.array([val  for (val, _) in layer_dict["median_mean"]], dtype=float)

    ratios = {}
    for k in ("top1", "top2", "top3"):
        top_mean   = np.array([val  for (val, _) in layer_dict[f"{k}_mean"]], dtype=float)
        top_std    = np.array([val  for (val, _) in layer_dict[f"{k}_std"]],  dtype=float)
        ratio_mean = top_mean / med_mean
        ratio_std  = top_std  / med_mean
        ratios[k]  = {"x": steps, "y": ratio_mean, "yerr": ratio_std}

    # 2) Fit all models to each ratio series
    all_results = {}
    for k, data in ratios.items():
        x, y = data["x"], data["y"]
        all_results[k] = fit_dataset(x, y)

    # 3) Select best model by average R²
    model_names = next(iter(all_results.values())).keys()
    avg_r2 = {
        m: np.mean([all_results[k][m]["r2"] for k in ratios])
        for m in model_names
    }
    best_model = max(avg_r2, key=avg_r2.get)

    # 4) Plot data + fit, and residuals
    colors = dict(top1="C0", top2="C1", top3="C2")
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)

    # configure x-axis formatting on both panels
    for ax in (ax0, ax1):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.xaxis.set_major_formatter(x_axis_formatter)

    for k, data in ratios.items():
        x, y, yerr = data["x"], data["y"], data["yerr"]
        res        = all_results[k][best_model]
        x_fit, y_fit = res["x_fit"], res["y_fit"]
        resid        = res["residuals"]
        r2           = res["r2"]

        # top panel: datapoints with error bars + fit line
        ax0.errorbar(
            x, y,
            yerr=yerr,
            fmt="o",
            color=colors[k],
            label=f"{k} data"
        )
        ax0.plot(
            x_fit, y_fit,
            color=colors[k],
            label=f"{k} fit (R²={r2:.3f})"
        )

        # bottom panel: residuals
        mask = x >= IGNORE_STEPS_FOR_FIT
        ax1.scatter(
            x[mask], resid[mask],
            s=18, color=colors[k],
            label=f"{k} resid"
        )

    ax0.set_ylabel("Top-k / Median")
    ax0.legend()
    ax0.grid(True)

    ax1.axhline(0, ls="--", color="k")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Residual")
    ax1.legend()
    ax1.grid(True)

    fig.suptitle(
        f"{title} — Layer {layer_id+1} — best model: {best_model}",
        fontsize=14,
        y=0.95
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(outfile, dpi=150)
    plt.close(fig)



# --------------------------------------------------------------------------
# 7.  Plot param evolution + R²
# --------------------------------------------------------------------------
def _plot_r2(r2_arrs: Dict[str, np.ndarray], outfile: Path, title: str):

    print(f"Score R2 is: {r2_arrs}")
    # assume all arrays are same length L
    L = len(next(iter(r2_arrs.values())))
    layers = np.arange(1, L + 1)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.suptitle(f"{title} -- $R^2$ Comparison", fontsize=16, y=0.96)

    global_ymin, global_ymax = 1.0, 0.0

    for name, r2_arr in r2_arrs.items():
        ax.plot(layers, r2_arr,
                marker="o", ms=5, lw=1.5,
                label=name)
        # update global y-range
        ymin = max(min(r2_arr) - 0.02, 0.0)
        ymax = min(max(r2_arr) + 0.005, 1.0)
        global_ymin = min(global_ymin, ymin)
        global_ymax = max(global_ymax, ymax)

    ax.set_xlabel("Layer index", fontsize=12)
    ax.set_ylabel(r"$R^2$", fontsize=12)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(labelsize=10)

    ax.set_ylim(global_ymin, global_ymax)
    ax.legend(title="Model", fontsize=10)
    ax.grid(True, alpha=0.35)

    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)

def _plot_aic(aic_arrs: Dict[str, np.ndarray],
              outfile: Path,
              title: str,
              *,
              invert: bool = False,
              pad_ratio: float = 0.05) -> None:
    """
    Compare AIC scores layer-by-layer.

    Parameters
    ----------
    aic_arrs : Dict[str, np.ndarray]
        Mapping  model-name → 1-D array of AIC scores (lower is better).
    outfile : Path
        Where the PNG gets written.
    title : str
        Figure title (text before the “-- AIC Comparison” suffix).
    invert : bool, optional
        If True, the y-axis is flipped so *better* (lower) values appear on top.
        Default False keeps the usual orientation.
    pad_ratio : float, optional
        Fractional padding added above/below the global min/max to avoid crowding.
    """
    print(f"AIC scores: {aic_arrs}")

    L = len(next(iter(aic_arrs.values())))          # assume equal length
    layers = np.arange(1, L + 1)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.suptitle(f"{title} -- AIC Comparison", fontsize=16, y=0.96)

    # find global extremum first, then add a ±pad_ratio margin
    all_scores = np.concatenate(list(aic_arrs.values()))
    ymin, ymax = all_scores.min(), all_scores.max()
    pad = (ymax - ymin) * pad_ratio if ymax > ymin else 1.0
    ymin, ymax = ymin - pad, ymax + pad

    for name, aic_arr in aic_arrs.items():
        ax.plot(layers, aic_arr,
                marker="o", ms=5, lw=1.5,
                label=name)

    ax.set_xlabel("Layer index", fontsize=12)
    ax.set_ylabel("AIC", fontsize=12)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(labelsize=10)

    ax.set_ylim(ymin, ymax)
    if invert:                       # flip so "good" is higher up, if desired
        ax.invert_yaxis()

    ax.legend(title="Model", fontsize=10)
    ax.grid(True, alpha=0.35)

    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)



def _plot_param_grid(
    params: Dict[str, np.ndarray],
    outfile: Path,
    title: str,
    layers: List[int] | None = None,
    chosen: Sequence[int] | Sequence[bool] | None = None,
):
    """
    Plot per-layer fitted parameters for a model.

    Parameters
    ----------
    params : dict[str, ndarray]
        Mapping {parameter_name: values per layer}.  All arrays must have the
        same length M.
    outfile : Path
        Where to save the PNG (dpi=200).
    title : str
        Figure title.
    layers : list[int] | None, default=None
        1-based layer indices corresponding to the parameter vectors.  If
        None, they are taken as [1, …, M].
    chosen : Sequence[int|bool] | None, default=None
        Length-M vector with 1/True for the row (layer) that was selected
        among alternative models and 0/False otherwise.  Selected points are
        highlighted with a red circle.
    """

    param_names = list(params.keys())
    m = len(next(iter(params.values())))
    if layers is None:
        layers = list(range(1, m + 1))
    if chosen is None:
        chosen = np.zeros(m, dtype=bool)
    chosen = np.asarray(chosen, dtype=bool)
    if chosen.size != m:
        raise ValueError(f"'chosen' must have length {m}, got {chosen.size}")

    fig, axs = plt.subplots(
        len(param_names),
        1,
        figsize=(7, 2 * len(param_names)),
        sharex=True,
    )
    fig.suptitle(f"{title} – best-model fit parameters", fontsize=16, y=0.96)

    for ax, pname in zip(np.atleast_1d(axs), param_names):
        y = params[pname]
        ax.plot(layers, y, marker="o", ms=4, lw=1.2)

        # Highlight selected rows
        if chosen.any():
            ax.plot(
                np.asarray(layers)[chosen],
                y[chosen],
                marker="o",
                ms=8,
                mfc="none",
                mec="red",
                mew=1.5,
                linestyle="none",
            )

        ax.set_ylabel(pname, rotation=0, labelpad=15, fontsize=11)
        ax.tick_params(labelsize=9)
        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax.grid(True, alpha=0.3, linestyle="--")

    axs[-1].set_xlabel("Layer index", fontsize=12)
    axs[-1].xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)