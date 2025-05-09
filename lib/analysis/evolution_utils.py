"""Utilities for layer-wise activation-evolution analysis.

Functions here are pure / stateless so they can be unit-tested.
"""
from __future__ import annotations
import re, json
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import defaultdict

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

import math
import numpy as np
from scipy.optimize import curve_fit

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
        data = np.array(eval(f.read_text()), dtype=np.float32)
        # data shape originally: (batch, 4, layer_size)
        if data.ndim == 3:      # [B, 4, L]
            data = data.mean(axis=0)   # -> (4, L)
        stats[step] = data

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
    layer_size = list(stats.values())[0].shape[1]
    pbl = {layer_id: {k: [] for k in kinds} for layer_id in range(layer_size)}

    for step, arr in stats.items():            # arr shape (4, L)
        for i in range(layer_size):
            pbl[i]["top1"].append((arr[0, i], step))
            pbl[i]["top2"].append((arr[1, i], step))
            pbl[i]["top3"].append((arr[2, i], step))
            pbl[i]["median"].append((arr[3, i], step))

    # chronological order → prettier plots
    for i in range(layer_size):
        for k in kinds:
            pbl[i][k].sort(key=lambda t: t[1])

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
    }

def _normalise(arr):
    "Normalizes an array of values. Useful for all models"
    mu, sigma = arr.mean(), arr.std() or 1.0
    return (arr - mu) / sigma, mu, sigma

# Original parametrization
def _model_orig(x, a, b, c, d, f):
    g = f * x + c
    return a * np.exp(-b * g) * np.log(g) + d

def _jac_orig(x, a, b, c, d, f):
    g = f * x + c
    dF_da = np.exp(-b * g) * np.log(g)
    dF_db = -a * g * np.exp(-b * g) * np.log(g)
    dF_dc = a * np.exp(-b * g) * (-b * np.log(g) + 1 / g)
    dF_dd = np.ones_like(x)
    dF_df = a * np.exp(-b * g) * (-b * np.log(g) + 1 / g) * x
    return np.vstack((dF_da, dF_db, dF_dc, dF_dd, dF_df)).T

def _p0_orig(x, y):
    return (
        y.ptp(),                     # a
        1.0 / (x.std() or 1.0),      # b
        1.0,                         # c
        y.min() + y.ptp() / 2,       # d
        1.0 / (x.ptp() or 1.0),      # f
    )

register_model(
    name="original",
    param_names=("a", "b", "c", "d", "f"),
    func=_model_orig,
    jac=_jac_orig,
    p0_builder=_p0_orig,
    bounds=([
        -np.inf, 0, -np.inf, -np.inf, 0
    ], [
        np.inf, np.inf, np.inf, np.inf, np.inf
    ])
)

# Re-parameterized model
def _model_reparam(x, A, A1, B, G, d):
    E = np.exp(-B * x)
    return A * E * np.log(x + G) + A1 * E + d

def _jac_reparam(x, A, A1, B, G, d):
    E = np.exp(-B * x)
    L = np.log(x + G)
    dA  = E * L
    dA1 = E
    dB  = -x * (A * E * L + A1 * E)
    dG  = A * E * (1.0 / (x + G))
    dd  = np.ones_like(x)
    return np.vstack((dA, dA1, dB, dG, dd)).T

def _p0_reparam(x, y):
    # build from orig p0
    a0, b0, c0, d0, f0 = _p0_orig(x, y)
    B0 = b0 * f0
    G0 = c0 / f0
    A0 = a0 * np.exp(-b0 * c0)
    A1_0 = A0 * np.log(f0)
    return (A0, A1_0, B0, G0, d0)

register_model(
    name="reparam",
    param_names=("A", "A1", "B", "G", "d"),
    func=_model_reparam,
    jac=_jac_reparam,
    p0_builder=_p0_reparam,
    bounds=([
        -np.inf, -np.inf, 0.0, 1e-6, -np.inf
    ], [
        np.inf, np.inf, np.inf, np.inf, np.inf
    ])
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

register_model(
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

        popt, pcov = curve_fit(
            model_n, x_n, y_n,
            p0=p0, jac=jac_n,
            bounds=bounds,
            maxfev=maxfev
        )

        # diagnostics
        y_fit = spec["func"](x_fit, *popt)
        resid = y - spec["func"](x, *popt)
        r2 = 1 - resid.dot(resid) / ((y - y.mean())**2).sum()
        results[name] = {
            "param_names": param_names,
            "popt": popt,
            "pcov": pcov,
            "r2": r2,
            "x_fit": x_fit,
            "y_fit": y_fit,
            "residuals": resid,
        }

    return results

def fit_layers(
    pbl: Dict[int, Dict[str, List[Tuple[float, int]]]],
    kind: str = "top1", 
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
        med     = pbl[i]["median"]
        top     = pbl[i][kind]
        ratio   = [(t/m, step) for (m, step), (t, _) in zip(med, top) if m != 0]
        y = np.array([r[0] for r in ratio], dtype=float)
        x = np.array([r[1] for r in ratio], dtype=float)

        results[i] = fit_dataset(x, y)

    return results

def _get_best_fit_from_results(results: list) -> list:
    L = len(results)
    params = [{} for _ in range(L)]
    model_types = [None for _ in range(L)]
    r2_arr = [0 for _ in range(L)]
    for i, result in enumerate(results):
        for model_type, fit_data in result.items():
            if fit_data['r2'] > r2_arr[i]:
                params[i] = {name: param for name, param in zip(fit_data['param_names'], fit_data['popt'])}
                model_types[i] = model_type
                r2_arr[i] = fit_data['r2']

    return params, model_types, r2_arr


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
    results  = fit_layers(patterns_by_layer, kind="top1")
    params, model_types, r2_arrs = _get_best_fit_from_results(results)

    # ——— dump to JSON for later analysis ———
    with open(out_dir / "layer_fit_params.json", "w") as fp:
        json.dump(_to_json_serializable(results), fp, indent=2)

    layers_by_model = defaultdict(list)
    for layer_idx, m in enumerate(model_types):
        layers_by_model[m].append(layer_idx)

    # now for each model, collect its params and call a filtered plot
    for model_name, layer_idxs in layers_by_model.items():
        # build a param→array only for those layers
        i0 = layer_idxs[0]
        filtered_params = {
            pname: np.array([ params[i][pname] for i in layer_idxs ])
            for pname in params[i0].keys()
        }
        # define an outfile per model
        out = out_dir / f"param_grid_{model_name}.png"
        # call a new helper that takes the subset + their true layer numbers (+1 for human)
        _plot_param_grid(
            filtered_params,
            out,
            MODEL_TITLE_DICT.get(model_code, model_name) + f" — {model_name}",
            layer_idxs
        )

    r2_dict: Dict[str, List[float]] = {}
    for layer_id, model_map in enumerate(results):
        for model_name, metrics in model_map.items():
            # ensure a list exists for this model
            r2_dict.setdefault(model_name, []).append(metrics['r2'])

    _plot_r2(r2_dict,
             out_dir / "param_r2.png",
             MODEL_TITLE_DICT.get(model_code, model_name))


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

    def kfmt(x, _):                           # 100000 → 100k
        return f"{x/1000:.0f}k" if x >= 1000 else f"{x:g}"

    for i in range(L):
        ax  = axs[i // n, i % n]
        dat = pbl[i]

        # ---------- left axis : Top-k ----------
        for k, c in zip(kinds_left, colours_left):
            steps  = [s for _, s in dat[k]]
            values = [v for v, _ in dat[k]]
            ax.plot(steps, values, color=c, lw=1.1)

        ax.set_title(f"Layer {i+1}", fontsize=9, pad=2)
        ax.tick_params(labelsize=8, length=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.xaxis.set_major_formatter(x_axis_formatter)
        ax.grid(True, linewidth=0.3, alpha=0.45)

        # ---------- right axis : Median ----------
        steps_m  = [s for _, s in dat["median"]]
        values_m = [v for v, _ in dat["median"]]
        ax_r = ax.twinx()
        ax_r.plot(steps_m, values_m, color=colour_med, lw=1.1)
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
    on the same y‑axis.

    Ticks / fonts match the regular time‑series grid.
    """

    L   = len(pbl)
    n   = math.ceil(math.sqrt(L))
    fig, axs = plt.subplots(n, n, figsize=(18, 14), sharex=False)
    fig.suptitle(title + " – Top k / Median", fontsize=20, y=0.97)

    kinds   = ("top1", "top2", "top3")
    colours = ("C0",   "C1",   "C2")

    for i in range(L):
        ax  = axs[i // n, i % n]
        dat = pbl[i]

        # build ratios
        steps = [s for _, s in dat["median"]]
        med   = np.array([v for v, _ in dat["median"]], dtype=float)  # shape (T,)

        for k, c in zip(kinds, colours):
            top_vals = np.array([v for v, _ in dat[k]], dtype=float)
            ratio    = np.divide(top_vals, med, where=med != 0)
            ax.plot(steps, ratio, color=c, lw=1.1)

        ax.set_title(f"Layer {i+1}", fontsize=9, pad=2)
        ax.tick_params(labelsize=8, length=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.xaxis.set_major_formatter(x_axis_formatter)
        ax.grid(True, linewidth=0.3, alpha=0.45)

    # hide empty panels
    for j in range(L, n * n):
        axs[j // n, j % n].axis("off")

    # global legend
    handles = [Line2D([0], [0], color=c, lw=2, label=k.capitalize())
               for k, c in zip(kinds, colours)]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.01), fontsize=10)

    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)



def _plot_ratio_fit_layer_n(layer_dict, outfile, title, x_axis_formatter, layer_id=0):
    # 1) build the three ratio series
    med  = layer_dict["median"]
    ratios = {}

    for k in ("top1", "top2", "top3"):
        ratios[k] = np.array(
            [(t/m, step) for (m, step), (t, _) in zip(med, layer_dict[k]) if m != 0.0],
            dtype=[("y", "f4"), ("x", "f4")]
        )

    # 2) fit ALL models to each k, collect results
    all_results = {}   # all_results[k][model_name] = {popt, r2, x_fit, y_fit, residuals}
    for k, arr in ratios.items():
        x, y = arr["x"], arr["y"]
        res_dict = fit_dataset(x, y)  # returns dict model_name -> result dict
        all_results[k] = res_dict

    # 3) decide best model for this layer by average R² over the three ks
    #    assume each res_dict has the same keys
    model_names = next(iter(all_results.values())).keys()
    avg_r2 = {}
    for m in model_names:
        scores = [ all_results[k][m]["r2"] for k in ratios ]
        avg_r2[m] = sum(scores) / len(scores)
    best_model = max(avg_r2, key=avg_r2.get)

    # 4) now plot data + best‐model fit + residuals
    colors = dict(top1="C0", top2="C1", top3="C2")
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)

    for k, arr in ratios.items():
        x, y = arr["x"], arr["y"]
        res = all_results[k][best_model]
        x_fit, y_fit = res["x_fit"], res["y_fit"]
        resid = res["residuals"]
        r2 = res["r2"]

        for ax in (ax0, ax1):
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.xaxis.set_major_formatter(x_axis_formatter)

        # top panel: data & fit
        ax0.scatter(x, y,      s=18, color=colors[k], label=f"{k} data")
        ax0.plot(  x_fit, y_fit, color=colors[k],
                  label=f"{k} fit (R²={r2:.3f})")

        # bottom panel: residuals
        mask = x >= IGNORE_STEPS_FOR_FIT
        ax1.scatter(x[mask], resid[mask],
                    s=18, color=colors[k], label=f"{k} resid")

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

    print(f"R2 is: {r2_arrs}")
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



def _plot_param_grid(
    params: Dict[str, np.ndarray],
    outfile: Path,
    title: str,
    layers: List[int] = None,
):
    """
    params : dict { param_name: array_shape=(M,) }
    layers : list of M layer-indices (1-based) where these params came from
    """

    param_names = list(params.keys())
    if layers is None:
        layers = [i for i in range(1, len(next(params.values())) + 1)]

    fig, axs = plt.subplots(len(param_names), 1, figsize=(7, 2 * len(param_names)), sharex=True)
    fig.suptitle(title + " –  best-model fit parameters", fontsize=16, y=0.96)

    for ax, pname in zip(axs, param_names):
        ax.plot(layers, params[pname], marker="o", ms=4, lw=1.2)
        ax.set_ylabel(pname, rotation=0, labelpad=15, fontsize=11)
        ax.tick_params(labelsize=9)
        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax.grid(True, alpha=0.3, linestyle="--")

    axs[-1].set_xlabel("Layer index", fontsize=12)
    axs[-1].xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)
