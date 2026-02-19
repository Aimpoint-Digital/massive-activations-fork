"""Utilities for layer-wise activation-evolution analysis.

Functions here are pure / stateless so they can be unit-tested.
"""
from __future__ import annotations
import re, json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Sequence, Any
from collections import defaultdict
from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

import math
import numpy as np
from scipy.optimize import curve_fit, minimize, least_squares

from .plot_utils_llm import MODEL_TITLE_DICT
from .time_series_models import MODELS, _normalise

mpl.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

IGNORE_STEPS_FOR_FIT = 0

# Filenames used to persist curve-fit results
FIT_RATIO_FILE = "layer_fit_params.json"
FIT_TOP1_FILE = "layer_fit_params_top1.json"
FIT_MEDIAN_FILE = "layer_fit_params_median.json"

# Subdirectories for organised output
SERIES_DIRNAME = "series"
FIT_PLOTS_DIRNAME = "fits"
PARAMS_DIRNAME = "params"
METRICS_DIRNAME = "metrics"
FIT_PARAM_DIRNAME = "fit_params"

# -------------------------------------------------
# 1.  Data ingestion utilities
# -------------------------------------------------
def load_stats_dir(
    stats_dir: Path,
    *,
    std_ddof: int = 0,
    min_step_if_step_in_name: int = 1000,
    layer_size: Optional[int] = None,
) -> Dict[int, np.ndarray]:
    """
    Read every file in *stats_dir* and return
        {step: array(shape=(4, layer_size))}
    where each array is already *mean-pooled over the batch dim*.

    Args:
        std_ddof: Degrees of freedom for standard deviation (0 = population, 1 = sample).
        min_step_if_step_in_name: Skip files named with "step" below this threshold (except step 0).
        layer_size: Unused; kept for backward compatibility with older callers.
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

        if 'step' in f.name and step < min_step_if_step_in_name and step > 0:
            print(f"Skipping {f.name} – too much data density in lower checkpoints of pythia")
            continue

        # Data shape: (batch, metric, layer_size):
        #   - batch: number of samples in the batch
        #   - metric: 4 measured metrics (top1, top2, top3, median)
        #   - layer_size: number of layers
        data = np.array(eval(f.read_text()), dtype=np.float32)
        
        # We create 3 new metrics: top1_ratio, top2_ratio, top3_ratio
        # top1_ratio = top1 / median
        # top2_ratio = top2 / median
        # top3_ratio = top3 / median
        data = np.concatenate([data, data[:,0:3,:] / data[:,[3,3,3],:]], axis=1)

        # data shape originally: (batch, 4, layer_size)
        # Now (batch, 7, layer size)
        if data.ndim == 3:      # [B, 4, L]
            mins = data.min(axis=0)
            maxs = data.max(axis=0)
            means = data.mean(axis=0)   # -> (4, L)
            stds = data.std(axis=0, ddof=std_ddof)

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
    kinds = ("top1", "top2", "top3", "median", "top1_ratio", "top2_ratio", "top3_ratio")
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

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

@dataclass
class LayerSeries:
    """Simple container for a 1‑D time series with optional error bars."""

    x: np.ndarray
    y: np.ndarray
    yerr: Optional[np.ndarray] = None


class PBLSeriesLoader:
    """Create specific time series from ``patterns_by_layer`` dicts."""

    def __init__(self, pbl: Dict[int, Dict[str, List[Tuple[float, int]]]]):
        self.pbl = pbl

    def top1_series(self) -> List[LayerSeries]:
        series = []
        for i in range(len(self.pbl)):
            vals = self.pbl[i]["top1_mean"]
            err = self.pbl[i]["top1_std"]
            y = np.array([v for v, _ in vals], dtype=float)
            yerr = np.array([v for v, _ in err], dtype=float)
            x = np.array([s for _, s in vals], dtype=float)
            series.append(LayerSeries(x=x, y=y, yerr=yerr))
        return series

    def median_series(self) -> List[LayerSeries]:
        series = []
        for i in range(len(self.pbl)):
            vals = self.pbl[i]["median_mean"]
            err = self.pbl[i]["median_std"]
            y = np.array([v for v, _ in vals], dtype=float)
            yerr = np.array([v for v, _ in err], dtype=float)
            x = np.array([s for _, s in vals], dtype=float)
            series.append(LayerSeries(x=x, y=y, yerr=yerr))
        return series

    def ratio_topk_median(self, k: int, aggregation: str = 'ratio_first') -> List[LayerSeries]:
        """Return (Top-k / Median) series for each layer."""
        series = []
        if aggregation == 'ratio_first':
            for layer in range(len(self.pbl)):
                ratios, steps = zip(*self.pbl[layer][f"top{k}_ratio_mean"])
                stds, _ = [0 for _ in zip(*self.pbl[layer][f"top{k}_ratio_std"])]

                series.append(LayerSeries(x=np.array(steps), y=np.array(ratios), yerr=np.array(stds)))
            
        elif aggregation == 'agg_first':
            for layer in range(len(self.pbl)):
                num_mean = self.pbl[layer][f"top{k}_mean"]
                num_std = self.pbl[layer][f"top{k}_std"]
                denom_mean = self.pbl[layer]["median_mean"]
                denom_std = self.pbl[layer]["median_std"]
                tmp = []
                for (v, s), (d, _), (st, _), (ds, _) in zip(num_mean, denom_mean, num_std, denom_std):
                    if d != 0:
                        ratio = v / d
                        if v != 0:
                            ratio_err = ratio * math.sqrt((st / v) ** 2 + (ds / d) ** 2)
                        else:
                            ratio_err = abs(st / d)
                        tmp.append((ratio, ratio_err, s))
                y = np.array([t[0] for t in tmp], dtype=float)
                yerr = np.array([t[1] for t in tmp], dtype=float)
                x = np.array([t[2] for t in tmp], dtype=float)
                series.append(LayerSeries(x=x, y=y, yerr=yerr))
        return series

    def ratio_top1_median(self) -> List[LayerSeries]:
        return self.ratio_topk_median(1)

    def ratio_top_series(self, ks=(1, 2, 3)) -> Dict[str, List[LayerSeries]]:
        """Return a mapping of Top‑k/Median series for multiple k."""
        out = {}
        for k in ks:
            key = "ratio" if k == 1 else f"ratio{k}"
            out[key] = self.ratio_topk_median(k)
        return out


def compute_layer_fits(loader: PBLSeriesLoader) -> Tuple[list, list, list]:
    """Fit ratio, top‑1 and median series for all layers."""
    ratio_series = loader.ratio_top1_median()
    top1_series = loader.top1_series()
    median_series = loader.median_series()

    ratio_results = fit_layers(ratio_series)
    top1_results = fit_layers(top1_series)
    median_results = fit_layers(median_series)

    return ratio_results, top1_results, median_results


def save_layer_fits(loader: PBLSeriesLoader, out_dir: Path) -> None:
    """Compute fits and store them as JSON files."""
    json_dir = out_dir / FIT_PARAM_DIRNAME
    json_dir.mkdir(parents=True, exist_ok=True)
    ratio, top1, median = compute_layer_fits(loader)
    with open(json_dir / FIT_RATIO_FILE, "w") as fp:
        json.dump(_to_json_serializable(ratio), fp, indent=2)
    with open(json_dir / FIT_TOP1_FILE, "w") as fp:
        json.dump(_to_json_serializable(top1), fp, indent=2)
    with open(json_dir / FIT_MEDIAN_FILE, "w") as fp:
        json.dump(_to_json_serializable(median), fp, indent=2)


def load_layer_fits(out_dir: Path) -> Tuple[list, list, list]:
    """Load previously computed fits from ``out_dir``."""
    json_dir = out_dir / FIT_PARAM_DIRNAME
    with open(json_dir / FIT_RATIO_FILE) as fp:
        ratio = json.load(fp)
    with open(json_dir / FIT_TOP1_FILE) as fp:
        top1 = json.load(fp)
    with open(json_dir / FIT_MEDIAN_FILE) as fp:
        median = json.load(fp)
    return ratio, top1, median


def fit_all(patterns_by_layer, out_dir: Path) -> None:
    """Compute curve fits for ``patterns_by_layer`` and save them to ``out_dir``."""
    loader = PBLSeriesLoader(patterns_by_layer)
    save_layer_fits(loader, out_dir)

    
# -------------------------------------------------
# 2.  Curve-fitting utilities
# -------------------------------------------------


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


def fit_layers(series_by_layer: List[LayerSeries]):
    """Fit time series for each layer."""
    results = []
    for series in series_by_layer:
        x = series.x
        y = series.y
        results.append(fit_dataset(x, y))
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

def plot_series_results(
    series_by_layer: List[LayerSeries],
    results: list,
    series_name: str,
    model_code: str,
    model_name: str,
    out_dir: Path,
    config: dict,
) -> None:
    """Plot diagnostics for a fitted time series."""

    series_dir = out_dir / SERIES_DIRNAME
    fits_dir = out_dir / FIT_PLOTS_DIRNAME / series_name
    params_dir = out_dir / PARAMS_DIRNAME
    metrics_dir = out_dir / METRICS_DIRNAME

    series_dir.mkdir(parents=True, exist_ok=True)
    fits_dir.mkdir(parents=True, exist_ok=True)
    params_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    x_axis_formatter = _kfmt if config.get("k_ticks", False) else _int_step

    _plot_ratio_time_series(
        {series_name: series_by_layer},
        series_dir / f"{series_name}.png",
        MODEL_TITLE_DICT.get(model_code, model_name),
        x_axis_formatter,
    )

    _plot_fit_layer_n(
        series_by_layer[0],
        results[0],
        series_name,
        fits_dir / f"layer_0.png",
        MODEL_TITLE_DICT.get(model_code, model_name),
        x_axis_formatter,
        layer_id=0,
    )
    mid_n = len(series_by_layer) // 2
    _plot_fit_layer_n(
        series_by_layer[mid_n],
        results[mid_n],
        series_name,
        fits_dir / f"layer_{mid_n}.png",
        MODEL_TITLE_DICT.get(model_code, model_name),
        x_axis_formatter,
        layer_id=mid_n,
    )
    last_n = len(series_by_layer) - 1
    _plot_fit_layer_n(
        series_by_layer[last_n],
        results[last_n],
        series_name,
        fits_dir / f"layer_{last_n}.png",
        MODEL_TITLE_DICT.get(model_code, model_name),
        x_axis_formatter,
        layer_id=last_n,
    )

    best_model_per_layer = _get_best_fit_from_results(results)

    param_grid = defaultdict(lambda: defaultdict(list))
    layers_grid = defaultdict(list)
    chosen_grid = defaultdict(list)

    for layer_idx, layer_result in enumerate(results):
        human_layer = layer_idx + 1
        for mname, fit in layer_result.items():
            for pname, val in zip(fit["param_names"], fit["popt"]):
                param_grid[mname][pname].append(val)
            layers_grid[mname].append(human_layer)
            chosen_grid[mname].append(mname == best_model_per_layer[layer_idx])

    for mname in param_grid.keys():
        params_to_plot = {
            pname: np.asarray(vals) for pname, vals in param_grid[mname].items()
        }
        layers = layers_grid[mname]
        chosen = chosen_grid[mname]

        outfile = params_dir / f"{series_name}_{mname}.png"
        title = MODEL_TITLE_DICT.get(mname, mname)

        _plot_param_grid(
            params_to_plot,
            outfile,
            title,
            layers=layers,
            chosen=chosen,
        )

    r2_dict: Dict[str, List[float]] = {}
    aic_dict: Dict[str, List[float]] = {}
    for layer_id, model_map in enumerate(results):
        for mname, metrics in model_map.items():
            r2_dict.setdefault(mname, []).append(metrics["r2"])
            aic_dict.setdefault(mname, []).append(metrics["aic"])

    _plot_r2(
        r2_dict,
        metrics_dir / f"r2_{series_name}.png",
        MODEL_TITLE_DICT.get(model_code, model_name),
    )
    _plot_aic(
        aic_dict,
        metrics_dir / f"aic_{series_name}.png",
        MODEL_TITLE_DICT.get(model_code, model_name),
        invert=True,
    )

def plot_series_simple_fits(
    series_by_layer: List[LayerSeries],
    results: List[Dict[str, Any]],
    series_name: str,
    model_code: str,
    model_name: str,
    out_dir: Path,
    config: dict,
    layer_ids: Optional[List[int]] = None,
) -> None:
    """
    Generate simplified fit-only plots (no residuals, no std) for the specified layers.
    If layer_ids is None, defaults to [0, mid, last].
    """
    fits_dir = out_dir / FIT_PLOTS_DIRNAME / series_name / "simple_fits"
    fits_dir.mkdir(parents=True, exist_ok=True)

    # choose the 0/mid/last layers by default
    n_layers = len(series_by_layer)
    if layer_ids is None:
        mid_small = 2 * n_layers // 5
        mid_mid = 3 * n_layers // 5
        mid_later = 4 * n_layers // 5
        layer_ids = [0, mid_small, mid_mid, mid_later, n_layers - 1]

    x_axis_formatter = _kfmt if config.get("k_ticks", False) else _int_step
    title_base = MODEL_TITLE_DICT.get(model_code, model_name)

    for layer_idx in layer_ids:
        series = series_by_layer[layer_idx]
        layer_result = results[layer_idx]

        outfile = fits_dir / f"layer_{layer_idx}_simplified.png"
        _plot_fit_layer_n_simple(
            series=series,
            layer_result=layer_result,
            quantity=series_name,
            outfile=outfile,
            title=title_base,
            x_axis_formatter=x_axis_formatter,
            layer_id=layer_idx,
        )



def plot_time_series(
    pbl: Dict[int, Dict[str, List[Tuple[float, int]]]],
    out_dir: Path,
    title: str,
    k_ticks: bool = False,
) -> None:
    """Plot Top-k and median activation series for every layer."""

    series_dir = out_dir / SERIES_DIRNAME
    series_dir.mkdir(parents=True, exist_ok=True)
    x_axis_formatter = _kfmt if k_ticks else _int_step

    outfile = series_dir / "magnitudes.png"

    # 18×14 in canvas, 8 pt tick labels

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
def _plot_ratio_time_series(series_map: Dict[str, List[LayerSeries]], outfile, title, x_axis_formatter):
    """Plot one or more per-layer time series on an ``n×n`` grid."""

    L = len(next(iter(series_map.values())))
    n = math.ceil(math.sqrt(L))
    fig, axs = plt.subplots(n, n, figsize=(18, 14), sharex=False)
    fig.suptitle(title, fontsize=20, y=0.97)

    names = list(series_map.keys())
    colours = [f"C{i}" for i in range(len(names))]

    for i in range(L):
        ax = axs[i // n, i % n]

        for name, colour in zip(names, colours):
            s = series_map[name][i]
            ax.plot(s.x, s.y, color=colour, lw=1.1)
            if s.yerr is not None:
                ax.fill_between(
                    s.x,
                    s.y - s.yerr,
                    s.y + s.yerr,
                    color=colour,
                    alpha=0.2,
                    linewidth=0,
                )

        ax.set_title(f"Layer {i+1}", fontsize=9, pad=2)
        ax.tick_params(labelsize=8, length=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.xaxis.set_major_formatter(x_axis_formatter)
        ax.grid(True, linewidth=0.3, alpha=0.45)

    for j in range(L, n * n):
        axs[j // n, j % n].axis("off")

    handles = [Line2D([0], [0], color=c, lw=2, label=name) for c, name in zip(colours, names)]
    fig.legend(handles=handles, loc="lower center", ncol=len(names),
               bbox_to_anchor=(0.5, 0.01), fontsize=10)

    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)



def _plot_fit_layer_n(
    series: LayerSeries,
    layer_result: Dict[str, Any],
    quantity: str,
    outfile: Path,
    title: str,
    x_axis_formatter,
    layer_id: int = 0,
):
    """Plot a single-layer series with best-model fit and residuals."""

    # Determine best model by R²
    best_model = max(layer_result.items(), key=lambda kv: kv[1]["r2"])[0]
    best_res = layer_result[best_model]

    x, y, yerr = series.x, series.y, series.yerr
    x_fit = x
    y_fit = MODELS[best_model]["func"](x_fit, *best_res["popt"])
    resid = np.asarray(best_res["residuals"], dtype=float)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)

    for ax in (ax0, ax1):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.xaxis.set_major_formatter(x_axis_formatter)

    ax0.errorbar(x, y, yerr=yerr, fmt="o", color="C0", label="data")
    ax0.plot(x_fit, y_fit, color="C1", label=f"fit ({best_model})")
    ax0.set_ylabel(quantity)
    ax0.legend()
    ax0.grid(True)

    mask = x >= IGNORE_STEPS_FOR_FIT
    ax1.scatter(x[mask], resid[mask], s=18, color="C0")
    ax1.axhline(0, ls="--", color="k")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Residual")
    ax1.grid(True)

    fig.suptitle(
        f"{title} — Layer {layer_id+1} — best model: {best_model}, R2: {best_res['r2']}",
        fontsize=14,
        y=0.95,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(outfile, dpi=150)
    plt.close(fig)

def _plot_fit_layer_n_simple(
    series: LayerSeries,
    layer_result: Dict[str, Any],
    quantity: str,
    outfile: Path,
    title: str,
    x_axis_formatter,
    layer_id: int = 0,
):
    """Plot a single-layer series with best-model fit (no residuals, no std shading)."""

    # pick best model by highest R²
    best_model, best_res = max(
        layer_result.items(), key=lambda kv: kv[1]["r2"]
    )

    x = np.asarray(series.x, dtype=float)
    y = np.asarray(series.y, dtype=float)
    x_fit = np.linspace(x.min(), x.max(), 500)
    y_fit = MODELS[best_model]["func"](x_fit, *best_res["popt"])

    fig, ax = plt.subplots(figsize=(8, 5))

    # format x-axis
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.xaxis.set_major_formatter(x_axis_formatter)

    # plot data points (no error bars)
    ax.scatter(x, y, s=20, color="C0", label="data")

    # plot fit curve
    ax.plot(x_fit, y_fit, color="C1", lw=1.5, label=f"fit")

    ax.set_xlabel("Step")
    ax.set_ylabel(quantity)
    ax.set_title(f"{title} — Layer {layer_id+1}", fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.4)

    # annotate R² in the corner
    r2 = best_res["r2"]
    ax.text(
        0.98, 0.02,
        f"$R^2$ = {r2:.3f}",
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.7)
    )

    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)



# --------------------------------------------------------------------------
# 7.  Plot param evolution + R²
# --------------------------------------------------------------------------
def _average_r2_by_model(
    results: List[Dict[str, Dict[str, Any]]]
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """Return mean R² and layer counts per hypothesis."""
    per_model: Dict[str, List[float]] = defaultdict(list)
    for layer_result in results:
        for model_name, metrics in layer_result.items():
            r2 = metrics.get("r2")
            if r2 is None:
                continue
            per_model[model_name].append(float(r2))

    avg: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for model_name, values in per_model.items():
        if not values:
            continue
        avg[model_name] = float(np.mean(values))
        counts[model_name] = len(values)
    return avg, counts


def build_average_r2_table(
    results_by_model: Dict[str, Dict[str, List[Dict[str, Dict[str, Any]]]]],
    *,
    title: str,
    series_order: Optional[Sequence[str]] = None,
) -> str:
    """Build markdown tables with model codes as columns and hypotheses as rows."""
    if not results_by_model:
        raise ValueError("results_by_model cannot be empty")

    model_codes = sorted(results_by_model.keys())
    available_series = sorted(
        {
            series_name
            for model_map in results_by_model.values()
            for series_name in model_map.keys()
        }
    )
    if series_order is None:
        series_names = available_series
    else:
        series_names = [series_name for series_name in series_order if series_name in available_series]

    if not series_names:
        raise ValueError("No overlapping series found to build average R^2 table")

    lines = [
        f"# Average $R^2$ by hypothesis: {title}",
        "",
        "Averages are computed over all fitted layers.",
        "",
    ]

    table_count = 0
    for series_name in series_names:
        avg_by_model: Dict[str, Dict[str, float]] = {}
        hypotheses = set()
        for model_code in model_codes:
            series_results = results_by_model.get(model_code, {}).get(series_name)
            if not series_results:
                continue
            avg_r2, _ = _average_r2_by_model(series_results)
            if not avg_r2:
                continue
            avg_by_model[model_code] = avg_r2
            hypotheses.update(avg_r2.keys())

        if not hypotheses:
            continue

        anchor_model = next(
            (model_code for model_code in model_codes if model_code in avg_by_model),
            None,
        )
        if anchor_model is None:
            continue

        ordered_hypotheses = sorted(
            hypotheses,
            key=lambda hypothesis: avg_by_model[anchor_model].get(hypothesis, -np.inf),
            reverse=True,
        )

        lines.append(f"## {series_name}")
        lines.append("")
        header = ["Model hypothesis"] + model_codes
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for hypothesis in ordered_hypotheses:
            row = [hypothesis]
            for model_code in model_codes:
                avg_r2 = avg_by_model.get(model_code, {}).get(hypothesis)
                row.append(f"{avg_r2:.4f}" if avg_r2 is not None else "NA")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        table_count += 1

    if table_count == 0:
        raise ValueError("Could not build any average R^2 tables from provided results")

    return "\n".join(lines).rstrip() + "\n"


def save_average_r2_table(
    results_by_model: Dict[str, Dict[str, List[Dict[str, Dict[str, Any]]]]],
    out_dir: Path,
    *,
    title: str,
    series_order: Optional[Sequence[str]] = None,
    filename: str = "average_r2_by_hypothesis.md",
) -> Path:
    """Save average-R² summary table under the metrics directory."""
    metrics_dir = out_dir / METRICS_DIRNAME
    metrics_dir.mkdir(parents=True, exist_ok=True)
    table_text = build_average_r2_table(
        results_by_model,
        title=title,
        series_order=series_order,
    )
    out_path = metrics_dir / filename
    out_path.write_text(table_text)
    return out_path


def _plot_r2(r2_arrs: Dict[str, np.ndarray], outfile: Path, title: str):
    
    # assume all arrays are same length L
    L = len(next(iter(r2_arrs.values())))
    layers = np.arange(1, L + 1)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.suptitle(f"{title} — $R^2$ Per Layer", fontsize=16, y=0.96)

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

        print(f"Average R2 for {name}: {sum(r2_arr)/len(r2_arr)}")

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
    layers: Optional[List[int]] = None,
    chosen: Optional[Sequence[int] | Sequence[bool]] = None,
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
    layers : Optional[List[int]], default=None
        1-based layer indices corresponding to the parameter vectors.  If
        None, they are taken as [1, …, M].
    chosen : Optional[Sequence[int|bool]], default=None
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
