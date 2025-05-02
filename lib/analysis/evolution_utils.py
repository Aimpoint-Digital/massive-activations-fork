"""Utilities for layer-wise activation-evolution analysis.

Functions here are pure / stateless so they can be unit-tested.
"""
from __future__ import annotations
import re, json, logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

log = logging.getLogger(__name__)

import matplotlib as mpl
mpl.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

IGNORE_STEPS_FOR_FIT = 0

# -------------------------------------------------
# 2.  Raw-stats ingestion
# -------------------------------------------------
def load_stats_dir(stats_dir: Path) -> Dict[int, np.ndarray]:
    """
    Read every file in *stats_dir* and return
        {step: array(shape=(4, layer_size))}
    where each array is already *mean-pooled over the batch dim*.
    """
    import ast  # safer than `eval`

    stats: Dict[int, np.ndarray] = {}
    for f in sorted(stats_dir.iterdir()):
        if not f.stem.startswith('exp2'):
            continue
        step_match = re.search(r"(?:step|ckpt_)(\d+)", f.name)
        if not step_match:
            log.warning("Skipping %s – no 'stepXXXX' or 'ckpt_XXX' in name", f.name)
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
        log.debug("Loaded step=%d  shape=%s", step, data.shape)

    if not stats:
        raise RuntimeError(f"No usable files found in {stats_dir}")

    return stats


# -------------------------------------------------
# 3.  Core data structure: patterns_by_layer[layer][kind] = List[(val, step)]
# -------------------------------------------------
def build_patterns_by_layer(
    stats: Dict[int, np.ndarray],
) -> Dict[int, Dict[str, List[Tuple[float, int]]]]:
    kinds = ("top1", "top2", "top3", "median")
    layer_size = list(stats.values())[0].shape[1]
    pbl = {i: {k: [] for k in kinds} for i in range(layer_size)}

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


# -------------------------------------------------
# 4.  Curve-fitting utilities
#     (exactly the logic you prototyped in the notebook, just function-ised)
# -------------------------------------------------
from scipy.optimize import curve_fit


def _model(x, a, b, c, d, f):
    g = f * x + c
    return a * np.exp(-b * g) * np.log(g) + d


def _jacobian(x, a, b, c, d, f):
    g = f * x + c
    dF_da = np.exp(-b * g) * np.log(g)
    dF_db = -a * g * np.exp(-b * g) * np.log(g)
    dF_dc = a * np.exp(-b * g) * (-b * np.log(g) + 1 / g)
    dF_dd = np.ones_like(x)
    dF_df = a * np.exp(-b * g) * (-b * np.log(g) + 1 / g) * x
    return np.vstack((dF_da, dF_db, dF_dc, dF_dd, dF_df)).T


def _normalise(arr):
    mu, sigma = arr.mean(), arr.std() or 1.0
    return (arr - mu) / sigma, mu, sigma



def fit_dataset(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bounds: Optional[Tuple[Tuple, Tuple]] = None,
    maxfev: int = 200_000,
):
    """
    Fit the damped‑log model, *ignoring all points where x < IGNORE_STEPS_FOR_FIT*.

    Returns
    -------
    popt, pcov, x_fit, y_fit, residuals, r2
    »

    Notes
    -----
    •  Normalisation, residuals and R² are computed **only on the retained
       points**.  
    •  The smooth curve `x_fit/y_fit` still spans the full retained range for
       prettier plotting.
    """
    # ------------------------------------------------------------------  
    # 0.  Keep only x >= IGNORE_STEPS_FOR_FIT
    # ------------------------------------------------------------------
    mask = x >= IGNORE_STEPS_FOR_FIT
    if mask.sum() < 5:
        raise ValueError("Fewer than 5 data points remain after x >= IGNORE_STEPS_FOR_FIT filter")

    x = x[mask]
    y = y[mask]

    # ------------------------------------------------------------------  
    # 1.  Normalise
    # ------------------------------------------------------------------
    x_n, μx, σx = _normalise(x)
    y_n, μy, σy = _normalise(y)

    def model_n(x_n_, a, b, c, d, f):
        x_orig = x_n_ * σx + μx
        return (_model(x_orig, a, b, c, d, f) - μy) / σy

    def jac_n(x_n_, *p):
        x_orig = x_n_ * σx + μx
        return _jacobian(x_orig, *p) / σy

    # ------------------------------------------------------------------  
    # 2.  Initial guess
    # ------------------------------------------------------------------
    p0 = (
        y.ptp(),                       # a
        1.0 / (x.std() or 1.0),        # b
        1.0,                           # c
        y.min() + y.ptp() / 2,         # d
        1.0 / (x.ptp() or 1.0),        # f
    )

    # ------------------------------------------------------------------  
    # 3.  Weighted non‑linear least‑squares
    # ------------------------------------------------------------------
    popt, pcov = curve_fit(
        model_n, x_n, y_n,
        p0=p0, jac=jac_n,
        bounds=bounds or ([-np.inf, 0, -np.inf, -np.inf, 0],
                          [ np.inf,  np.inf,  np.inf,  np.inf, np.inf]),
        maxfev=maxfev
    )

    # ------------------------------------------------------------------  
    # 4.  Diagnostics & smooth curve
    # ------------------------------------------------------------------
    x_fit = np.linspace(x.min(), x.max(), 500)
    y_fit = _model(x_fit, *popt)

    residuals = y - _model(x, *popt)
    r2 = 1 - residuals.dot(residuals) / ((y - y.mean()) ** 2).sum()

    return popt, pcov, x_fit, y_fit, residuals, r2


from typing import List, Dict, Tuple

def fit_layers(
    pbl: Dict[int, Dict[str, List[Tuple[float, int]]]],
    kind: str = "top1", 
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Fit *kind / median* ratio for every layer in `pbl`.

    Returns
    -------
    params :  dict of shape {name: (L,)}
              names = ('a','b','c','d','f')
    r2      :  (L,)  coefficient of determination for each layer
    """
    L = len(pbl)
    param_names = ("a", "b", "c", "d", "f")
    params = {k: np.zeros(L) for k in param_names}
    r2_arr = np.zeros(L)

    for i in range(L):
        med     = pbl[i]["median"]
        top     = pbl[i][kind]
        ratio   = [(t/m, step) for (m, step), (t, _) in zip(med, top) if m != 0]
        y = np.array([r[0] for r in ratio], dtype=float)
        x = np.array([r[1] for r in ratio], dtype=float)

        popt, pcov, *_ , r2 = fit_dataset(x, y)        # reuse the earlier helper
        for name, val in zip(param_names, popt):
            params[name][i] = val
        r2_arr[i] = r2

    return params, r2_arr



# -------------------------------------------------
# 5.  Plotting wrappers (reuse existing helpers)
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
    from plot_utils_llm import plot_layer_ax, MODEL_TITLE_DICT
    import matplotlib.pyplot as plt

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
    params, r2_arr = fit_layers(patterns_by_layer, kind="top1")
    _plot_param_grid(params,
                    out_dir / "param_grid.png",
                    MODEL_TITLE_DICT.get(model_code, model_name))

    _plot_r2(r2_arr,
             out_dir / "param_r2.png",
             MODEL_TITLE_DICT.get(model_code, model_name))



def _plot_time_series(pbl, outfile, title, x_axis_formatter):
    """
    Show Top-k curves (left y-axis) and Median (right y-axis) for every layer.

    * 18x14 in canvas, 8 pt tick labels
    * x-ticks formatted as 0 k, 60 k, …
    * median plotted on `ax.twinx()` with its own scale
    """
    import math
    import matplotlib.pyplot as plt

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
    import math
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D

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



def _plot_ratio_fit_layer_n(layer_dict, outfile, title, x_axis_formatter, layer_id = 0):
    import matplotlib.pyplot as plt

    # Build ratio arrays exactly like the notebook
    med  = layer_dict["median"]
    data = {k: layer_dict[k] for k in ("top1", "top2", "top3")}

    ratios = {}
    for k in data:
        ratios[k] = np.array(
            [(t/m, step) for (m, step), (t, _) in zip(med, data[k]) if m != 0.0],
            dtype=[("y", "f4"), ("x", "f4")]
        )

    colors = dict(top1="C0", top2="C1", top3="C2")
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)

    for k, arr in ratios.items():
        x, y = arr["x"], arr["y"]
        popt, *_ , resid, r2 = fit_dataset(x, y)
        x_fit = np.linspace(x.min(), x.max(), 400)
        y_fit = _model(x_fit, *popt)

        ax0.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax0.xaxis.set_major_formatter(x_axis_formatter)
        ax1.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax1.xaxis.set_major_formatter(x_axis_formatter)

        ax0.scatter(x, y, s=18, color=colors[k], label=f"{k} data")
        ax0.plot(x_fit, y_fit, color=colors[k], label=f"{k} fit (R²={r2:.3f})")
        ax1.scatter(x[x >= IGNORE_STEPS_FOR_FIT], resid, s=18, color=colors[k], label=f"{k} residuals")

    ax0.set_ylabel("Top-k / Median")
    ax0.legend()
    ax0.grid(True)
    ax1.axhline(0, ls="--", color="k")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Residual")
    ax1.legend()
    ax1.grid(True)
    fig.suptitle(f"{title} - Layer {layer_id+1} ratio & curve fit")
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 7.  Plot param evolution + R²
# --------------------------------------------------------------------------
def _plot_r2(r2_arr, outfile, title):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    layers = np.arange(1, len(r2_arr) + 1)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.suptitle(title + r" –  $R^{2}$  (Top 1 / Median)", fontsize=16, y=0.96)

    ax.plot(layers, r2_arr, marker="o", ms=5, lw=1.5, color="C3")
    ax.set_xlabel("Layer index", fontsize=12)
    ax.set_ylabel(r"$R^{2}$", fontsize=12)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(labelsize=10)

    # --- dynamic y‑range ---------------------------------------------------
    ymin = max(r2_arr.min() - 0.02, 0.0)
    ymax = min(r2_arr.max() + 0.005, 1.0)
    # If everything is ≥0.98, widen a bit so points aren’t glued to the top
    if ymax - ymin < 0.05:
        ymin = ymax - 0.05
    ax.set_ylim(ymin, ymax)

    ax.grid(True, alpha=0.35)
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)



def _plot_param_grid(params, outfile, title):
    """
    params : dict { 'a':(L,), 'b':(L,), … }
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    param_names = ("a", "b", "c", "d", "f")
    layers      = np.arange(1, len(next(iter(params.values()))) + 1)

    fig, axs = plt.subplots(5, 1, figsize=(7, 10), sharex=True)
    fig.suptitle(title + " –  fit parameters (Top 1 / Median)",
                 fontsize=16, y=0.96)

    for ax, pname in zip(axs, param_names):
        ax.plot(layers, params[pname], marker="o", ms=4, lw=1.2, color="C0")
        ax.set_ylabel(pname, rotation=0, labelpad=15, fontsize=11)
        ax.tick_params(labelsize=9)
        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax.grid(True, alpha=0.3, linestyle="--")

    axs[-1].set_xlabel("Layer index", fontsize=12)
    axs[-1].xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(outfile, dpi=200)
    plt.close(fig)
