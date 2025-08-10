"""Command-line interface for activation evolution analysis."""
import logging
from pathlib import Path

import fire

from evolution_utils import (
    load_stats_dir,
    view_data_by_layer,
    fit_all,
    load_layer_fits,
    PBLSeriesLoader,
    plot_time_series,
    plot_series_results,
    plot_series_simple_fits,
    _plot_ratio_time_series,
    _kfmt,
    _int_step,
    SERIES_DIRNAME,
    FIT_PLOTS_DIRNAME,
)

logging.basicConfig(level=logging.INFO)


def fit(result_root: str, model_code: str, outdir: str = "plots/evolution") -> None:
    """Compute curve fits and store them under ``outdir``."""
    root = Path(result_root) / model_code
    stats = load_stats_dir(root / "stats")
    pbl = view_data_by_layer(stats)
    fit_all(pbl, Path(outdir) / model_code)


def time_series(result_root: str, model_code: str, outdir: str = "plots/evolution") -> None:
    """Plot Top-k/median magnitude and ratio series."""
    root = Path(result_root) / model_code
    stats = load_stats_dir(root / "stats")
    pbl = view_data_by_layer(stats)

    out_dir = Path(outdir) / model_code
    plot_time_series(
        pbl,
        out_dir,
        model_code.replace("_", " ").title(),
        k_ticks=True if "pythia" in model_code else False,
    )

    loader = PBLSeriesLoader(pbl)
    series_map = loader.ratio_top_series()
    xfmt = _kfmt if "pythia" in model_code else _int_step
    _plot_ratio_time_series(
        series_map,
        out_dir / SERIES_DIRNAME / "ratio_grid.png",
        model_code.replace("_", " ").title(),
        xfmt,
    )


def plot(
    result_root: str,
    model_code: str,
    quantities=("ratio", "top1", "median"),
    outdir: str = "plots/evolution",
) -> None:
    """Plot diagnostics for one or more fitted series."""
    root = Path(result_root) / model_code
    stats = load_stats_dir(root / "stats")
    pbl = view_data_by_layer(stats)
    ratio, top1, median = load_layer_fits(Path(outdir) / model_code)
    loader = PBLSeriesLoader(pbl)

    series_map = {
        "ratio": loader.ratio_top1_median(),
        "top1": loader.top1_series(),
        "median": loader.median_series(),
    }

    if isinstance(quantities, str):
        quantities = [q.strip() for q in quantities.split(",") if q.strip()]

    results_map = {"ratio": ratio, "top1": top1, "median": median}
    unknown = [q for q in quantities if q not in results_map]
    if unknown:
        raise ValueError(f"Unknown series {unknown}")

    for q in quantities:
        plot_series_results(
            series_map[q],
            results_map[q],
            q,
            model_code=model_code,
            model_name=model_code.replace("_", " ").title(),
            out_dir=Path(outdir) / model_code,
            config={"k_ticks": True if "pythia" in model_code else False},
        )


def simple_fits(
    result_root: str,
    model_code: str,
    quantity: str = "ratio",
    layer_ids: str | None = None,
    outdir: str = "plots/evolution",
) -> None:
    """
    Plot simplified fit-only plots (no residuals, no std) for the specified series and layers.
    layer_ids: comma-separated list of 0-based layer indices (e.g. "0,5,10").
    If omitted, defaults to layers [0, mid, last].
    """
    root = Path(result_root) / model_code
    stats = load_stats_dir(root / "stats")
    pbl = view_data_by_layer(stats)
    ratio, top1, median = load_layer_fits(Path(outdir) / model_code)
    loader = PBLSeriesLoader(pbl)

    series_map = {
        "ratio": loader.ratio_top1_median(),
        "top1": loader.top1_series(),
        "median": loader.median_series(),
    }
    results_map = {"ratio": ratio, "top1": top1, "median": median}

    if quantity not in series_map:
        raise ValueError(f"Unknown series '{quantity}', must be one of {list(series_map)}")

    series = series_map[quantity]
    results = results_map[quantity]

    plot_series_simple_fits(
        series_by_layer=series,
        results=results,
        series_name=quantity,
        model_code=model_code,
        model_name=model_code.replace("_", " ").title(),
        out_dir=Path(outdir) / model_code,
        config={"k_ticks": True if "pythia" in model_code else False},
    )


def all(
    result_root: str,
    model_code: str,
    quantities=("ratio", "top1", "median"),
    outdir: str = "plots/evolution",
):
    fit(result_root, model_code, outdir)
    time_series(result_root, model_code, outdir)
    plot(result_root, model_code, quantities, outdir)


def main():
    fire.Fire({
        "fit": fit,
        "series": time_series,
        "plot": plot,
        "simple_fits": simple_fits,
        "all": all,
    })


if __name__ == "__main__":
    main()
