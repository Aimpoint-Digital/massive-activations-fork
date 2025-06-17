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
)

logging.basicConfig(level=logging.INFO)


def fit(result_root: str, model_code: str, outdir: str = "plots/evolution") -> None:
    """Compute curve fits and store them under ``outdir``."""
    root = Path(result_root) / model_code
    stats = load_stats_dir(root / "stats")
    pbl = view_data_by_layer(stats)
    fit_all(pbl, Path(outdir) / model_code)


def time_series(result_root: str, model_code: str, outdir: str = "plots/evolution") -> None:
    """Plot Top-k and median series."""
    root = Path(result_root) / model_code
    stats = load_stats_dir(root / "stats")
    pbl = view_data_by_layer(stats)

    plot_time_series(
        pbl,
        Path(outdir) / model_code,
        model_code.replace("_", " ").title(),
        k_ticks=True if "pythia" in model_code else False,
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

    series_map_single = {
        "ratio": {"ratio": loader.ratio_top1_median()},
        "top1": {"top1": loader.top1_series()},
        "median": {"median": loader.median_series()},
    }

    series_map_multi = {
        "ratio": loader.ratio_top_series(),
        "top1": {"top1": loader.top1_series()},
        "median": {"median": loader.median_series()},
    }

    if isinstance(quantities, str):
        quantities = [q.strip() for q in quantities.split(",") if q.strip()]

    results_map = {"ratio": ratio, "top1": top1, "median": median}
    unknown = [q for q in quantities if q not in results_map]
    if unknown:
        raise ValueError(f"Unknown series {unknown}")

    for q in quantities:
        plot_series_results(
            series_map_multi[q] if q == "ratio" else series_map_single[q],
            results_map[q],
            q if q != "ratio" else "ratio",
            model_code=model_code,
            model_name=model_code.replace("_", " ").title(),
            out_dir=Path(outdir) / model_code,
            config={"k_ticks": True if "pythia" in model_code else False},
        )


def main():
    fire.Fire({"fit": fit, "series": time_series, "plot": plot})


if __name__ == "__main__":
    main()
