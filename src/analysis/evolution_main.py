"""Command-line interface for activation evolution analysis."""
from pathlib import Path
import logging
from typing import Callable, List, Optional, Tuple

import fire

from .plot_utils_llm import MODEL_TITLE_DICT
from .evolution_utils import (
    load_stats_dir,
    view_data_by_layer,
    fit_all,
    load_layer_fits,
    save_average_r2_table,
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

# Try to import logging config, fallback to basic logging if not available
try:
    from ..logging_config import setup_logging, get_logger
    # Setup logging
    setup_logging(level="INFO")
    logger = get_logger(__name__)
except ImportError:
    # Fallback logging configuration
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


def _resolve_model_codes(
    result_root_path: Path, model_code: Optional[str]
) -> Tuple[List[str], bool]:
    """Resolve model selection from explicit ``model_code`` or directory scan."""
    if model_code is None:
        model_codes = sorted(p.name for p in result_root_path.iterdir() if p.is_dir())
        return model_codes, True

    model_codes = [m.strip() for m in model_code.split(",") if m.strip()]
    if not model_codes:
        raise ValueError("model_code cannot be empty when provided")
    return model_codes, False


def _run_for_models(
    *,
    result_root_path: Path,
    model_code: Optional[str],
    action_name: str,
    fn: Callable[[str], None],
) -> List[str]:
    """Run ``fn`` per model, skipping failures only in auto-discovery mode."""
    model_codes, auto_mode = _resolve_model_codes(result_root_path, model_code)
    if not model_codes:
        raise ValueError(f"No model directories found under {result_root_path}")

    completed: List[str] = []
    for model_name in model_codes:
        try:
            fn(model_name)
            completed.append(model_name)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            if auto_mode:
                logger.warning(
                    "Skipping model '%s' during %s: %s",
                    model_name,
                    action_name,
                    exc,
                )
                continue
            raise

    if not completed:
        raise ValueError(f"No models could be processed for {action_name}")
    return completed


def fit(result_root: str, model_code: Optional[str] = None, outdir: str = "plots/evolution") -> None:
    """Compute curve fits and store them under ``outdir``."""
    result_root_path = Path(result_root)
    if not result_root_path.exists():
        raise ValueError(f"Result directory does not exist: {result_root_path}")

    def _fit_one(model_name: str) -> None:
        root = result_root_path / model_name
        if not root.exists():
            raise ValueError(f"Result directory does not exist: {root}")

        logger.info(f"Loading stats from {root / 'stats'}")
        stats = load_stats_dir(root / "stats")

        logger.info(f"Processing data for {model_name}")
        pbl = view_data_by_layer(stats)

        out_path = Path(outdir) / model_name
        logger.info(f"Saving fits to {out_path}")
        fit_all(pbl, out_path)

        logger.info(f"Successfully completed fitting for {model_name}")

    _run_for_models(
        result_root_path=result_root_path,
        model_code=model_code,
        action_name="fit",
        fn=_fit_one,
    )


def time_series(result_root: str, model_code: Optional[str] = None, outdir: str = "plots/evolution") -> None:
    """Plot Top-k/median magnitude and ratio series."""
    result_root_path = Path(result_root)
    if not result_root_path.exists():
        raise ValueError(f"Result directory does not exist: {result_root_path}")

    def _time_series_one(model_name: str) -> None:
        root = result_root_path / model_name
        if not root.exists():
            raise ValueError(f"Result directory does not exist: {root}")

        logger.info(f"Loading stats from {root / 'stats'}")
        stats = load_stats_dir(root / "stats")
        pbl = view_data_by_layer(stats)

        out_dir = Path(outdir) / model_name
        logger.info(f"Generating time series plots in {out_dir}")

        plot_time_series(
            pbl,
            out_dir,
            model_name.replace("_", " ").title(),
            k_ticks=True if "pythia" in model_name else False,
        )

        loader = PBLSeriesLoader(pbl)
        series_map = loader.ratio_top_series()
        xfmt = _kfmt if "pythia" in model_name else _int_step

        ratio_outfile = out_dir / SERIES_DIRNAME / "ratio_grid.png"
        logger.info(f"Generating ratio grid plot: {ratio_outfile}")

        _plot_ratio_time_series(
            series_map,
            ratio_outfile,
            model_name.replace("_", " ").title(),
            xfmt,
        )

        logger.info(f"Successfully completed time series analysis for {model_name}")

    _run_for_models(
        result_root_path=result_root_path,
        model_code=model_code,
        action_name="time series",
        fn=_time_series_one,
    )

def plot(
    result_root: str,
    model_code: Optional[str] = None,
    quantities=("ratio", "top1", "median"),
    outdir: str = "plots/evolution",
) -> None:
    """Plot diagnostics for one or more fitted series."""
    if isinstance(quantities, str):
        quantities = [q.strip() for q in quantities.split(",") if q.strip()]
    if not quantities:
        raise ValueError("quantities cannot be empty")

    result_root_path = Path(result_root)
    if not result_root_path.exists():
        raise ValueError(f"Result directory does not exist: {result_root_path}")

    def _plot_one(model_name: str) -> None:
        root = result_root_path / model_name
        if not root.exists():
            raise ValueError(f"Result directory does not exist: {root}")

        logger.info(f"Loading stats from {root / 'stats'}")
        stats = load_stats_dir(root / "stats")
        pbl = view_data_by_layer(stats)
        ratio, top1, median = load_layer_fits(root)
        loader = PBLSeriesLoader(pbl)

        series_map = {
            "ratio": loader.ratio_top1_median(),
            "top1": loader.top1_series(),
            "median": loader.median_series(),
        }
        results_map = {"ratio": ratio, "top1": top1, "median": median}
        unknown = [q for q in quantities if q not in results_map]
        if unknown:
            raise ValueError(f"Unknown series {unknown}")

        for q in quantities:
            plot_series_results(
                series_map[q],
                results_map[q],
                q,
                model_code=model_name,
                model_name=model_name.replace("_", " ").title(),
                out_dir=Path(outdir) / model_name,
                config={"k_ticks": True if "pythia" in model_name else False},
            )

        table_path = save_average_r2_table(
            {model_name: {q: results_map[q] for q in quantities}},
            Path(outdir) / model_name,
            title=MODEL_TITLE_DICT.get(model_name, model_name.replace("_", " ").title()),
            series_order=quantities,
        )
        logger.info(f"Saved average R^2 table to {table_path}")
        logger.info(f"Successfully completed plot analysis for {model_name}")

    _run_for_models(
        result_root_path=result_root_path,
        model_code=model_code,
        action_name="plot",
        fn=_plot_one,
    )


def simple_fits(
    result_root: str,
    model_code: Optional[str] = None,
    quantity: str = "ratio",
    outdir: str = "plots/evolution",
) -> None:
    """
    Plot simplified fit-only plots (no residuals, no std) for the specified series and layers.
    If omitted, defaults to layers [0, mid, last].
    """
    result_root_path = Path(result_root)
    if not result_root_path.exists():
        raise ValueError(f"Result directory does not exist: {result_root_path}")

    def _simple_fits_one(model_name: str) -> None:
        root = result_root_path / model_name
        if not root.exists():
            raise ValueError(f"Result directory does not exist: {root}")

        logger.info(f"Loading stats from {root / 'stats'}")
        stats = load_stats_dir(root / "stats")
        pbl = view_data_by_layer(stats)
        ratio, top1, median = load_layer_fits(Path(outdir) / model_name)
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
            model_code=model_name,
            model_name=model_name.replace("_", " ").title(),
            out_dir=Path(outdir) / model_name,
            config={"k_ticks": True if "pythia" in model_name else False},
        )
        logger.info(f"Successfully completed simple fits for {model_name}")

    _run_for_models(
        result_root_path=result_root_path,
        model_code=model_code,
        action_name="simple fits",
        fn=_simple_fits_one,
    )


def r2_table(
    result_root: str,
    model_code: Optional[str] = None,
    quantities=("ratio", "top1", "median"),
    outdir: str = "plots/evolution",
) -> None:
    """Generate average-R² tables with model codes as columns and hypotheses as rows."""
    result_root_path = Path(result_root)
    if not result_root_path.exists():
        raise ValueError(f"Result directory does not exist: {result_root_path}")

    if isinstance(quantities, str):
        quantities = [q.strip() for q in quantities.split(",") if q.strip()]
    if not quantities:
        raise ValueError("quantities cannot be empty")

    requested_models, auto_mode = _resolve_model_codes(result_root_path, model_code)
    if not requested_models:
        raise ValueError(f"No model directories found under {result_root_path}")

    results_by_model = {}
    for model_name in requested_models:
        try:
            fit_results = load_layer_fits(result_root_path / model_name)
        except Exception as exc:
            if auto_mode:
                logger.warning(
                    "Skipping model '%s': failed to load fits (%s).",
                    model_name,
                    exc,
                )
                continue
            raise

        ratio, top1, median = fit_results
        available = {"ratio": ratio, "top1": top1, "median": median}
        unknown = [q for q in quantities if q not in available]
        if unknown:
            raise ValueError(f"Unknown series {unknown}")
        results_by_model[model_name] = {q: available[q] for q in quantities}

    if not results_by_model:
        raise ValueError("No model fits could be loaded to build the average R^2 table")

    if len(results_by_model) == 1:
        only_model = next(iter(results_by_model.keys()))
        target_out_dir = Path(outdir) / only_model
        title = MODEL_TITLE_DICT.get(only_model, only_model.replace("_", " ").title())
    else:
        target_out_dir = Path(outdir)
        title = "Cross-model comparison"

    table_path = save_average_r2_table(
        results_by_model,
        target_out_dir,
        title=title,
        series_order=quantities,
    )
    logger.info(f"Saved average R^2 table to {table_path}")


def all(
    result_root: str,
    model_code: Optional[str] = None,
    quantities=("ratio", "top1", "median"),
    outdir: str = "plots/evolution",
):
    result_root_path = Path(result_root)
    if not result_root_path.exists():
        raise ValueError(f"Result directory does not exist: {result_root_path}")

    def _all_one(model_name: str) -> None:
        fit(result_root, model_name, outdir)
        time_series(result_root, model_name, outdir)
        plot(result_root, model_name, quantities, outdir)
        logger.info(f"Successfully completed all analysis for {model_name}")

    _run_for_models(
        result_root_path=result_root_path,
        model_code=model_code,
        action_name="full evolution analysis",
        fn=_all_one,
    )
