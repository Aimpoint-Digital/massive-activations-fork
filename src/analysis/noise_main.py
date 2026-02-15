"""Command-line interface for activation noise analysis."""
from pathlib import Path
import logging
from typing import Optional, Sequence, Union

from .evolution_utils import load_stats_dir
from .noise_utils import (
    compute_noise_data,
    run_noise_plots,
    save_noise_arrays,
    build_model_report,
    build_report_rows,
    build_latex_table,
    save_text,
    summarise_noise,
)
import json

# Try to import logging config, fallback to basic logging if not available
try:
    from ..logging_config import setup_logging, get_logger
    setup_logging(level="INFO")
    logger = get_logger(__name__)
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


def activation_noise(
    result_root: str,
    model_code: str,
    metrics: Optional[Union[Sequence[str], str]] = ("top1", "median", "top1_ratio"),
    outdir: str = "plots/noise",
    std_ddof: int = 1,
    min_step_if_step_in_name: int = 1000,
    include_std_line: bool = True,
    n_samples: int = 10,
    confidence: float = 0.95,
    cv_stat: str = "mean_cv_pct",
    target_error_pct: Optional[float] = 5.0,
) -> None:
    """Analyze per-sequence noise (std and CV%) for activation metrics.

    Args:
        result_root: Root directory containing results.
        model_code: Model identifier (e.g., pythia_1.4b).
        metrics: Metrics to plot (comma-separated string or list).
        outdir: Output directory for plots.
        std_ddof: Degrees of freedom for std (1 = sample std).
        min_step_if_step_in_name: Skip step files below this threshold (except step 0).
        include_std_line: Whether to include std-over-steps line plots.
        n_samples: Number of sequences per step (for SEM/CI report).
        confidence: Confidence level for CI report.
        cv_stat: Which CV summary statistic to use in the report.
        target_error_pct: Target error (percent of mean) for sample-size estimate.
    """
    root = Path(result_root) / model_code
    if not root.exists():
        raise ValueError(f"Result directory does not exist: {root}")

    stats_dir = root / "stats"
    logger.info(f"Loading stats from {stats_dir}")
    stats = load_stats_dir(
        stats_dir,
        std_ddof=std_ddof,
        min_step_if_step_in_name=min_step_if_step_in_name,
    )

    logger.info("Computing noise metrics (mean/std/CV%)")
    noise = compute_noise_data(stats)

    out_path = Path(outdir) / model_code
    logger.info(f"Saving noise arrays to {out_path}")
    save_noise_arrays(noise, out_path)

    logger.info("Generating noise plots")
    run_noise_plots(
        noise,
        out_dir=out_path,
        model_code=model_code,
        metrics=metrics,
        include_std_line=include_std_line,
    )

    summary = json.loads((out_path / "noise_summary.json").read_text())
    report = build_model_report(
        summary,
        model_code=model_code,
        metrics=metrics,
        n_samples=n_samples,
        confidence=confidence,
        cv_stat=cv_stat,
        target_error_pct=target_error_pct,
    )
    save_text(report, out_path / "noise_report.md")

    rows = build_report_rows(
        summary,
        model_code=model_code,
        metrics=metrics,
        n_samples=n_samples,
        confidence=confidence,
        cv_stat=cv_stat,
        target_error_pct=target_error_pct,
    )
    latex_table = build_latex_table(
        rows,
        confidence=confidence,
        target_error_pct=target_error_pct,
    )
    save_text(latex_table, out_path / "noise_table.tex")

    logger.info(f"Completed noise analysis for {model_code}")


def noise_report(
    result_root: str,
    model_codes: str,
    metrics: Optional[Union[Sequence[str], str]] = ("top1", "median", "top1_ratio"),
    outdir: str = "plots/noise",
    std_ddof: int = 1,
    min_step_if_step_in_name: int = 1000,
    n_samples: int = 10,
    confidence: float = 0.95,
    cv_stat: str = "mean_cv_pct",
    target_error_pct: Optional[float] = 5.0,
) -> None:
    """Generate per-model reports and a combined LaTeX table for Overleaf."""
    models = [m.strip() for m in model_codes.split(",") if m.strip()]
    if not models:
        raise ValueError("model_codes must include at least one model code")

    all_rows = []

    for model_code in models:
        root = Path(result_root) / model_code
        if not root.exists():
            raise ValueError(f"Result directory does not exist: {root}")

        out_path = Path(outdir) / model_code
        summary_path = out_path / "noise_summary.json"

        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
        else:
            logger.info(f"Noise summary not found for {model_code}; computing from stats.")
            stats = load_stats_dir(
                root / "stats",
                std_ddof=std_ddof,
                min_step_if_step_in_name=min_step_if_step_in_name,
            )
            noise = compute_noise_data(stats)
            summary = summarise_noise(noise)
            save_text(json.dumps(summary, indent=2), summary_path)

        report = build_model_report(
            summary,
            model_code=model_code,
            metrics=metrics,
            n_samples=n_samples,
            confidence=confidence,
            cv_stat=cv_stat,
            target_error_pct=target_error_pct,
        )
        save_text(report, out_path / "noise_report.md")

        rows = build_report_rows(
            summary,
            model_code=model_code,
            metrics=metrics,
            n_samples=n_samples,
            confidence=confidence,
            cv_stat=cv_stat,
            target_error_pct=target_error_pct,
        )
        all_rows.extend(rows)

        latex_table = build_latex_table(
            rows,
            confidence=confidence,
            target_error_pct=target_error_pct,
        )
        save_text(latex_table, out_path / "noise_table.tex")

    combined_table = build_latex_table(
        all_rows,
        confidence=confidence,
        target_error_pct=target_error_pct,
    )
    save_text(combined_table, Path(outdir) / "noise_table.tex")
