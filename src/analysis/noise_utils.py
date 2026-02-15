from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

from .plot_utils_llm import MODEL_TITLE_DICT
from .evolution_utils import _kfmt, _int_step


METRIC_NAMES = (
    "top1",
    "top2",
    "top3",
    "median",
    "top1_ratio",
    "top2_ratio",
    "top3_ratio",
)

METRIC_LABELS = {
    "top1": "Top-1",
    "top2": "Top-2",
    "top3": "Top-3",
    "median": "Median",
    "top1_ratio": "Top-1 / Median",
    "top2_ratio": "Top-2 / Median",
    "top3_ratio": "Top-3 / Median",
}

METRIC_ALIASES = {
    "ratio": "top1_ratio",
    "top1/median": "top1_ratio",
    "top2/median": "top2_ratio",
    "top3/median": "top3_ratio",
}

_DEFAULT_CONFIDENCE = 0.95


@dataclass
class NoiseData:
    steps: np.ndarray
    metrics: List[str]
    mean: np.ndarray
    std: np.ndarray
    cv_pct: np.ndarray


def _normalise_metrics(metrics: Optional[Sequence[str] | str], available: Sequence[str]) -> List[str]:
    if metrics is None:
        return list(available)
    if isinstance(metrics, str):
        metrics = [m.strip() for m in metrics.split(",") if m.strip()]
    out: List[str] = []
    for m in metrics:
        key = METRIC_ALIASES.get(m, m)
        if key not in available:
            raise ValueError(f"Unknown metric '{m}'. Available: {list(available)}")
        out.append(key)
    return out


def compute_noise_data(stats: Dict[int, Dict[str, np.ndarray]]) -> NoiseData:
    step_list = sorted(stats.keys())
    steps = np.array(step_list, dtype=float)
    if steps.size == 0:
        raise ValueError("No steps found in stats data")

    mean = np.stack([stats[s]["mean"] for s in step_list], axis=0)
    std = np.stack([stats[s]["std"] for s in step_list], axis=0)

    metric_names = list(METRIC_NAMES)
    if mean.shape[1] != len(metric_names):
        metric_names = [f"metric_{i}" for i in range(mean.shape[1])]

    denom = np.abs(mean)
    cv = np.divide(std, denom, out=np.full_like(std, np.nan), where=denom > 0)
    cv_pct = cv * 100.0

    return NoiseData(steps=steps, metrics=metric_names, mean=mean, std=std, cv_pct=cv_pct)


def save_noise_arrays(noise: NoiseData, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "noise_arrays.npz"
    np.savez_compressed(
        out_path,
        steps=noise.steps,
        metric_names=np.array(noise.metrics),
        mean=noise.mean,
        std=noise.std,
        cv_pct=noise.cv_pct,
    )
    return out_path


def summarise_noise(noise: NoiseData) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "num_steps": int(noise.steps.size),
        "num_layers": int(noise.mean.shape[2]),
        "metrics": {},
    }

    for idx, metric in enumerate(noise.metrics):
        cv = noise.cv_pct[:, idx, :]
        std = noise.std[:, idx, :]
        mean = noise.mean[:, idx, :]

        cv_flat = cv[np.isfinite(cv)]
        std_flat = std[np.isfinite(std)]
        mean_flat = mean[np.isfinite(mean)]

        if cv_flat.size == 0:
            cv_stats = {
                "mean_cv_pct": None,
                "median_cv_pct": None,
                "p90_cv_pct": None,
                "max_cv_pct": None,
            }
        else:
            cv_stats = {
                "mean_cv_pct": float(np.nanmean(cv_flat)),
                "median_cv_pct": float(np.nanmedian(cv_flat)),
                "p90_cv_pct": float(np.nanpercentile(cv_flat, 90)),
                "max_cv_pct": float(np.nanmax(cv_flat)),
            }

        summary["metrics"][metric] = {
            **cv_stats,
            "mean_std": float(np.nanmean(std_flat)) if std_flat.size else None,
            "mean_mean": float(np.nanmean(mean_flat)) if mean_flat.size else None,
        }

    return summary


def save_noise_summary(summary: Dict[str, object], out_dir: Path) -> Path:
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "noise_summary.json"
    with open(out_path, "w") as fp:
        json.dump(summary, fp, indent=2)
    return out_path


def _metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric)


def _format_step_label(step: float, k_ticks: bool) -> str:
    if k_ticks:
        return _kfmt(step, None)
    return _int_step(step, None)


def _apply_step_formatter(ax, k_ticks: bool) -> None:
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    formatter = FuncFormatter(_kfmt if k_ticks else _int_step)
    ax.xaxis.set_major_formatter(formatter)


def _set_heatmap_ticks(ax, steps: np.ndarray, n_layers: int, k_ticks: bool) -> None:
    x_count = min(steps.size, 6)
    if x_count > 0:
        x_idx = np.linspace(0, steps.size - 1, num=x_count, dtype=int)
        ax.set_xticks(x_idx)
        ax.set_xticklabels([_format_step_label(steps[i], k_ticks) for i in x_idx])

    y_count = min(n_layers, 6)
    if y_count > 0:
        y_idx = np.linspace(0, n_layers - 1, num=y_count, dtype=int)
        ax.set_yticks(y_idx)
        ax.set_yticklabels([str(int(i) + 1) for i in y_idx])


def _plot_heatmap(
    data: np.ndarray,
    steps: np.ndarray,
    title: str,
    cbar_label: str,
    out_path: Path,
    *,
    k_ticks: bool,
    cmap: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    im = ax.imshow(
        data.T,
        aspect="auto",
        origin="lower",
        cmap=cmap,
    )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Step")
    ax.set_ylabel("Layer")

    _set_heatmap_ticks(ax, steps, data.shape[1], k_ticks)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(cbar_label)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_cv_heatmap(
    noise: NoiseData,
    metric: str,
    out_path: Path,
    *,
    model_title: str,
    k_ticks: bool,
) -> None:
    idx = noise.metrics.index(metric)
    data = noise.cv_pct[:, idx, :]
    title = f"{model_title} - {_metric_label(metric)} CV (%)"
    _plot_heatmap(data, noise.steps, title, "CV (%)", out_path, k_ticks=k_ticks, cmap="magma")


def plot_std_heatmap(
    noise: NoiseData,
    metric: str,
    out_path: Path,
    *,
    model_title: str,
    k_ticks: bool,
) -> None:
    idx = noise.metrics.index(metric)
    data = noise.std[:, idx, :]
    title = f"{model_title} - {_metric_label(metric)} Std Dev"
    _plot_heatmap(data, noise.steps, title, "Std Dev", out_path, k_ticks=k_ticks, cmap="viridis")


def plot_cv_over_steps(
    noise: NoiseData,
    metric: str,
    out_path: Path,
    *,
    model_title: str,
    k_ticks: bool,
) -> None:
    idx = noise.metrics.index(metric)
    data = noise.cv_pct[:, idx, :]

    mean = np.nanmean(data, axis=1)
    p25 = np.nanpercentile(data, 25, axis=1)
    p75 = np.nanpercentile(data, 75, axis=1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(noise.steps, mean, color="C0", lw=1.8, label="Mean")
    ax.fill_between(noise.steps, p25, p75, color="C0", alpha=0.2, linewidth=0, label="IQR")

    ax.set_title(f"{model_title} - {_metric_label(metric)} CV Over Steps", fontsize=14)
    ax.set_xlabel("Step")
    ax.set_ylabel("CV (%)")
    _apply_step_formatter(ax, k_ticks)
    ax.legend()
    ax.grid(True, alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_cv_over_layers(
    noise: NoiseData,
    metric: str,
    out_path: Path,
    *,
    model_title: str,
) -> None:
    idx = noise.metrics.index(metric)
    data = noise.cv_pct[:, idx, :]

    mean = np.nanmean(data, axis=0)
    p25 = np.nanpercentile(data, 25, axis=0)
    p75 = np.nanpercentile(data, 75, axis=0)
    layers = np.arange(1, data.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(layers, mean, color="C1", lw=1.8, label="Mean")
    ax.fill_between(layers, p25, p75, color="C1", alpha=0.2, linewidth=0, label="IQR")

    ax.set_title(f"{model_title} - {_metric_label(metric)} CV Over Layers", fontsize=14)
    ax.set_xlabel("Layer")
    ax.set_ylabel("CV (%)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.legend()
    ax.grid(True, alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_std_over_steps(
    noise: NoiseData,
    metric: str,
    out_path: Path,
    *,
    model_title: str,
    k_ticks: bool,
) -> None:
    idx = noise.metrics.index(metric)
    data = noise.std[:, idx, :]

    mean = np.nanmean(data, axis=1)
    p25 = np.nanpercentile(data, 25, axis=1)
    p75 = np.nanpercentile(data, 75, axis=1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(noise.steps, mean, color="C2", lw=1.8, label="Mean")
    ax.fill_between(noise.steps, p25, p75, color="C2", alpha=0.2, linewidth=0, label="IQR")

    ax.set_title(f"{model_title} - {_metric_label(metric)} Std Dev Over Steps", fontsize=14)
    ax.set_xlabel("Step")
    ax.set_ylabel("Std Dev")
    _apply_step_formatter(ax, k_ticks)
    ax.legend()
    ax.grid(True, alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_cv_metric_summary(
    summary: Dict[str, object],
    out_path: Path,
    *,
    model_title: str,
    metrics: Sequence[str],
) -> None:
    values = []
    labels = []
    for metric in metrics:
        metric_summary = summary["metrics"].get(metric, {})
        val = metric_summary.get("mean_cv_pct", None)
        if val is None:
            continue
        values.append(val)
        labels.append(_metric_label(metric))

    if not values:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(values))
    ax.bar(x, values, color="C0", alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Mean CV (%)")
    ax.set_title(f"{model_title} - Mean CV by Metric", fontsize=14)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_noise_plots(
    noise: NoiseData,
    *,
    out_dir: Path,
    model_code: str,
    metrics: Optional[Sequence[str] | str] = None,
    include_std_line: bool = True,
    k_ticks: Optional[bool] = None,
) -> Dict[str, object]:
    model_title = MODEL_TITLE_DICT[model_code]
    if k_ticks is None:
        k_ticks = "pythia" in model_code

    selected = _normalise_metrics(metrics, noise.metrics)

    out_dir.mkdir(parents=True, exist_ok=True)

    summary = summarise_noise(noise)
    save_noise_summary(summary, out_dir)

    plot_cv_metric_summary(
        summary,
        out_dir / "cv_metric_summary.png",
        model_title=model_title,
        metrics=selected,
    )

    for metric in selected:
        metric_dir = out_dir / metric
        metric_dir.mkdir(parents=True, exist_ok=True)

        plot_cv_heatmap(
            noise,
            metric,
            metric_dir / "cv_heatmap.png",
            model_title=model_title,
            k_ticks=k_ticks,
        )
        plot_std_heatmap(
            noise,
            metric,
            metric_dir / "std_heatmap.png",
            model_title=model_title,
            k_ticks=k_ticks,
        )
        plot_cv_over_steps(
            noise,
            metric,
            metric_dir / "cv_over_steps.png",
            model_title=model_title,
            k_ticks=k_ticks,
        )
        plot_cv_over_layers(
            noise,
            metric,
            metric_dir / "cv_over_layers.png",
            model_title=model_title,
        )
        if include_std_line:
            plot_std_over_steps(
                noise,
                metric,
                metric_dir / "std_over_steps.png",
                model_title=model_title,
                k_ticks=k_ticks,
            )

    return summary


def t_value_for_confidence(n_samples: int, confidence: float = _DEFAULT_CONFIDENCE) -> float:
    df = max(n_samples - 1, 1)
    try:
        from scipy.stats import t as t_dist
        return float(t_dist.ppf((1 + confidence) / 2, df))
    except Exception:
        # Fallback to normal approximation if scipy is unavailable.
        if abs(confidence - 0.95) < 1e-6:
            if n_samples == 10:
                return 2.262
            return 1.96
        return 1.96


def compute_sem_pct(cv_pct: float, n_samples: int) -> float:
    return cv_pct / np.sqrt(n_samples)


def compute_ci_margin_pct(cv_pct: float, n_samples: int, t_value: float) -> float:
    return t_value * compute_sem_pct(cv_pct, n_samples)


def required_n_for_error(cv_pct: float, error_pct: float, t_value: float) -> int:
    if error_pct <= 0:
        raise ValueError("error_pct must be positive")
    n_req = (t_value * cv_pct / error_pct) ** 2
    return int(np.ceil(n_req))


def _format_float(value: Optional[float], *, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "NA"
    return f"{value:.{digits}f}"


def _confidence_label(confidence: float) -> str:
    return f"{confidence * 100:.0f}%"


def build_model_report(
    summary: Dict[str, object],
    *,
    model_code: str,
    metrics: Sequence[str],
    n_samples: int = 10,
    confidence: float = _DEFAULT_CONFIDENCE,
    cv_stat: str = "mean_cv_pct",
    target_error_pct: Optional[float] = 5.0,
    t_value: Optional[float] = None,
) -> str:
    model_title = MODEL_TITLE_DICT[model_code]
    selected = _normalise_metrics(metrics, summary.get("metrics", {}).keys())

    if t_value is None:
        t_value = t_value_for_confidence(n_samples, confidence=confidence)

    lines: List[str] = []
    lines.append(f"# Noise Report - {model_title}")
    lines.append("")
    lines.append("Inputs")
    lines.append(f"- Samples per step: n = {n_samples}")
    lines.append(
        f"- Confidence level: {_confidence_label(confidence)} "
        f"(t = {t_value:.3f}, df = {max(n_samples - 1, 1)})"
    )
    lines.append(f"- CV statistic: `{cv_stat}` from `noise_summary.json`")
    lines.append("- CV computed across all steps and layers")
    lines.append("")
    lines.append("Formulas")
    lines.append("- SEM% = CV% / sqrt(n)")
    lines.append(f"- CI margin = t * SEM% ({_confidence_label(confidence)})")
    if target_error_pct is not None:
        lines.append(f"- n required = (t * CV% / {target_error_pct:g}%)^2")
    lines.append("")

    header = [
        "Metric",
        f"CV% ({cv_stat})",
        "SEM%",
        f"{_confidence_label(confidence)} CI +/- %",
    ]
    if target_error_pct is not None:
        header.append(f"n for +/- {target_error_pct:g}%")

    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")

    for metric in selected:
        metric_summary = summary["metrics"].get(metric, {})
        cv_pct = metric_summary.get(cv_stat, None)
        if cv_pct is None:
            sem_pct = None
            ci_pct = None
            n_req = None
        else:
            sem_pct = compute_sem_pct(cv_pct, n_samples)
            ci_pct = compute_ci_margin_pct(cv_pct, n_samples, t_value)
            n_req = (
                required_n_for_error(cv_pct, target_error_pct, t_value)
                if target_error_pct is not None
                else None
            )

        row = [
            _metric_label(metric),
            _format_float(cv_pct),
            _format_float(sem_pct),
            _format_float(ci_pct),
        ]
        if target_error_pct is not None:
            row.append(str(n_req) if n_req is not None else "NA")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("Interpretation")
    lines.append("- SEM% is CV% / sqrt(n), so larger n lowers uncertainty.")
    lines.append(
        f"- CI margin is t * SEM%. A margin below your acceptable error "
        f"justifies n = {n_samples}."
    )

    return "\n".join(lines)


def build_latex_table(
    rows: Sequence[Dict[str, object]],
    *,
    confidence: float = _DEFAULT_CONFIDENCE,
    target_error_pct: Optional[float] = 5.0,
) -> str:
    col_labels = [
        "Model",
        "Metric",
        "CV\\%",
        "SEM\\%",
        f"{_confidence_label(confidence)} CI $\\pm$\\%",
    ]
    if target_error_pct is not None:
        col_labels.append(f"n for $\\pm${target_error_pct:g}\\%")

    col_spec = "l l r r r" + (" r" if target_error_pct is not None else "")

    lines: List[str] = []
    lines.append("% Requires \\usepackage{booktabs}")
    lines.append("\\begin{tabular}{%s}" % col_spec)
    lines.append("\\toprule")
    lines.append(" & ".join(col_labels) + " \\\\")
    lines.append("\\midrule")

    for row in rows:
        values = [
            row["model"],
            row["metric"],
            row["cv_pct"],
            row["sem_pct"],
            row["ci_pct"],
        ]
        if target_error_pct is not None:
            values.append(row.get("n_req", "NA"))
        lines.append(" & ".join(values) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def build_report_rows(
    summary: Dict[str, object],
    *,
    model_code: str,
    metrics: Sequence[str],
    n_samples: int,
    confidence: float,
    cv_stat: str,
    target_error_pct: Optional[float],
    t_value: Optional[float] = None,
) -> List[Dict[str, object]]:
    selected = _normalise_metrics(metrics, summary.get("metrics", {}).keys())
    model_title = MODEL_TITLE_DICT[model_code]

    if t_value is None:
        t_value = t_value_for_confidence(n_samples, confidence=confidence)

    rows: List[Dict[str, object]] = []
    for metric in selected:
        metric_summary = summary["metrics"].get(metric, {})
        cv_pct = metric_summary.get(cv_stat, None)
        if cv_pct is None:
            sem_pct = None
            ci_pct = None
            n_req = None
        else:
            sem_pct = compute_sem_pct(cv_pct, n_samples)
            ci_pct = compute_ci_margin_pct(cv_pct, n_samples, t_value)
            n_req = (
                required_n_for_error(cv_pct, target_error_pct, t_value)
                if target_error_pct is not None
                else None
            )

        rows.append({
            "model": model_title,
            "metric": _metric_label(metric),
            "cv_pct": _format_float(cv_pct),
            "sem_pct": _format_float(sem_pct),
            "ci_pct": _format_float(ci_pct),
            "n_req": str(n_req) if n_req is not None else "NA",
        })
    return rows


def save_text(text: str, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    return out_path
