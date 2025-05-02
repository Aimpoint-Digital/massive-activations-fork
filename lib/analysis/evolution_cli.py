"""A thin CLI wrapper so you can run the analysis without touching main_llm."""
import argparse, logging
from pathlib import Path

from evolution_utils import (
    load_stats_dir, build_patterns_by_layer, plot_all
)

logging.basicConfig(level=logging.INFO)

def main():
    p = argparse.ArgumentParser(description="Activation‑evolution visualiser")
    p.add_argument("--result_root", required=True,
                   help="…/massive-activations-fork/results")
    p.add_argument("--model_code", required=True,
                   help="e.g. pythia_400m | pythia_1b | pythia_12b | …")
    p.add_argument("--layer_size", type=int, default=36)
    p.add_argument("--outdir", default="plots/evolution")
    args = p.parse_args()

    root = Path(args.result_root) / args.model_code

    stats_dir = root / "stats"
    stats  = load_stats_dir(stats_dir,)
    pbl    = build_patterns_by_layer(stats)

    plot_config = {
        'k_ticks': True if 'pythia' in args.model_code else False
    }

    plot_all(
        pbl,
        model_code=args.model_code,
        model_name=args.model_code.replace("_", " ").title(),
        out_dir=Path(args.outdir) / args.model_code,
        config = plot_config
    )

if __name__ == "__main__":
    main()
