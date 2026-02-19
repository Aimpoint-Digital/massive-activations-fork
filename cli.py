#!/usr/bin/env python3
"""
Unified CLI for Massive Activations Research
Combines discovery, evolution analysis, and batch processing functionality.
"""

import os
import sys
from pathlib import Path
from typing import List, Optional

import fire
import torch
from importlib.metadata import version

# Add the project root to Python path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.analysis.evolution_main import (
    fit, time_series, plot, simple_fits, r2_table as run_r2_table_analysis, all as run_full_evolution_analysis_on_MAs
)
from src.analysis.noise_main import activation_noise, noise_report


class MassiveActivationsCLI:
    """Unified CLI for massive activations research.
    
    Run `python cli.py help` for usage instructions."""
    
    def __init__(self):
        """Initialize the CLI and print version info."""
        print('torch', version('torch'))
        print('transformers', version('transformers'))
        print('accelerate', version('accelerate'))
        print('# of gpus: ', torch.cuda.device_count())
    
    def help(self):
        """Show available commands and their descriptions."""
        print("Massive Activations Research CLI")
        print("================================\n")
        print("Available commands:\n")
        print("  run-experiment             Run discovery experiments on LLM models")
        print("  run-vit-experiment         Run discovery experiments on ViT models")
        print("  batch-run-experiments      Launch batch experiments across multiple model checkpoints/steps")
        print("  analyze-experiment-result  Run evolution analysis on discovered data")
        print("  noise-analysis             Analyze activation noise (std and CV%) from stats")
        print("  noise-report               Generate per-model noise report and LaTeX tables")
        print("  fit             Compute curve fits for evolution analysis")
        print("  time-series     Plot time series for evolution analysis")
        print("  plot            Plot diagnostics for fitted series")
        print("  simple-fits     Generate simple fit plots")
        print("  r2-table        Generate average R^2 table by fit hypothesis")
        print("  help            Show this help message")
        print("\nUse 'python cli.py <command> --help' for detailed help on each command.")
        print("\nExamples:")
        print("  python cli.py run-experiment --model pythia_1b --exp2 --savedir ./results")
        print("  python cli.py batch-run-experiments --model pythia_1b --exp5 --savedir ./results-evolution")
        print("  python cli.py analyze-experiment-result --result_root ./results-evolution --model_code pythia_1b")
    
    def _default(self):
        """Default method called when no command is provided."""
        self.help()
    
    def run_experiment(
        self,
        model: str,
        dataset: str = "wikitext",
        seed: int = 1,
        revision: str = "main",
        exp1: bool = False,
        exp2: bool = False,
        exp3: bool = False,
        exp4: bool = False,
        exp5: bool = False,
        exp6: bool = False,
        layer_id: int = 1,
        reset_type: str = "set_mean",
        access_token: Optional[str] = None,
        savedir: Optional[str] = None,
        cached_results_dir: Optional[str] = None,
    ):
        """
        Run discovery experiments on LLM models to elicit massive activations.
        
        Args:
            model: LLaMA model name
            dataset: Dataset to use (default: wikitext)
            seed: Random seed (default: 1)
            revision: Model revision (default: main)
            exp1: Plot 3D feature visualization. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp2: Layerwise analysis. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp3: Intervention analysis. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp4: Attention visualization. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp5: Extract activation tensors for evolution analysis. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp6: Offline evolution analysis. This experiment comes from the forked Massive Activations repo, where more information can be found.
            layer_id: Layer to analyze (default: 1)
            reset_type: Reset type for interventions (default: set_mean)
            access_token: HuggingFace access token
            savedir: Directory to save results
            cached_results_dir: Directory with cached results
        """
        # Import here to avoid circular imports
        from main_llm import run_llm_experiment
        
        if access_token is None:
            access_token = os.environ.get('HF_TOKEN', '')
        
        if savedir is None:
            savedir = f"./results/{model}"
        
        run_llm_experiment(
            model=model,
            dataset=dataset,
            seed=seed,
            revision=revision,
            exp1=exp1,
            exp2=exp2,
            exp3=exp3,
            exp4=exp4,
            exp5=exp5,
            exp6=exp6,
            layer_id=layer_id,
            reset_type=reset_type,
            access_token=access_token,
            savedir=savedir,
            cached_results_dir=cached_results_dir,
        )
    
    def run_vit_experiment(
        self,
        model_family: str,
        model_size: str,
        layer_id: int = 1,
        exp1: bool = False,
        exp2: bool = False,
        exp3: bool = False,
        imagenet_dir: str = "/home/mingjies/imagenet-data/val",
        linear_head_path: str = "/data/locus/project_data/project_data2/mingjies/dinov2",
        reg_feat_mean: str = "assets/reg_feat_mean/",
        seed: int = 0,
        num_imgs_mean: int = 10,
        savedir: Optional[str] = None,
    ):
        """
        Run discovery experiments on Vision Transformer models.
        
        Args:
            model_family: ViT model family
            model_size: ViT model size
            layer_id: Layer to analyze (default: 1)
            exp1: Plot 3D feature visualization. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp2: Layerwise analysis. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp3: Test original and fix-reg-mean accuracy. This experiment comes from the forked Massive Activations repo, where more information can be found.
            imagenet_dir: ImageNet validation directory
            linear_head_path: Path to DINOv2 linear head
            reg_feat_mean: Path to regularized feature means
            seed: Random seed (default: 0)
            num_imgs_mean: Number of images for mean calculation
            savedir: Directory to save results
        """
        # Import here to avoid circular imports
        from main_vit import run_vit_discovery
        
        if savedir is None:
            savedir = f"./results/vit_{model_family}_{model_size}"
        
        run_vit_discovery(
            model_family=model_family,
            model_size=model_size,
            layer_id=layer_id,
            exp1=exp1,
            exp2=exp2,
            exp3=exp3,
            imagenet_dir=imagenet_dir,
            linear_head_path=linear_head_path,
            reg_feat_mean=reg_feat_mean,
            seed=seed,
            num_imgs_mean=num_imgs_mean,
            savedir=savedir,
        )
    
    def batch_run_experiments(
        self,
        model: str = "pythia_1b",
        layer_id: int = 1,
        save_dir: str = "./results-pile",
        revisions: Optional[List[str]] = None,
        dataset: str = "wikitext",
        seed: int = 1,
        exp1: bool = False,
        exp2: bool = False,
        exp3: bool = False,
        exp4: bool = False,
        exp5: bool = False,
        exp6: bool = False,
        reset_type: str = "set_mean",
        access_token: Optional[str] = None,
        cached_results_dir: Optional[str] = None,
    ):
        """
        Launch batch experiments across multiple model checkpoints/steps.
        
        Args:
            model: Model name (default: pythia_1b)
            layer_id: Layer to analyze (default: 1)
            save_dir: Base directory to save results
            revisions: List of revisions to process
            dataset: Dataset to use (default: wikitext)
            seed: Random seed (default: 1)
            exp1: Plot 3D feature visualization. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp2: Layerwise analysis. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp3: Intervention analysis. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp4: Attention visualization. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp5: Extract activation tensors for evolution analysis. This experiment comes from the forked Massive Activations repo, where more information can be found.
            exp6: Offline evolution analysis. This experiment comes from the forked Massive Activations repo, where more information can be found.
            reset_type: Reset type for interventions (default: set_mean)
            access_token: HuggingFace access token
            cached_results_dir: Directory with cached results
        """
        if revisions is None:
            # Default Pythia training steps
            revisions = [
                "step0", "step1", "step2", "step4", "step8", "step16", "step32", 
                "step64", "step128", "step256", "step512", "step1000", "step2000", 
                "step4000", "step6000", "step8000", "step10000", "step12000", 
                "step14000", "step16000", "step20000", "step24000", "step28000", 
                "step32000", "step36000", "step40000", "step50000", "step60000", 
                "step70000", "step80000", "step90000", "step100000", "step110000", 
                "step120000", "step130000", "step140000", "step143000"
            ]
        
        for revision in revisions:
            print(f"Launching experiment for model: {model}:{revision}")
            
            # Create revision-specific save directory
            revision_save_dir = f"{save_dir}/{model}"
            
            # Run discovery with revision
            self.run_experiment(
                model=model,
                revision=revision,
                dataset=dataset,
                seed=seed,
                exp1=exp1,
                exp2=exp2,
                exp3=exp3,
                exp4=exp4,
                exp5=exp5,
                exp6=exp6,
                layer_id=layer_id,
                reset_type=reset_type,
                access_token=access_token,
                savedir=revision_save_dir,
                cached_results_dir=cached_results_dir,
            )
            
            # Clean up HF cache
            import shutil
            hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
            if os.path.exists(hf_cache):
                shutil.rmtree(hf_cache)
    
    def analyze_experiment_result(
        self,
        result_root: str,
        model_code: Optional[str] = None,
        quantities: tuple = ("ratio", "top1", "median"),
        outdir: str = "plots/evolution",
    ):
        """
        Run evolution analysis on discovered data. It will run the full pipeline of fitting, time series plotting, and diagnostic plotting for the specified model and quantities.
        
        Args:
            result_root: Root directory containing results
            model_code: Model identifier
            quantities: Quantities to analyze
            outdir: Output directory for plots
        """
        # This calls the evolution_main functions: fit, time_series, and plot
        run_full_evolution_analysis_on_MAs(
            result_root=result_root,
            model_code=model_code,
            quantities=quantities,
            outdir=outdir
        )

    def noise_analysis(
        self,
        result_root: str,
        model_code: str,
        metrics: str = "top1,median,top1_ratio",
        outdir: str = "plots/noise",
        std_ddof: int = 1,
        min_step_if_step_in_name: int = 1000,
        include_std_line: bool = True,
        n_samples: int = 10,
        confidence: float = 0.95,
        cv_stat: str = "mean_cv_pct",
        target_error_pct: float = 5.0,
    ):
        """
        Analyze activation noise (std and CV%) from stats files.

        Args:
            result_root: Root directory containing results
            model_code: Model identifier
            metrics: Comma-separated metric list to plot
            outdir: Output directory for plots
            std_ddof: Degrees of freedom for std (1 = sample std)
            min_step_if_step_in_name: Skip step files below this threshold (except step 0)
            include_std_line: Include std-over-steps line plots
            n_samples: Number of sequences per step (used for SEM/CI)
            confidence: Confidence level for CI
            cv_stat: Which CV statistic to use from noise_summary.json
            target_error_pct: Target error (percent of mean) for sample-size estimate
        """
        return activation_noise(
            result_root=result_root,
            model_code=model_code,
            metrics=metrics,
            outdir=outdir,
            std_ddof=std_ddof,
            min_step_if_step_in_name=min_step_if_step_in_name,
            include_std_line=include_std_line,
            n_samples=n_samples,
            confidence=confidence,
            cv_stat=cv_stat,
            target_error_pct=target_error_pct,
        )

    def noise_report(
        self,
        result_root: str,
        model_codes: str,
        metrics: str = "top1,median,top1_ratio",
        outdir: str = "plots/noise",
        std_ddof: int = 1,
        min_step_if_step_in_name: int = 1000,
        n_samples: int = 10,
        confidence: float = 0.95,
        cv_stat: str = "mean_cv_pct",
        target_error_pct: float = 5.0,
    ):
        """
        Generate per-model reports and LaTeX tables from existing noise summaries.

        Args:
            result_root: Root directory containing results
            model_codes: Comma-separated list of model identifiers
            metrics: Comma-separated metric list to include
            outdir: Output directory where noise summaries live
            std_ddof: Degrees of freedom for std (1 = sample std)
            min_step_if_step_in_name: Skip step files below this threshold (except step 0)
            n_samples: Number of sequences per step (used for SEM/CI)
            confidence: Confidence level for CI
            cv_stat: Which CV statistic to use from noise_summary.json
            target_error_pct: Target error (percent of mean) for sample-size estimate
        """
        return noise_report(
            result_root=result_root,
            model_codes=model_codes,
            metrics=metrics,
            outdir=outdir,
            std_ddof=std_ddof,
            min_step_if_step_in_name=min_step_if_step_in_name,
            n_samples=n_samples,
            confidence=confidence,
            cv_stat=cv_stat,
            target_error_pct=target_error_pct,
        )
    
    def fit(self, result_root: str, model_code: Optional[str] = None, outdir: str = "plots/evolution"):
        """Compute curve fits for evolution analysis. This is a separate step in case users want to customize the fitting procedure or use the fitted parameters for other analyses."""
        return fit(result_root, model_code, outdir)
    
    def time_series(self, result_root: str, model_code: Optional[str] = None, outdir: str = "plots/evolution"):
        """Plot time series for evolution analysis. This is a separate step in case users want to customize the time series plotting or use the time series data for other analyses."""
        return time_series(result_root, model_code, outdir)
    
    def plot(self, result_root: str, model_code: Optional[str] = None, quantities: tuple = ("ratio", "top1", "median"), outdir: str = "plots/evolution"):
        """Plot diagnostics for fitted series. This is a separate step in case users want to customize the diagnostic plotting or use the diagnostic data for other analyses."""
        return plot(result_root, model_code, quantities, outdir)
    
    def simple_fits(self, result_root: str, model_code: Optional[str] = None, quantity: str = "ratio", outdir: str = "plots/evolution"):
        """Generate simple fit plots. This is a custom step for running simplified fit-only plots (no residuals, no std) for the specified layers. The layer_ids argument can be a comma-separated string of layer indices (e.g., "1,5,10") or None to include all layers."""
        return simple_fits(result_root, model_code, quantity, outdir)

    def r2_table(self, result_root: str, model_code: Optional[str] = None, quantities: tuple = ("ratio", "top1", "median"), outdir: str = "plots/evolution"):
        """Generate average-R^2 tables; if model_code is omitted, scan all models in result_root."""
        return run_r2_table_analysis(result_root, model_code, quantities, outdir)


def main():
    """Main entry point for the CLI."""
    fire.Fire(MassiveActivationsCLI)


if __name__ == "__main__":
    main()
