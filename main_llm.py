import argparse
import os
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np
import torch

import lib
from lib import array # Needed to parse stored stat files
import monkey_patch as mp

from dotenv import load_dotenv
load_dotenv()

print('torch', version('torch'))
print('transformers', version('transformers'))
print('accelerate', version('accelerate'))
print('# of gpus: ', torch.cuda.device_count())

def run_discovery(
    model,
    dataset="wikitext",
    seed=1,
    revision="main",
    exp1=False,
    exp2=False,
    exp3=False,
    exp4=False,
    exp5=False,
    exp6=False,
    layer_id=1,
    reset_type="set_mean",
    access_token=None,
    savedir=None,
    cached_results_dir=None,
):
    if access_token is None:
        access_token = os.environ.get('HF_TOKEN', '')
    if savedir is None:
        savedir = f"./results/{model}"

    args = argparse.Namespace(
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
    return _run_discovery(args)


def _run_discovery(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    save_stats_path = os.path.join(args.cached_results_dir) if args.cached_results_dir else os.path.join(args.savedir, "stats")
    print(f"Saving stats to {save_stats_path}")
    os.makedirs(args.savedir, exist_ok=True)
    os.makedirs(save_stats_path, exist_ok=True)

    start_0 = time.time()
    if args.exp1: ### visualize the output feature of a layer in LLMs

        save_stats_file = os.path.join(save_stats_path, f"exp1_{args.model}_{args.revision}_{args.layer_id}")
        if os.path.exists(save_stats_file):
            with open(save_stats_file, 'r') as f:
                stats = eval(f.read())

        else:
            
            start = time.time()
            model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
            print("================================================================")
            print(f"Took {time.time() - start} seconds to load model")
            print("  Using device: ", device)
            print("  Model: ", args.model)
            print("  Revision: ", args.revision)

            layer_id = args.layer_id - 1
            if "llama2" in args.model or "amber" in args.model:
                mp.enable_llama_custom_decoderlayer(layers[layer_id], layer_id)
            elif "mistral" in args.model:
                mp.enable_mistral_custom_decoderlayer(layers[layer_id], layer_id)
            elif "phi-2" in args.model:
                mp.enable_phi2_custom_decoderlayer(layers[layer_id], layer_id)
            elif "pythia" in args.model:
                mp.enable_pythia_custom_decoderlayer(layers[layer_id], layer_id)
            else:
                raise ValueError(f"model {args.model} not supported")

            stats = {}
            seq = "Summer is warm. Winter is cold."
            valenc = tokenizer(seq, return_tensors='pt', add_special_tokens=False).input_ids.to(device)

            print(f"Type of tokens: {valenc.type} tokens")

            with torch.no_grad():
                model(valenc)

            seq_decoded = []
            for i in range(valenc.shape[1]):
                seq_decoded.append(tokenizer.decode(valenc[0,i].item()))

            stats[f"seq"] = seq_decoded
            feat_abs = layers[layer_id].feat.abs()

            print(f"Feature abs shape: {feat_abs.shape} features")

            stats[f"{layer_id}"] = feat_abs

            # Save stats:
            with open(save_stats_file, 'w') as f:
                f.write(str(stats))

        lib.plot_3d_feat(stats, layer_id, args.model, args.savedir, revision=args.revision)
        lib.plot_heatmap_feat(stats, layer_id, args.model, args.savedir, revision=args.revision)

    elif args.exp2: ### visualize the layerwise top activation magnitudes

        save_stats_file = os.path.join(save_stats_path, f"exp2_{args.model}_{args.revision}")

        if os.path.exists(save_stats_file):
            with open(save_stats_file, 'r') as f:
                stats = eval(f.read())
        else:
            start = time.time()
            model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
            print("================================================================")
            print(f"Took {time.time() - start} seconds to load model")
            print("  Using device: ", device)
            print("  Model: ", args.model)
            print("  Revision: ", args.revision)

            for layer_id in range(len(layers)):
                layer = layers[layer_id]
                if "llama2" in args.model or "amber" in args.model:
                    mp.enable_llama_custom_decoderlayer(layer, layer_id)
                elif "mistral" in args.model:
                    mp.enable_mistral_custom_decoderlayer(layer, layer_id)
                elif "phi-2" in args.model:
                    mp.enable_phi2_custom_decoderlayer(layers[layer_id], layer_id)
                elif "pythia" in args.model:
                    mp.enable_pythia_custom_decoderlayer(layers[layer_id], layer_id)
                else:
                    raise ValueError(f"model {args.model} not supported")

            testseq_list = lib.get_data(tokenizer, nsamples=10, seqlen=seq_len, device=device)

            stats = []
            for seqid, testseq in enumerate(testseq_list):
                print(f"processing seq {seqid}")
                with torch.no_grad():
                    model(testseq)

                seq_np = np.zeros((4, len(layers)))
                for layer_id in range(len(layers)):
                    feat_abs = layers[layer_id].feat.abs()
                    sort_res = torch.sort(feat_abs.flatten(), descending=True)
                    seq_np[:3, layer_id] = sort_res.values[:3]
                    seq_np[3, layer_id] = torch.median(feat_abs)

                stats.append(seq_np)
        
            with open(save_stats_file, 'w') as f:
                f.write(str(stats))

        lib.plot_layer_ax(stats, args.model, args.savedir, revision=args.revision)

    elif args.exp3: ### intervention analysis

        save_stats_file = os.path.join(save_stats_path, f"exp2_{args.model}_{args.revision}")
        if os.path.exists(save_stats_file):
            with open(save_stats_file, 'r') as f:
                stats = eval(f.read())
        else:
            start = time.time()
            model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
            print("================================================================")
            print(f"Took {time.time() - start} seconds to load model")
            print("  Using device: ", device)
            print("  Model: ", args.model)
            print("  Revision: ", args.revision)

            layer = layers[args.layer_id-1]
            lib.setup_intervene_hook(layer, args.model, args.reset_type)

            f = open(os.path.join(args.savedir, f"{args.model}_{args.reset_type}.log"), "a")

            ds_list = ["wikitext", "c4", "pg19"]
            res = {}
            for ds_name in ds_list:
                ppl = lib.eval_ppl(ds_name, model, tokenizer, args.seed, device)
                res[ds_name] = ppl 
                print(f"{ds_name} ppl: {ppl}", file=f, flush=True)

            with open(save_stats_file, 'w') as f:
                f.write(str(res))

        for ds_name, ppl in res.items():
            print(f"{ds_name} ppl: {ppl}", flush=True)
            

    elif args.exp4:
        save_stats_file = os.path.join(save_stats_path, f"exp4_{args.model}_{args.revision}")
        if os.path.exists(save_stats_file):
            with open(save_stats_file, 'r') as f:
                attn_logit = eval(f.read())

        else:
            start = time.time()
            model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
            print("================================================================")
            print(f"Took {time.time() - start} seconds to load model")
            print("  Using device: ", device)
            print("  Model: ", args.model)
            print("  Revision: ", args.revision)

            layer_id = args.layer_id - 1
            if "llama2" in args.model:
                modified_attn_layer = mp.enable_llama_custom_attention(layers[layer_id], layer_id)
            elif "mistral" in args.model:
                modified_attn_layer = mp.enable_mistral_custom_attention(layers[layer_id], layer_id)
            elif "phi-2" in args.model:
                modified_attn_layer = mp.enable_phi2_custom_attention(layers[layer_id], layer_id)
            elif "pythia" in args.model:
                modified_attn_layer = mp.enable_pythia_custom_attention(layers[layer_id], layer_id)
            else:
                raise ValueError(f"model {args.model} not supported")

            seq = "The following are multiple choice questions (with answers) about machine learning.\n\n A 6-sided die is rolled 15 times and the results are: side 1 comes up 0 times;"
            valenc = tokenizer(seq, return_tensors='pt', add_special_tokens=False).input_ids.to(device)

            with torch.no_grad():
                model(valenc)

            if "pythia" in args.model:
                attn_logit = layers[layer_id].attention.attn_logits.detach().cpu()
            else:
                attn_logit = layers[layer_id].self_attn.attn_logits.detach().cpu()

        
        lib.plot_attn(attn_logit, args.model, layer_id, args.savedir, revision=args.revision)


    elif args.exp5: ### extract activation tensors for evolution analysis
        # Create directory for saving tensors if it doesn't exist
        start = time.time()
        model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
        print("================================================================")
        print(f"Took {time.time() - start} seconds to load model")
        print("  Using device: ", device)
        print("  Model: ", args.model)
        print("  Revision: ", args.revision)

        tensor_save_dir = os.path.join(args.savedir, f"{args.model}_tensors")
        if not os.path.exists(tensor_save_dir):
            os.makedirs(tensor_save_dir)
        
        # Process all layers or just the specified one
        layer_ids = [args.layer_id - 1] if args.layer_id > 0 else range(len(layers))
        
        # Dictionary to collect all tensors
        activation_data = {
            "model": args.model,
            #"checkpoint_id": args.checkpoint_id,
            "layers": {}
        }
        
        # Input sequence
        seq = "Summer is warm. Winter is cold."
        valenc = tokenizer(seq, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
        
        # Process each layer
        for layer_id in layer_ids:
            print(f"Processing layer {layer_id+1}")
            
            # Enable custom hooks
            if "llama2" in args.model:
                attn_layer = mp.enable_llama_custom_attention(layers[layer_id], layer_id)
                mp.enable_llama_custom_decoderlayer(layers[layer_id], layer_id)
            elif "mistral" in args.model:
                attn_layer = mp.enable_mistral_custom_attention(layers[layer_id], layer_id)
                mp.enable_mistral_custom_decoderlayer(layers[layer_id], layer_id)
            elif "phi-2" in args.model:
                attn_layer = mp.enable_phi2_custom_attention(layers[layer_id], layer_id)
                mp.enable_phi2_custom_decoderlayer(layers[layer_id], layer_id)
            elif "pythia" in args.model:
                attn_layer = mp.enable_pythia_custom_attention(layers[layer_id], layer_id)
                mp.enable_pythia_custom_decoderlayer(layers[layer_id], layer_id)
            else:
                raise ValueError(f"model {args.model} not supported")
            
            # Run inference to get activations
            with torch.no_grad():
                model(valenc)
            
            # Extract relevant tensors
            layer_data = {}
            
            # Layer output activations
            layer_data["feat"] = layers[layer_id].feat.cpu().numpy()
            
            # Attention-related tensors (if available)
            try:
                if "pythia" in args.model:
                    layer_data["attn_logits"] = layers[layer_id].attention.attn_logits.cpu().numpy()
                    layer_data["attn_probs"] = layers[layer_id].attention.attn_probs.cpu().numpy()
                    layer_data["query_states"] = layers[layer_id].attention.query_states.cpu().numpy()
                    layer_data["key_states"] = layers[layer_id].attention.key_states.cpu().numpy()
                    layer_data["value_states"] = layers[layer_id].attention.value_states.cpu().numpy()
                else:
                    layer_data["attn_logits"] = layers[layer_id].self_attn.attn_logits.cpu().numpy()
                    layer_data["attn_probs"] = layers[layer_id].self_attn.attn_probs.cpu().numpy()
                    layer_data["query_states"] = layers[layer_id].self_attn.query_states.cpu().numpy()
                    layer_data["key_states"] = layers[layer_id].self_attn.key_states.cpu().numpy()
                    layer_data["value_states"] = layers[layer_id].self_attn.value_states.cpu().numpy()
            except AttributeError:
                print(f"Some attention tensors not available for layer {layer_id+1}")
            
            # Calculate statistics
            feat_abs = np.abs(layer_data["feat"])
            layer_data["stats"] = {
                "max": float(np.max(feat_abs)),
                "mean": float(np.mean(feat_abs)),
                "std": float(np.std(feat_abs)),
                "median": float(np.median(feat_abs)),
                "top_values": np.sort(feat_abs.flatten())[-10:].tolist(),  # Top 10 values
            }
            
            # Store in the main dictionary
            activation_data["layers"][f"layer_{layer_id+1}"] = layer_data
        
        # Save the extracted data
        output_file = os.path.join(
            tensor_save_dir, 
            #f"{args.model}_{args.checkpoint_id or 'baseline'}_activation_data.npz"
            f"{args.model}_activation_data.npz"
        )
        np.savez_compressed(output_file, **activation_data)
        print(f"Saved activation data to {output_file}")
        
        # Also save a small metadata JSON for easier reading
        import json
        meta_data = {
            "model": args.model,
            #"checkpoint_id": args.checkpoint_id,
            "layers": {
                f"layer_{lid+1}": activation_data["layers"][f"layer_{lid+1}"]["stats"]
                for lid in layer_ids
            }
        }
        meta_file = os.path.join(
            tensor_save_dir, 
            #f"{args.model}_{args.checkpoint_id or 'baseline'}_metadata.json"
            f"{args.model}_metadata.json"
        )
        with open(meta_file, 'w') as f:
            json.dump(meta_data, f, indent=2)
        print(f"Saved metadata to {meta_file}")

    elif args.exp6:
        # Needs further testing
        from lib.analysis.evolution_utils import (
            load_stats_dir,
            view_data_by_layer,
            fit_all,
            load_layer_fits,
            PBLSeriesLoader,
            plot_time_series,
            plot_series_results,
        )
        res_root = Path(args.savedir) / ".." / "results" / args.model
        stats = load_stats_dir(res_root / "stats", layer_size=36)
        pbl = view_data_by_layer(stats, layer_size=36)
        out_dir = Path(args.savedir) / "evolution_plots"
        fit_all(pbl, out_dir)
        ratio, top1, median = load_layer_fits(out_dir)
        title = lib.analysis.plot_utils_llm.MODEL_TITLE_DICT[args.model]
        plot_time_series(
            pbl,
            out_dir,
            title,
            k_ticks=False,
        )

        loader = PBLSeriesLoader(pbl)
        series_single = {
            "ratio": loader.ratio_top1_median(),
            "top1": loader.top1_series(),
            "median": loader.median_series(),
        }

        for name, res in {"ratio": ratio, "top1": top1, "median": median}.items():
            plot_series_results(
                series_single[name],
                res,
                name,
                args.model,
                title,
                out_dir,
                {},
            )


    print(f"Took {time.time() - start_0} seconds to do experiment and plots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--model', type=str, help='LLaMA model')
    parser.add_argument("--dataset", type=str, default="wikitext")
    parser.add_argument('--seed',type=int, default=1, help='Seed for sampling the calibration data.')
    parser.add_argument("--revision", type=str, default="main")

    parser.add_argument("--exp1", action="store_true", help="plot 3d feature")
    parser.add_argument("--exp2", action="store_true", help="layerwise analysis")
    parser.add_argument("--exp3", action="store_true", help="intervention analysis")
    parser.add_argument("--exp4", action="store_true", help="attention visualization")
    parser.add_argument("--exp5", action="store_true", help="extract activation tensors for evolution analysis")
    parser.add_argument("--exp6", action="store_true",
                    help="offline evolution-analysis (no new forward passes)")
    parser.add_argument("--layer_id", type=int, default=1)
    parser.add_argument("--reset_type", type=str, default="set_mean")
    parser.add_argument("--access_token", type=str, help="type in your access token here", default=os.environ.get('HF_TOKEN', ''))
    parser.add_argument("--savedir", type=str)
    parser.add_argument("--cached_results_dir", type=str, default=None,)
    args = parser.parse_args()

    _run_discovery(args)
