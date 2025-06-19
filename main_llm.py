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
    parser.add_argument(
        "--outlier",
        type=str,
        choices=["act_down", "act_layer", "attn", "weight"],
        help="run outlier visualization",
    )
    parser.add_argument("--layer_id", type=int, default=1)
    parser.add_argument("--reset_type", type=str, default="set_mean")
    parser.add_argument("--access_token", type=str, help="type in your access token here", default=os.environ.get('HF_TOKEN', ''))
    parser.add_argument("--savedir", type=str)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    save_stats_path = os.path.join(args.savedir, "stats")
    os.makedirs(args.savedir, exist_ok=True)
    os.makedirs(save_stats_path, exist_ok=True)


    start_0 = time.time()
    if args.exp1: ### visualize the output feature of a layer in LLMs

        save_stats_file = os.path.join(save_stats_path, f"exp1_{args.model}_{args.revision}_{args.layer_id}")
        if os.path.exists(save_stats_file):
            with open(save_stats_file, 'w') as f:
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


    elif args.outlier:
        start = time.time()
        model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
        print("===============================================================")
        print(f"Took {time.time() - start} seconds to load model")
        print("  Using device: ", device)

        if args.outlier == "act_layer":
            from lib.utils.model_dict import MODEL_LAYER_ENABLE_DICT, ACTIVATION_OUTPUT_DICT

            config = ACTIVATION_OUTPUT_DICT.get(args.model, ACTIVATION_OUTPUT_DICT["llama2_7b"]) 
            enable_layer_func = lib.get_enable_function(MODEL_LAYER_ENABLE_DICT, args.model)
            layer_id = config["layer_id"]
            enable_layer_func(layers[layer_id], layer_id)

            stats = {}
            seq = "Summer is warm. Winter is cold.\n"
            valenc = tokenizer(seq, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
            with torch.no_grad():
                model(valenc)
            stats["seq"] = [tokenizer.decode(valenc[0,i].item()) for i in range(valenc.shape[1])]
            stats[f"{layer_id}"] = layers[layer_id].feat.abs()
            lib.plot_3d_feat_outlier(stats, layer_id, args.model, config, savedir=args.savedir, suffix="out")

        elif args.outlier == "act_down":
            from lib.utils.model_dict import MODEL_DOWN_ENABLE_DICT, DOWN_INPUT_DICT

            config = DOWN_INPUT_DICT.get(args.model, DOWN_INPUT_DICT["llama2_7b"])
            enable_layer_func = lib.get_enable_function(MODEL_DOWN_ENABLE_DICT, args.model)

            if "layer_params" in config:
                layer_params = config["layer_params"]
            else:
                layer_params = {config["layer_id"]: config}

            seq = "Summer is warm. Winter is cold.\n"
            valenc = tokenizer(seq, return_tensors='pt', add_special_tokens=False).input_ids.to(device)

            for layer_id, params in layer_params.items():
                enable_layer_func(layers[layer_id], layer_id)
                with torch.no_grad():
                    model(valenc)
                stats = {"seq": [tokenizer.decode(valenc[0,i].item()) for i in range(valenc.shape[1])]}
                if args.model in ["llama2_7b", "llama2_7b_chat", "llama2_13b", "llama2_13b_chat", "llama3_8b", "mistral_7b", "falcon_7b", "mistral_7b_instruct"]:
                    feat_abs = layers[layer_id].mlp.feat.abs()
                elif args.model in ["opt_7b"]:
                    feat_abs = layers[layer_id].feat.unsqueeze(0).abs()
                elif args.model in ["mpt_7b"]:
                    feat_abs = layers[layer_id].ffn.feat.abs()
                else:
                    feat_abs = layers[layer_id].mlp.feat.abs()
                stats[f"{layer_id}"] = feat_abs
                lib.plot_3d_feat_outlier(stats, layer_id, args.model, config=params, savedir=args.savedir, suffix="down")

        elif args.outlier == "attn":
            from lib.utils.model_dict import MODEL_ATTN_ENABLE_DICT, ATTN_SCORE_DICT

            config = ATTN_SCORE_DICT.get(args.model, ATTN_SCORE_DICT["llama2_7b"])
            enable_layer_func = lib.get_enable_function(MODEL_ATTN_ENABLE_DICT, args.model)
            layer_id = config["layer_id"]
            enable_layer_func(layers[layer_id], layer_id)

            seq = "Summer is warm. Winter is cold.\n"
            valenc = tokenizer(seq, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
            with torch.no_grad():
                model(valenc)

            if args.model == "opt_7b":
                attn_logit = layers[layer_id].self_attn.attn_probs.unsqueeze(0).mean(axis=1)
            elif args.model == "mpt_7b":
                attn_logit = layers[layer_id].attn.attn_probs.mean(axis=1)
            elif args.model == "falcon_7b":
                attn_logit = layers[layer_id].self_attention.attn_probs.mean(axis=1)
            else:
                attn_logit = layers[layer_id].self_attn.attn_probs.mean(axis=1)
            stats = {"seq": [tokenizer.decode(valenc[0,i].item()) for i in range(valenc.shape[1])], f"{layer_id}": attn_logit}
            lib.plot_attn_outlier(stats, layer_id, args.model, config, savedir=args.savedir)

        elif args.outlier == "weight":
            from lib.utils.model_dict import WEIGHT_DICT

            config = WEIGHT_DICT.get(args.model, WEIGHT_DICT["llama2_7b"])
            layer_id = config["layer_id"]

            if args.model in ["llama2_7b", "llama2_7b_chat", "llama2_13b", "llama2_13b_chat", "llama3_8b", "mistral_7b", "mistral_7b_instruct"]:
                weight = model.model.layers[layer_id].mlp.down_proj.weight.data
            elif args.model in ["phi2"]:
                weight = model.model.layers[layer_id].mlp.fc2.weight.data
            elif args.model in ["mpt_7b"]:
                weight = model.transformer.blocks[layer_id].ffn.down_proj.weight.data
            elif args.model in ["opt_7b"]:
                weight = model.model.decoder.layers[layer_id].fc2.weight.data
            elif args.model in ["falcon_7b"]:
                weight = model.transformer.h[layer_id].mlp.dense_4h_to_h.weight.data
            else:
                weight = model.model.layers[layer_id].mlp.down_proj.weight.data

            lib.plot_3d_weight_outlier(weight, layer_id, args.model, config, savedir=args.savedir)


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


    print(f"Took {start_0 - time.time()} seconds to do experiment and plots")
