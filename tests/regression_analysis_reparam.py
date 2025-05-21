import json
import pandas as pd
import os
from huggingface_hub import hf_hub_download

rows = []  # Each row will become one entry in the final DataFrame

results_folder = '../results'

print(f"Checking: {os.listdir(results_folder)}")

for model in os.listdir(results_folder):
    print(f"Model step 1: {model}")
    if "pythia" in model:
        print(f"Checking: {model}")
        model_path = f"{results_folder}" + "/" + f"{model}" + "/layer_fit_params.json"

        # Load layer fit parameters
        with open(model_path, 'r') as f:
            data = json.load(f)

        # Infer repo name from filename
        repo_id = f"EleutherAI/{model.replace('_', '-')}"

        try:
            # Download HuggingFace config
            config_fp = hf_hub_download(repo_id=repo_id, filename="config.json")

            with open(config_fp, 'r') as f:
                config = json.load(f)

            # Extract model-level features
            num_hidden_layers = config.get("num_hidden_layers")
            hidden_act = config.get("hidden_act")
            hidden_size = config.get("hidden_size")
            intermediate_size = config.get("intermediate_size")
            layer_norm_eps = config.get("layer_norm_eps")
            max_position_embeddings = config.get("max_position_embeddings")
            num_attention_heads = config.get("num_attention_heads")
            rotary_emb_base = config.get("rotary_emb_base")
            rotary_pct = config.get("rotary_pct")

            # Loop over layers
            for layer_idx, layer in enumerate(data):
                popt = layer["reparam"]["popt"]

                row = {
                    "model": model,
                    "layer_index": layer_idx,
                    "layer_index_norm": layer_idx / num_hidden_layers,  # normalized
                    "num_hidden_layers": num_hidden_layers,
                    "hidden_act": hidden_act,
                    "hidden_size": hidden_size,
                    "intermediate_size": intermediate_size,
                    "layer_norm_eps": layer_norm_eps,
                    "max_position_embeddings": max_position_embeddings,
                    "num_attention_heads": num_attention_heads,
                    "rotary_emb_base": rotary_emb_base,
                    "rotary_pct": rotary_pct,
                    "param_a": popt[0],
                    "param_a1": popt[1],
                    "param_b": popt[2],
                    "param_g": popt[3],
                    "param_d": popt[4],
                }

                rows.append(row)

        except Exception as e:
            print(f"Skipping {model}: {e}")

# Build final DataFrame
output_df = pd.DataFrame(rows)

# Optionally save it
output_df.to_csv("fitted_param_dataset_reparam.csv", index=False)
