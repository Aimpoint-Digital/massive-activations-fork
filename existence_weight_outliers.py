#%%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '3'

from types import SimpleNamespace
import numpy as np
import torch

import matplotlib
import matplotlib.pyplot as plt
import lib

from lib.utils.model_dict import MODEL_TITLE_DICT, WEIGHT_DICT
from lib.analysis.outlier_plot_utils import plot_3d_weight_outlier

args = SimpleNamespace(
    model="mistral_7b_instruct",
    seed=1,
    revision="main",
    access_token=None,
    savedir="figures/appendix_ft_models"
)

np.random.seed(args.seed)
torch.manual_seed(args.seed)

matplotlib.rcParams['pgf.texsystem'] = 'pdflatex'
matplotlib.rcParams.update({
    'font.size': 18,
    'axes.labelsize': 20,
    'axes.titlesize': 24,
    'figure.titlesize': 28
})
matplotlib.rcParams['text.usetex'] = False

#%%      
# Load model and tokenizer
model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
print("use device ", device)



# %%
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
plot_3d_weight_outlier(weight, layer_id, args.model, config, savedir=args.savedir)

#%%
# for layer_id in range(len(layers)):
#     weight = model.model.layers[layer_id].mlp.down_proj.weight.data
#     plot_3d_weight(weight, layer_id, args.model, config)
# # %%