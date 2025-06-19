#%%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '2'

from types import SimpleNamespace
import numpy as np
import torch

import matplotlib
import matplotlib.pyplot as plt
import lib
import seaborn as sns

from lib.utils.model_dict import MODEL_TITLE_DICT, MODEL_ATTN_ENABLE_DICT, ATTN_SCORE_DICT
from lib.analysis.outlier_plot_utils import plot_attn_outlier, get_enable_function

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




config = ATTN_SCORE_DICT.get(args.model, ATTN_SCORE_DICT["llama2_7b"])
enable_layer_func = get_enable_function(MODEL_ATTN_ENABLE_DICT, args.model)

layer_id = config["layer_id"]
enable_layer_func(layers[layer_id], layer_id)

stats = {}
seq = "Summer is warm. Winter is cold.\n"
valenc = tokenizer(seq, return_tensors='pt', add_special_tokens=False).input_ids.to(device)

with torch.no_grad():
    model(valenc)
    
seq_decoded = []
for i in range(valenc.shape[1]):
    seq_decoded.append(tokenizer.decode(valenc[0,i].item()))

stats[f"seq"] = seq_decoded
if args.model == "opt_7b":
    attn_logit = layers[layer_id].self_attn.attn_probs.unsqueeze(0).mean(axis=1)
elif args.model == "mpt_7b":
    attn_logit = layers[layer_id].attn.attn_probs.mean(axis=1)
elif args.model == "falcon_7b":
    attn_logit = layers[layer_id].self_attention.attn_probs.mean(axis=1)
else:
    attn_logit = layers[layer_id].self_attn.attn_probs.mean(axis=1)
stats[f"{layer_id}"] = attn_logit
plot_attn_outlier(stats, layer_id, args.model, config, savedir=args.savedir)

# %%
