#%%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '1'

from types import SimpleNamespace
import numpy as np
import torch

import matplotlib
import matplotlib.pyplot as plt
import lib

from lib.utils.model_dict import MODEL_TITLE_DICT, MODEL_LAYER_ENABLE_DICT, ACTIVATION_OUTPUT_DICT
from lib.analysis.outlier_plot_utils import plot_3d_feat_outlier, get_enable_function

#%%
args = SimpleNamespace(
    model="llama2_7b",
    seed=1,
    revision="main",
    access_token=None,
    savedir="figures/existence"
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

#%%
config = ACTIVATION_OUTPUT_DICT.get(args.model, ACTIVATION_OUTPUT_DICT["llama2_7b"])
# 获取适当的启用解码层函数
enable_layer_func = get_enable_function(MODEL_LAYER_ENABLE_DICT, args.model)

# %%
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
feat_abs = layers[layer_id].feat.abs()
stats[f"{layer_id}"] = feat_abs
plot_3d_feat_outlier(stats, layer_id, args.model, config, savedir=args.savedir, suffix="out")

# %%
