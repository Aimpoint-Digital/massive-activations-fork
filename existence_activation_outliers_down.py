#%%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '1'

from types import SimpleNamespace
import numpy as np
import torch

import matplotlib
import matplotlib.pyplot as plt
import lib

from lib.utils.model_dict import MODEL_TITLE_DICT, MODEL_DOWN_ENABLE_DICT, DOWN_INPUT_DICT
from lib.analysis.outlier_plot_utils import plot_3d_feat_outlier, get_enable_function

#%%

args = SimpleNamespace(
    model="llama2_13b_chat",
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

#%%
config = DOWN_INPUT_DICT.get(args.model, DOWN_INPUT_DICT["llama2_7b"])
# 获取适当的启用解码层函数
enable_layer_func = get_enable_function(MODEL_DOWN_ENABLE_DICT, args.model)

# 判断是否有 layer_params，如果有就循环处理
if "layer_params" in config:
    layer_params = config["layer_params"]
    for layer_id, params in layer_params.items():
        enable_layer_func(layers[layer_id], layer_id)

        stats = {}
        seq = "Summer is warm. Winter is cold.\n"
        valenc = tokenizer(seq, return_tensors='pt', add_special_tokens=False).input_ids.to(device)

        with torch.no_grad():
            model(valenc)

        seq_decoded = []
        for i in range(valenc.shape[1]):
            seq_decoded.append(tokenizer.decode(valenc[0, i].item()))

        stats[f"seq"] = seq_decoded
        feat_abs = layers[layer_id].mlp.feat.abs()
        stats[f"{layer_id}"] = feat_abs

        # 简化参数传递，将params直接传递给plot_3d_feat_outlier
        plot_3d_feat_outlier(stats, layer_id, args.model, config=params, savedir=args.savedir, suffix="down")

else:
    # 如果没有 layer_params，则处理单一层的情况
    layer_id = config["layer_id"]
    enable_layer_func(layers[layer_id], layer_id)

    stats = {}
    seq = "Summer is warm. Winter is cold.\n"
    valenc = tokenizer(seq, return_tensors='pt', add_special_tokens=False).input_ids.to(device)

    with torch.no_grad():
        model(valenc)

    seq_decoded = []
    for i in range(valenc.shape[1]):
        seq_decoded.append(tokenizer.decode(valenc[0, i].item()))

    stats[f"seq"] = seq_decoded
    if args.model in ["llama2_7b", "llama2_7b_chat", "llama2_13b", "llama2_13b_chat", "llama3_8b", "mistral_7b", "falcon_7b", "mistral_7b_instruct"]:
        feat_abs = layers[layer_id].mlp.feat.abs()
    elif args.model in ["opt_7b"]:
        feat_abs = layers[layer_id].feat.unsqueeze(0).abs()
    elif args.model in ["mpt_7b"]:
        feat_abs = layers[layer_id].ffn.feat.abs()
    stats[f"{layer_id}"] = feat_abs

    # 直接传递config作为参数
    plot_3d_feat_outlier(stats, layer_id, args.model, config=config, savedir=args.savedir, suffix="down")

# %%