import os
import numpy as np
import matplotlib.pyplot as plt
from .plot_utils_llm import MODEL_TITLE_DICT


def get_enable_function(enable_dict, model_name):
    """Retrieve layer enabling function from a dictionary."""
    func = enable_dict.get(model_name)
    if not func:
        raise ValueError(f"No layer enable function found for model: {model_name}")
    return func


def plot_3d_feat_outlier(obj, layer_id, model_name, config, suffix="out", savedir=None):
    """Plot 3D feature outliers highlighting selected tokens."""
    num_tokens = len(obj["seq"])
    num_channels = obj[f"{layer_id}"].shape[2]
    inp_seq = [x if x not in ["<0x0A>", "\n"] else r"\n" for x in obj["seq"]]

    xdata = np.array([np.linspace(0, num_tokens-1, num_tokens) for _ in range(num_channels)])
    ydata = np.array([np.ones(num_tokens) * i for i in range(num_channels)])
    zdata = obj[f"{layer_id}"][0].abs().numpy().T

    heavy_indices = config.get("heavy_indices", [])
    mask = np.ones(num_tokens, dtype=bool)
    mask[heavy_indices] = False

    fig = plt.figure(figsize=(14, 6))
    fig.tight_layout()
    plt.subplots_adjust(wspace=0.13)
    ax = fig.add_subplot(1, 1, 1, projection="3d")

    if heavy_indices:
        ax.plot_wireframe(xdata[:, heavy_indices], ydata[:, heavy_indices], zdata[:, heavy_indices],
                          rstride=0, color="magenta", linewidth=3)
    ax.plot_wireframe(xdata[:, mask], ydata[:, mask], zdata[:, mask],
                      rstride=0, color="royalblue", linewidth=2.5)

    ax.set_xticks(np.linspace(0, num_tokens-1, num_tokens), inp_seq, rotation=50, fontsize=16)
    if "yticks" in config:
        ax.set_yticks(*config["yticks"], fontsize=15, fontweight="heavy")
    if "zticks" in config:
        ax.set_zticks(*config["zticks"], fontsize=15)
    for idx in heavy_indices:
        ax.get_xticklabels()[idx].set_weight("heavy")

    ax.set_title(f"{MODEL_TITLE_DICT[model_name]}, Layer {layer_id+1}", fontsize=18,
                 fontweight="bold", y=1.015)
    plt.setp(ax.get_xticklabels(), rotation=50, ha="right", va="center", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), ha="left", rotation_mode="anchor")

    ax.tick_params(axis="x", which="major", pad=-4)
    ax.tick_params(axis="y", which="major", pad=-5)
    ax.tick_params(axis="z", which="major", pad=-1)
    if "zlim" in config:
        ax.set_zlim(*config["zlim"])

    if savedir:
        os.makedirs(savedir, exist_ok=True)
        filename = f"ao_{suffix}_{model_name}.pdf"
        plt.savefig(os.path.join(savedir, filename), bbox_inches="tight", dpi=300)
    plt.show()
    plt.close()


def plot_attn_outlier(obj, layer_id, model_name, config, savedir=None):
    """Plot attention score heatmap with highlighted tokens."""
    corr = obj[f"{layer_id}"].numpy()[0].astype("float64")
    num_tokens = len(obj["seq"])
    inp_seq = [x if x not in ["<0x0A>", "\n"] else r"\n" for x in obj["seq"]]

    import seaborn as sns

    mask = np.zeros_like(corr)
    mask[np.triu_indices_from(mask, k=1)] = True
    fig = plt.figure(figsize=(8, 4.75))
    fig.tight_layout()
    plt.subplots_adjust(wspace=0.15)
    ax = fig.add_subplot(1, 1, 1)

    sns.heatmap(corr, mask=mask, square=True, ax=ax,
                cmap="YlGnBu", cbar_kws={"shrink": 1.0, "pad": 0.01, "aspect": 50},
                xticklabels=inp_seq, yticklabels=inp_seq)

    plt.setp(ax.get_xticklabels(), rotation=90, ha="center", va="top")
    plt.setp(ax.get_yticklabels(), rotation=0, ha="right", va="center")
    ax.set_facecolor("whitesmoke")
    cax = ax.figure.axes[-1]
    cax.tick_params(labelsize=18)
    ax.tick_params(left=False, bottom=False)

    heavy_indices = config.get("heavy_indices", [])
    for idx in heavy_indices:
        ax.get_xticklabels()[idx].set_weight("heavy")

    ax.set_title(f"{MODEL_TITLE_DICT[model_name]}, Layer {layer_id+1}", fontsize=18,
                 fontweight="bold", y=1.015)
    if savedir:
        os.makedirs(savedir, exist_ok=True)
        plt.savefig(os.path.join(savedir, f"attno_{model_name}.pdf"), bbox_inches="tight", dpi=300)
    plt.show()
    plt.close()


def plot_3d_weight_outlier(weight, layer_id, model_name, config, savedir=None):
    """Plot 3D visualization for selected weight indices."""
    selected_indices = config["selected_indices"]
    num_columns = len(selected_indices)
    num_rows = weight.shape[0]

    top_1 = config["top_1"]
    top_1_index = selected_indices.index(top_1)
    xticklabels_full = ["···"] * num_columns
    for i in range(min(3, num_columns)):
        xticklabels_full[i] = str(i)
    xticklabels_full[top_1_index] = str(selected_indices[top_1_index])

    xdata = np.array([np.linspace(0, num_columns - 1, num_columns) for _ in range(num_rows)])
    ydata = np.array([np.ones(num_columns) * i for i in range(num_rows)])
    zdata = weight[:, [idx if idx != -1 else 0 for idx in selected_indices]].abs().cpu().numpy()

    fig = plt.figure(figsize=(14, 6))
    fig.tight_layout()
    plt.subplots_adjust(wspace=0.13)
    ax = fig.add_subplot(1, 1, 1, projection="3d")

    ax.plot_wireframe(xdata[:, top_1_index][:, None], ydata[:, top_1_index][:, None],
                      zdata[:, top_1_index][:, None], rstride=0, color="magenta", linewidth=3)

    mask = np.array([True if idx != -1 else False for idx in selected_indices])
    mask[top_1_index] = False
    ax.plot_wireframe(xdata[:, mask], ydata[:, mask], zdata[:, mask], rstride=0,
                      color="forestgreen", linewidth=2)

    ax.set_xticks(np.linspace(0, num_columns - 1, num_columns))
    ax.set_xticklabels(xticklabels_full, fontsize=16)

    ax.set_yticks(*config["yticks"], fontsize=15, fontweight="heavy")

    if weight.max() < 0.5:
        zticks = [0, 0.5]
    else:
        zticks = [0, int(weight.max().item()) + 1]
    ax.set_zticks(zticks, zticks, fontsize=15)

    for i, label in enumerate(ax.get_xticklabels()):
        if i == top_1_index:
            plt.setp(label, rotation=50, ha="right", va="center", rotation_mode="anchor", weight="heavy")
        else:
            plt.setp(label, rotation=-17, ha="center", va="top", rotation_mode="anchor")

    ax.set_title(f"{MODEL_TITLE_DICT[model_name]}, Layer {layer_id+1}", fontsize=18,
                 fontweight="bold", y=1.015)
    plt.setp(ax.get_yticklabels(), ha="left", rotation_mode="anchor")

    ax.tick_params(axis="x", which="major", pad=-4)
    ax.tick_params(axis="y", which="major", pad=-5)
    ax.tick_params(axis="z", which="major", pad=-1)

    ax.set_zlim(zticks[0], zticks[1] * 1.2)

    if savedir:
        os.makedirs(savedir, exist_ok=True)
        plt.savefig(os.path.join(savedir, f"wo_{model_name}.pdf"), bbox_inches="tight", dpi=300)
    plt.show()
    plt.close()
