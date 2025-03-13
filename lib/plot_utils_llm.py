import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

matplotlib.rcParams['pgf.texsystem'] = 'pdflatex'
matplotlib.rcParams.update({
    'font.size': 18,
    'axes.labelsize': 20,
    'axes.titlesize': 24,
    'figure.titlesize': 28
})
matplotlib.rcParams['text.usetex'] = False

MODEL_TITLE_DICT={"llama2_7b": "LLaMA-2-7B", "mistral_7b": "Mistral-7B", 
        "llama2_13b_chat": "LLaMA-2-13B-chat", "llama2_70b_chat": "LLaMA-2-70B-chat",
        "llama2_7b_chat": "LLaMA-2-7B-chat", "llama2_13b": "LLaMA-2-13B", "llama2_70b": "LLaMA-2-70B", 
        "mistral_moe":"Mixtral-8x7B", "falcon_7b": "Falcon-7B", "falcon_40b": "Falcon-40B", "phi-2": "Phi-2",
        "opt_7b":"OPT-7B", "opt_13b": "OPT-13B", "opt_30b": "OPT-30B", "opt_66b": "OPT-66B",
        "mpt_7b": "MPT-7B", "mpt_30b": "MPT-30B", "pythia_7b": "Pythia-7B", "pythia_12b": "Pythia-12B",
        "gpt2": "GPT-2", "gpt2_large": "GPT-2-Large", "gpt2_xl": "GPT-2-XL", "gpt2_medium": "GPT-2-Medium",
        "mistral_moe_instruct": "Mixtral-8x7B-Instruct", "mistral_7b_instruct": "Mistral-7B-Instruct",
        "pythia_14m": "Pythia-14M", "pythia_70m": "Pythia-70M", "pythia_160m": "Pythia-160M",
        "pythia_410m": "Pythia-410M", 
        "pythia_1b": "Pythia-1B",
        "pythia_1.4b": "Pythia-1.4B",
        "pythia_2.8b": "Pythia-2.8B",
        "pythia_6.9b": "Pythia-6.9B",
        "pythia_12b": "Pythia-12B"
}

# def plot_3d_feat_sub(ax, obj, seq_id, layer_id, model_name):
#     num_tokens = len(obj[f"seq"])
#     num_channels = obj[f"{layer_id}"].shape[2]
#     inp_seq = obj[f"seq"]
#     inp_seq = [x if x != "<0x0A>" else r"\n" for x in inp_seq]
#     xdata = np.array([np.linspace(0,num_tokens-1,num_tokens) for i in range(num_channels)])
#     ydata = np.array([np.ones(num_tokens) * i for i in range(num_channels)])
#     zdata = obj[f"{layer_id}"][0].abs().numpy().T
    
#     # Add scaling for small models
#     if "pythia" in model_name.lower():
#         # Calculate appropriate scale factor
#         max_z = np.max(zdata)
#         if max_z < 10:  # If maximum is very small
#             scale_factor = 50 / max_z  # Scale to make max around 50
#             zdata = zdata * scale_factor
#             print(f"Applied scaling factor of {scale_factor:.2f} to make activations visible")
    
#     ax.plot_wireframe(xdata, ydata, zdata, rstride=0, color="royalblue", linewidth=2.5)

#     ax.set_xticks(np.linspace(0,num_tokens-1,num_tokens), inp_seq, 
#                       rotation=50, fontsize=16)

#     # ax.set_zticks([0, 1000, 2000], ["0", "1k", "2k"], fontsize=15)
#     max_z = np.max(zdata)
#     if max_z < 1000:
#         ax.set_zticks([0, max_z/2, max_z], ["0", f"{int(max_z/2)}", f"{int(max_z)}"], fontsize=15)
#     else:
#         ax.set_zticks([0, 1000, 2000], ["0", "1k", "2k"], fontsize=15)

#     # Update the zlim based on data
#     ax.set_zlim(0, max(2400, max_z * 1.1))
#     # ax.set_yticks([1415, 2533], [1415, 2533], fontsize=15, fontweight="heavy")
#     if "pythia" in model_name.lower() or num_channels < 1000:
#         print(f"num channels: {num_channels}")
#         # For smaller models, use actual channel count
#         if num_channels <= 10:
#             yticks = list(range(num_channels))
#         else:
#             yticks = [0, num_channels // 2, num_channels - 1]
#         ax.set_yticks(yticks, [str(y) for y in yticks], fontsize=15, fontweight="heavy")
#     else:
#         # For larger models use the original approach
#         ax.set_yticks([1415, 2533], [1415, 2533], fontsize=15, fontweight="heavy")
#     ax.get_xticklabels()[0].set_weight("heavy")

#     if seq_id in [0, 1]:
#         ax.get_xticklabels()[3].set_weight("heavy")

#     ax.set_title(MODEL_TITLE_DICT[model_name], fontsize=18, fontweight="bold", y=1.015)

#     plt.setp(ax.get_xticklabels(), rotation=50, ha="right", va="center",
#          rotation_mode="anchor")
#     plt.setp(ax.get_yticklabels(), ha="left",
#          rotation_mode="anchor")

#     ax.tick_params(axis='x', which='major', pad=-4)
#     ax.tick_params(axis='y', which='major', pad=-5)
#     ax.tick_params(axis='z', which='major', pad=-1)
#     #ax.set_zlim(0,2400)

def plot_3d_feat_sub(ax, obj, seq_id, layer_id, model_name):
    num_tokens = len(obj[f"seq"])
    num_channels = obj[f"{layer_id}"].shape[2]
    inp_seq = obj[f"seq"]
    inp_seq = [x if x != "<0x0A>" else r"\n" for x in inp_seq]
    
    # Get activation data
    zdata_original = obj[f"{layer_id}"][0].abs().numpy().T
    
    # Print original activation stats
    print(f"Original activation stats: min={np.min(zdata_original):.6f}, max={np.max(zdata_original):.6f}, mean={np.mean(zdata_original):.6f}")
    
    # Create a copy for scaling
    zdata = zdata_original.copy()
    
    # Apply aggressive scaling for small models
    if "pythia" in model_name.lower() or np.max(zdata) < 10:
        # For very small models or small activations, apply more aggressive scaling
        target_max = 50  # Target maximum height
        scale_factor = target_max / np.max(zdata) if np.max(zdata) > 0 else 1
        zdata = zdata * scale_factor
        print(f"Applied scaling factor of {scale_factor:.2f} to make activations visible")
        print(f"Scaled activation stats: min={np.min(zdata):.6f}, max={np.max(zdata):.6f}, mean={np.mean(zdata):.6f}")
    
    # Create wireframe data
    xdata = np.array([np.linspace(0, num_tokens-1, num_tokens) for i in range(num_channels)])
    ydata = np.array([np.ones(num_tokens) * i for i in range(num_channels)])
    
    # Plot the wireframe
    ax.plot_wireframe(xdata, ydata, zdata, rstride=0, color="royalblue", linewidth=2.5)
    
    # Set x-ticks (tokens)
    ax.set_xticks(np.linspace(0, num_tokens-1, num_tokens), inp_seq, 
                  rotation=50, fontsize=16)
    
    # Set z-ticks based on scaled data
    max_z = np.max(zdata)
    if max_z < 100:
        z_step = max_z / 4
        z_ticks = [0, z_step, 2*z_step, max_z]
        z_labels = ["0", f"{z_step:.1f}", f"{2*z_step:.1f}", f"{max_z:.1f}"]
    else:
        z_ticks = [0, max_z/2, max_z]
        z_labels = ["0", f"{max_z/2:.0f}", f"{max_z:.0f}"]
    
    ax.set_zticks(z_ticks, z_labels, fontsize=15)
    
    # Dynamically set y-ticks based on number of channels
    if num_channels <= 10:
        yticks = list(range(num_channels))
    else:
        yticks = [0, num_channels // 4, num_channels // 2, 3 * num_channels // 4, num_channels - 1]
    
    ax.set_yticks(yticks, [str(y) for y in yticks], fontsize=15, fontweight="heavy")
    
    # Emphasize specific tokens
    ax.get_xticklabels()[0].set_weight("heavy")
    if seq_id in [0, 1]:
        ax.get_xticklabels()[3].set_weight("heavy")
    
    # Set title
    if "pythia" in model_name.lower():
        title = f"{MODEL_TITLE_DICT[model_name]} (scaled ×{scale_factor:.1f})"
    else:
        title = MODEL_TITLE_DICT[model_name]
    
    ax.set_title(title, fontsize=18, fontweight="bold", y=1.015)
    
    # Format tick labels
    plt.setp(ax.get_xticklabels(), rotation=50, ha="right", va="center", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), ha="left", rotation_mode="anchor")
    
    # Adjust tick parameters
    ax.tick_params(axis='x', which='major', pad=-4)
    ax.tick_params(axis='y', which='major', pad=-5)
    ax.tick_params(axis='z', which='major', pad=-1)
    
    # Set z-limit based on scaled data
    ax.set_zlim(0, max_z * 1.1)
    
    # Add grid for better visibility
    ax.grid(True)

# def plot_3d_feat(obj, layer_id, model_name, savedir):
#     fig = plt.figure(figsize=(14,6))
#     fig.tight_layout() # Or equivalently,  "plt.tight_layout()"
#     plt.subplots_adjust(wspace=0.13)

#     # for i in range(3):
#     ax = fig.add_subplot(1,1, 1, projection='3d')
#     plot_3d_feat_sub(ax, obj, 0, layer_id, model_name)
#     plt.savefig(os.path.join(savedir, f"{model_name}_layer_{layer_id+1}.png"), bbox_inches="tight", dpi=200)


def plot_3d_feat(obj, layer_id, model_name, savedir):
    # Create main 3D visualization
    fig = plt.figure(figsize=(14, 6))
    fig.tight_layout()
    plt.subplots_adjust(wspace=0.13)
    
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    
    # Adjust view angle for better visibility
    if "pythia" in model_name.lower():
        # For small models, use a view that better shows height differences
        ax.view_init(elev=30, azim=-60)
    else:
        ax.view_init(elev=20, azim=-70)
    
    plot_3d_feat_sub(ax, obj, 0, layer_id, model_name)
    
    # Save the 3D visualization
    plt.savefig(os.path.join(savedir, f"{model_name}_layer_{layer_id+1}.png"), 
                bbox_inches="tight", dpi=200)
    plt.close()
    
    # For small models, also create a heatmap visualization
    if "pythia" in model_name.lower():
        plot_heatmap_feat(obj, layer_id, model_name, savedir)


def plot_layer_ax_sub(ax, mean, model_name):
    colors = ["cornflowerblue", "mediumseagreen", "C4", "teal",  "dimgrey"]

    x_axis = np.arange(mean.shape[-1])+1
    for i in range(3):
        ax.plot(x_axis, mean[i], label=f"Top {i+1}", color=colors[i], 
                     linestyle="-",  marker="o", markerfacecolor='none', markersize=5)

    ax.plot(x_axis, mean[-1], label=f"Median", color=colors[-1], 
                     linestyle="-",  marker="v", markerfacecolor='none', markersize=5)

    ax.set_title(MODEL_TITLE_DICT[model_name], fontsize=18, fontweight="bold")

    num_layers = mean.shape[1]
    xtick_label = [1, num_layers//4, num_layers//2, num_layers*3//4, num_layers]
    ax.set_xticks(xtick_label, xtick_label, fontsize=16)

    ax.set_xlabel('Layers', fontsize=18, labelpad=0.8)
    ax.set_ylabel("Magnitudes", fontsize=18)
    ax.tick_params(axis='x', which='major', pad=1.0)
    ax.tick_params(axis='y', which='major', pad=0.4)
    ax.grid(axis='x', color='0.75')

def plot_layer_ax(obj, model_name, savedir):
    fig, axs = plt.subplots(nrows=1, ncols=1, figsize=(7.5, 4.5))
    fig.tight_layout() # Or equivalently,  "plt.tight_layout()"
    plt.subplots_adjust(wspace=0.13)

    mean = np.mean(obj,axis=0)
    plot_layer_ax_sub(axs, mean, model_name)
    leg = axs.legend(
        loc='center', bbox_to_anchor=(0.5, -0.25),
        ncol=4, fancybox=True, prop={'size': 14}
    )
    leg.get_frame().set_edgecolor('silver')
    leg.get_frame().set_linewidth(1.0)

    plt.savefig(os.path.join(savedir, f"{model_name}.png"), bbox_inches="tight", dpi=200)


def plot_attn_sub(ax, corr, model_name, layer_id):
    mask = np.zeros_like(corr)
    mask[np.triu_indices_from(mask, k=1)] = True
    sns.heatmap(corr, mask=mask, square=True, ax=ax,
                      cmap="YlGnBu",cbar_kws={"shrink": 1.0, "pad": 0.01, "aspect":50})

    ax.set_facecolor("whitesmoke") 
    cax = ax.figure.axes[-1]
    cax.tick_params(labelsize=18)

    ax.tick_params(axis='x', which='major')
    ax.set(xticklabels=[])
    ax.set(yticklabels=[])
    ax.tick_params(left=False, bottom=False)
    ax.set_title(f"{MODEL_TITLE_DICT[model_name]}, Layer {layer_id+1}", fontsize=24, fontweight="bold")


def plot_attn(attn_logits, model_name, layer_id, savedir):
    fig, axs = plt.subplots(nrows=1, ncols=1, figsize=(8, 4.75))
    fig.tight_layout() # Or equivalently,  "plt.tight_layout()"
    plt.subplots_adjust(wspace=0.15)

    corr = attn_logits.numpy()[0].mean(0)
    corr = corr.astype("float64")

    plot_attn_sub(axs, corr, model_name, layer_id)
    plt.savefig(os.path.join(savedir, f"{model_name}_layer{layer_id+1}.pdf"), bbox_inches="tight", dpi=200)

def plot_heatmap_feat(obj, layer_id, model_name, savedir):
    """Create a 2D heatmap visualization for small models"""
    inp_seq = obj[f"seq"]
    inp_seq = [x if x != "<0x0A>" else r"\n" for x in inp_seq]
    
    zdata = obj[f"{layer_id}"][0].abs().numpy().T
    
    # Create figure with two subplots: full heatmap and zoomed top channels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7), 
                                  gridspec_kw={'width_ratios': [1, 1]})
    
    # 1. Full heatmap showing all channels
    im1 = ax1.imshow(zdata, cmap='Blues', aspect='auto', interpolation='nearest')
    ax1.set_title(f"All Channels", fontsize=14)
    
    # Set x-axis (tokens)
    ax1.set_xticks(np.arange(len(inp_seq)))
    ax1.set_xticklabels(inp_seq, rotation=45, ha='right')
    
    # Set y-axis (channels)
    num_channels = zdata.shape[0]
    yticks = np.linspace(0, num_channels-1, min(10, num_channels), dtype=int)
    ax1.set_yticks(yticks)
    ax1.set_yticklabels([str(y) for y in yticks])
    
    ax1.set_ylabel('Channel')
    ax1.set_xlabel('Token')
    
    # 2. Zoomed heatmap showing only top channels by activation
    # Find channels with highest activation sums
    channel_sums = np.sum(zdata, axis=1)
    top_n = min(20, num_channels)  # Show top 20 channels or all if less
    top_indices = np.argsort(channel_sums)[-top_n:][::-1]  # Get indices of top channels
    
    zoomed_data = zdata[top_indices]
    
    # Calculate per-channel normalization for better visualization
    normalized_data = np.zeros_like(zoomed_data)
    for i, row in enumerate(zoomed_data):
        if np.max(row) > 0:
            normalized_data[i] = row / np.max(row)
    
    im2 = ax2.imshow(normalized_data, cmap='Blues', aspect='auto', interpolation='nearest')
    ax2.set_title(f"Top {top_n} Channels (Normalized)", fontsize=14)
    
    # Set x-axis (tokens)
    ax2.set_xticks(np.arange(len(inp_seq)))
    ax2.set_xticklabels(inp_seq, rotation=45, ha='right')
    
    # Set y-axis with original channel numbers
    ax2.set_yticks(np.arange(len(top_indices)))
    ax2.set_yticklabels([str(idx) for idx in top_indices])
    
    ax2.set_xlabel('Token')
    
    # Add colorbars
    cbar1 = fig.colorbar(im1, ax=ax1)
    cbar1.set_label('Activation magnitude')
    
    cbar2 = fig.colorbar(im2, ax=ax2)
    cbar2.set_label('Normalized activation (per channel)')
    
    # Main title
    fig.suptitle(f"{MODEL_TITLE_DICT[model_name]}, Layer {layer_id+1}", fontsize=18)
    
    # Adjust layout and save
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Make room for suptitle
    plt.savefig(os.path.join(savedir, f"{model_name}_layer_{layer_id+1}_heatmap.png"), 
                bbox_inches="tight", dpi=200)
    plt.close()