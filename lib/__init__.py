from .inference.load_model import load_llm, load_vit, load_dinov2_linear_head
from .inference.hook import setup_intervene_hook

from .utils.eval_utils import test_imagenet, setup_dinov2_model_for_eval, fix_reg_mean, eval_ppl
from .utils.load_data import get_data

from .analysis.plot_utils_llm import plot_3d_feat, plot_layer_ax, plot_attn, plot_heatmap_feat
from .analysis.plot_utils_vit import plot_3d_feat_vit, plot_layer_ax_vit
from .analysis.outlier_plot_utils import (
    plot_3d_feat_outlier,
    plot_attn_outlier,
    plot_3d_weight_outlier,
    get_enable_function,
)


def array(x):
    return x