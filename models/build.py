import copy
from types import SimpleNamespace

from .srtrans import CONFIGS, VisionTransformer


MODEL_SETTINGS = {
    "image_size": 512,
    "num_classes": 3,
    "feature_size": 256,
    "encoder_depths": [4, 10, 10, 2],
    "decoder_blocks_per_stage": 3,
    "skip_self_attention_layers": 3,
    "score_relay_alpha": 0.5,
    "hybrid_score_reduction": 8,
    "hybrid_score_ranks_coarse_to_fine": [32, 128, 512],
    "score_attention_scale_dimension": 256,
    "hsrb_normalization": "post_residual",
    "focal_loss_coefficient": 2.0,
    "implementation_revision": "paper_aligned_v1",
}


def loss_config():
    return SimpleNamespace(ce_mask_loss=False, focal_alpha=0.45, focal_gamma=2.0)


def build_srtrans():
    args = SimpleNamespace(
        feature_size=256, hybrid_score_reduction=8,
        swin_block0=4, swin_block1=10, swin_block2=10, swin_block3=2,
        fuse_kernel_size=1, fuse_groups=1,
        defuse_sa=False, defuse_mlp=True, use_aux_loss=False,
    )
    config = copy.deepcopy(CONFIGS["R50-ViT-B_16"])
    config.n_classes = 3
    config.n_skip = 3
    config.patches.grid = (32, 32)
    config.num_sa = 3
    config.inhe_rate = 0.5
    config.num_decoder_layers = 3
    config.fuse_masks = True
    config.args = args
    return VisionTransformer(config, img_size=512, num_classes=3)
