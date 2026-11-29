from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import math
import os
from os.path import join as pjoin
import torch
import torch.nn as nn
import numpy as np

from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from . import configs
import torch.nn.functional as F
from .backbone import SwinTransformer

logger = logging.getLogger(__name__)

ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
ATTENTION_K = "MultiHeadDotProductAttention_1/key"
ATTENTION_V = "MultiHeadDotProductAttention_1/value"
ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
FC_0 = "MlpBlock_3/Dense_0"
FC_1 = "MlpBlock_3/Dense_1"
ATTENTION_NORM = "LayerNorm_0"
MLP_NORM = "LayerNorm_2"

def np2th(weights, conv=False):

    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)

def swish(x):
    return x * torch.sigmoid(x)

ACT2FN = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish": swish}

class HybridSpatialScoreMixer(nn.Module):

    def __init__(self, size, rank):
        super().__init__()
        side = int(math.sqrt(size))
        if side * side != size:
            raise ValueError("spatial score count must be a square")
        rank = int(rank)
        if not 0 < rank < size:
            raise ValueError("score mixer rank must be positive and smaller than score count")
        self.side = side
        self.global_down = nn.Linear(size, rank)
        self.global_up = nn.Linear(rank, size)
        self.global_activation = nn.GELU()
        self.depthwise = nn.Conv2d(24, 24, kernel_size=3, padding=1, groups=24)
        self.pointwise = nn.Conv2d(24, 24, kernel_size=1)
        self.local_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        batch, heads, queries, positions = x.shape
        if heads * queries != 24 or positions != self.side * self.side:
            raise ValueError("expected 8 heads, 3 queries, and fixed square score map")
        global_score = self.global_up(self.global_activation(self.global_down(x)))
        local_map = x.reshape(batch, 24, self.side, self.side)
        local_score = self.pointwise(self.depthwise(local_map))
        local_score = local_score.reshape(batch, heads, queries, positions)
        return global_score + self.local_scale * local_score

class get_mask(nn.Module):
    def __init__(self, config, feature_size) -> None:
        super(get_mask, self).__init__()
        self.feature_size = feature_size

        reduction = config.args.hybrid_score_reduction
        if self.feature_size % reduction:
            raise ValueError("score count must be divisible by hybrid_score_reduction")
        self.mlp = HybridSpatialScoreMixer(self.feature_size, self.feature_size // reduction)

        self.fuse_masks = config.fuse_masks

    def forward(self, x):

        h = x
        x = self.mlp(x)

        x = x + h

        return x

class get_class(nn.Module):
    def __init__(self, feature_size) -> None:
        super().__init__()
        self.linear = Linear(in_features = feature_size, out_features = 4)
        nn.init.normal_(self.linear.weight.data, std = 0.01)

    def forward(self, x):
        x = self.linear(x)

        return x

class Attention(nn.Module):
    def __init__(self, config, vis, hidden_size):
        super(Attention, self).__init__()

        self.vis = vis
        self.num_attention_heads = 8

        self.attention_head_size = int(hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(hidden_size, self.all_head_size)
        self.key = Linear(hidden_size, self.all_head_size)
        self.value = Linear(hidden_size, self.all_head_size)

        self.out = Linear(hidden_size, hidden_size)
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output, weights

class Mlp(nn.Module):
    def __init__(self, config, hidden_size):
        super(Mlp, self).__init__()

        self.mlp_dim = hidden_size * 4
        self.fc1 = Linear(hidden_size, self.mlp_dim)
        self.fc2 = Linear(self.mlp_dim, hidden_size)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = Dropout(config.transformer["dropout_rate"])

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class Embeddings(nn.Module):

    def __init__(self, config, img_size, in_channels=3):
        super(Embeddings, self).__init__()
        self.hybrid = False
        self.config = config
        img_size = _pair(img_size)

        if config.patches.get("grid") is not None:
            grid_size = config.patches["grid"]
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            patch_size_real = (patch_size[0] * 16, patch_size[1] * 16)
            n_patches = (img_size[0] // patch_size_real[0]) * (img_size[1] // patch_size_real[1])
            self.hybrid = True
        else:
            patch_size = _pair(config.patches["size"])
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
            self.hybrid = False

        self.hybrid_model = SwinTransformer(depths=[config.args.swin_block0, config.args.swin_block1, config.args.swin_block2, config.args.swin_block3])
        self.position_embeddings_0 = nn.Parameter(torch.zeros(1, 256, config.args.feature_size))
        self.position_embeddings_1 = nn.Parameter(torch.zeros(1, 1024, config.args.feature_size))
        self.position_embeddings_2 = nn.Parameter(torch.zeros(1, 4096, config.args.feature_size))

        self.down_0 = Conv2d(
            in_channels=1024,
            out_channels=config.args.feature_size,
            kernel_size=1,
            stride=1
        )
        self.down_1 = Conv2d(
            in_channels=512,
            out_channels=config.args.feature_size,
            kernel_size=1,
            stride=1
        )
        self.down_2 = Conv2d(
            in_channels=256,
            out_channels=config.args.feature_size,
            kernel_size=1,
            stride=1
        )
        self.dropout = Dropout(config.transformer["dropout_rate"])

    def forward(self, x):
        if self.hybrid:

            x1, x2, x3, x4 = self.hybrid_model(x)

        else:
            features = None

        feature_downsampled = [x4, x3, x2]
        feature_downsampled[0] = self.down_0(feature_downsampled[0])
        feature_downsampled[1] = self.down_1(feature_downsampled[1])
        feature_downsampled[2] = self.down_2(feature_downsampled[2])

        feature_downsampled[0] = feature_downsampled[0].flatten(2)
        feature_downsampled[1] = feature_downsampled[1].flatten(2)
        feature_downsampled[2] = feature_downsampled[2].flatten(2)

        feature_downsampled[0] = feature_downsampled[0].transpose(-1,-2) + self.position_embeddings_0
        feature_downsampled[1] = feature_downsampled[1].transpose(-1,-2) + self.position_embeddings_1
        feature_downsampled[2] = feature_downsampled[2].transpose(-1,-2) + self.position_embeddings_2

        return feature_downsampled

class Block(nn.Module):
    def __init__(self, config, vis, hidden_size):
        super(Block, self).__init__()
        self.hidden_size = hidden_size
        self.attention_norm = LayerNorm(hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(hidden_size, eps=1e-6)
        self.ffn = Mlp(config, hidden_size)
        self.attn = Attention(config, vis, hidden_size)

    def forward(self, x):
        h = x
        x = self.attention_norm(x)
        x, weights = self.attn(x)
        x = x + h

        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h
        return x, weights

class Encoder(nn.Module):
    def __init__(self, config, vis, hidden_size):
        super(Encoder, self).__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = LayerNorm(hidden_size, eps=1e-6)
        for _ in range(config.num_sa):
            layer = Block(config, vis, hidden_size)
            self.layer.append(copy.deepcopy(layer))

    def forward(self, hidden_states):
        attn_weights = []
        trans_feature = []

        for i, layer_block in enumerate(self.layer):
            hidden_states, weights = layer_block(hidden_states)

            if self.vis:
                attn_weights.append(weights)

        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights

class Transformer(nn.Module):
    def __init__(self, config, img_size, vis):
        super(Transformer, self).__init__()
        self.embeddings = Embeddings(config, img_size=img_size)

        self.encoder_0 = Encoder(config, vis, hidden_size=config.args.feature_size)
        self.encoder_1 = Encoder(config, vis, hidden_size=config.args.feature_size)
        self.encoder_2 = Encoder(config, vis, hidden_size=config.args.feature_size)

    def forward(self, input_ids):
        features = self.embeddings(input_ids)

        encoded_0, attn_weights_0 = self.encoder_0(features[0])
        encoded_1, attn_weights_1 = self.encoder_1(features[1])
        encoded_2, attn_weights_2 = self.encoder_2(features[2])
        encoded = [encoded_0, encoded_1, encoded_2]
        attn_weights = [attn_weights_0, attn_weights_1, attn_weights_2]

        return encoded, attn_weights

class Conv2dReLU(nn.Sequential):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            padding=0,
            stride=1,
            use_batchnorm=True,
    ):
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=not (use_batchnorm),
        )
        relu = nn.ReLU(inplace=True)

        bn = nn.BatchNorm2d(out_channels)

        super(Conv2dReLU, self).__init__(conv, bn, relu)

class SelfAttention(nn.Module):
    def __init__(self, config, channel_size = 256, num_attention_heads = 8):
        super(SelfAttention, self).__init__()
        end_size = channel_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(end_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(end_size, self.all_head_size)
        self.key = Linear(end_size, self.all_head_size)
        self.value = Linear(end_size, self.all_head_size)

        self.out = Linear(end_size, end_size)
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)

        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output

class Intra_Scale_Cross_Attention(nn.Module):
    def __init__(self, config, channel_size = 256, num_attention_heads = 8):
        super().__init__()
        end_size = channel_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(end_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(end_size, self.all_head_size)
        self.key = Linear(end_size, self.all_head_size)
        self.value = Linear(end_size, self.all_head_size)

        self.out = Linear(end_size, end_size)
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])

        self.inhe_rate = config.inhe_rate
        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, Class_Query, hidden_states, mask = None):
        mixed_query_layer = self.query(Class_Query)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        if mask is not None:
            if self.inhe_rate != 0:
                attention_scores = ((1 - self.inhe_rate) * attention_scores + self.inhe_rate * mask)
        save_attention = attention_scores.clone()
        attention_scores = attention_scores / math.sqrt(self.all_head_size)
        attention_probs = self.softmax(attention_scores)

        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)

        return attention_output, save_attention

class Inter_Scale_Cross_Attention(nn.Module):
    def __init__(self, config, channel_size = 24, num_attention_heads = 3):
        super().__init__()
        end_size = channel_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(end_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(end_size, self.all_head_size)
        self.key = Linear(end_size, self.all_head_size)
        self.value = Linear(end_size, self.all_head_size)

        self.out = Linear(end_size, end_size)
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, Query, Key, Value, mask = None):
        mixed_query_layer = self.query(Query)
        mixed_key_layer = self.key(Key)
        mixed_value_layer = self.value(Value)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)

        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)

        return attention_output

class Inter_Scale_fuse_block(nn.Module):
    def __init__(self, config, mask_size, channel_size=24, num_attention_heads=3):
        super().__init__()
        self.mask_size = mask_size
        self.Inter_Sacle_Cross_Attention = Inter_Scale_Cross_Attention(config = config, channel_size=channel_size, num_attention_heads=num_attention_heads)
        self.sa = SelfAttention(config=config, channel_size=channel_size, num_attention_heads=num_attention_heads)
        self.mlp = Mlp(config=config, hidden_size=channel_size)
        self.conv = Conv2d(in_channels=24,
                            out_channels=24,
                            kernel_size=config.args.fuse_kernel_size,
                            stride=1,
                            groups=config.args.fuse_groups,
                            padding = int((config.args.fuse_kernel_size-1)/2)
                            )

        self.config = config
        self.SA_Layer_Norm = LayerNorm(channel_size, eps=1e-6)
        self.ISCA_Layer_Norm = LayerNorm(channel_size, eps=1e-6)
        self.Mlp_Layer_Norm = LayerNorm(channel_size, eps=1e-6)

    def forward(self, mask_low, mask_high):
        num_heads = mask_low.size(dim = 1)
        num_querys = mask_low.size(dim = 2)
        wh = int(math.sqrt(self.mask_size))

        mask_low = mask_low.view((mask_low.size(dim = 0), num_heads*num_querys, wh* wh))
        conv_input = mask_low.view((mask_low.size(dim = 0), num_heads*num_querys, wh, wh))
        conv_out = self.conv(conv_input)
        conv_out = conv_out.view((mask_low.size(dim = 0), num_heads*num_querys, wh* wh))

        mask_high = mask_high.view((mask_high.size(dim = 0), num_heads*num_querys, wh* wh))

        mask_low = mask_low.transpose(-1, -2)
        mask_high = mask_high.transpose(-1, -2)

        ISCA_out = self.Inter_Sacle_Cross_Attention(mask_high, mask_low, mask_low)
        ISCA_out = self.ISCA_Layer_Norm(ISCA_out)
        ISCA_out = ISCA_out + mask_high

        if self.config.args.defuse_sa:
            sa_output = ISCA_out
        else:
            sa_output = self.sa(ISCA_out)
            sa_output = self.SA_Layer_Norm(sa_output)
            sa_output = ISCA_out+sa_output

        if self.config.args.defuse_mlp:
            out_mask = sa_output
        else:
            mlp_out = self.mlp(ISCA_out)
            mlp_out = self.Mlp_Layer_Norm(mlp_out)
            out_mask = mlp_out + sa_output

        out_mask = out_mask.transpose(-1, -2)
        out_mask = out_mask + conv_out
        out_mask = out_mask.view((mask_high.size(dim = 0), num_heads, num_querys, wh* wh))
        return out_mask

class ATMA_Attention(nn.Module):
    def __init__(self, config, n_patches, input_channels,) -> None:
        super().__init__()
        self.Self_Attention = SelfAttention(config,channel_size=input_channels)
        self.get_mask = get_mask(config, n_patches)
        self.Intra_Scale_Cross_Attention = Intra_Scale_Cross_Attention(config, channel_size=input_channels)
        self.Mlp = Mlp(config, hidden_size=input_channels)

        self.SA_Layer_Norm = LayerNorm(input_channels, eps=1e-6)
        self.CA_Layer_Norm = LayerNorm(input_channels, eps=1e-6)
        self.Mlp_Layer_Norm = LayerNorm(input_channels, eps=1e-6)

    def forward(self, Feature, Class_Query, mask = None):
        CA_Output, attention_probs = self.Intra_Scale_Cross_Attention(Class_Query, Feature, mask)
        CA_Output = self.CA_Layer_Norm(Class_Query + CA_Output)

        SA_Output = self.Self_Attention(CA_Output)
        SA_Output = self.SA_Layer_Norm(CA_Output + SA_Output)

        attention_mask = self.get_mask(attention_probs)

        MLP_Output = self.Mlp(SA_Output)
        MLP_Output = self.Mlp_Layer_Norm(SA_Output + MLP_Output)
        Output_Query =  MLP_Output

        return Output_Query, attention_mask

class Decoder_Block(nn.Module):
    def __init__(self, config, n_patches, input_channels, ) -> None:
        super().__init__()
        self.layer = nn.ModuleList()
        self.num_decoder_layers = config.num_decoder_layers
        for _ in range(self.num_decoder_layers):
            layer = ATMA_Attention(config, n_patches, input_channels,)
            self.layer.append(copy.deepcopy(layer))

    def forward(self, input_features, class_query, object_mask=None, last_output=False):
        query, attention_mask = class_query, object_mask
        for layer_block in self.layer:
            query, attention_mask = layer_block(input_features, query, attention_mask)
        return query, attention_mask

class up2(nn.Module):
    def __init__(self):
        super().__init__()
        self.trans_conv = nn.ConvTranspose2d(
            in_channels = 24,
            out_channels = 24,
            kernel_size = 2,
            stride = 2,
            groups = 3,
            bias = True
        )

    def forward(self, x):
        num_heads = x.size(dim = 1)
        num_querys = x.size(dim = 2)
        wh = int(math.sqrt(x.size(dim = 3)))
        x = x.view((x.size(dim = 0), num_heads, num_querys, wh, wh))
        x = x.view((x.size(dim = 0), num_heads * num_querys, wh, wh))
        x = self.trans_conv(x)
        x = x.view((x.size(dim = 0), num_heads, num_querys, wh*2, wh*2))
        x = x.view((x.size(dim = 0), num_heads, num_querys, wh*2*wh*2))
        return x

class VisionTransformer(nn.Module):
    def __init__(self, config, img_size, num_classes, zero_head=False, vis=False):
        super(VisionTransformer, self).__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.classifier = config.classifier
        self.transformer = Transformer(config, img_size, vis)
        self.Decoder_Block_0 = Decoder_Block(config, n_patches=256, input_channels=config.args.feature_size)
        self.Decoder_Block_1 = Decoder_Block(config, n_patches=1024, input_channels=config.args.feature_size)
        self.Decoder_Block_2 = Decoder_Block(config, n_patches=4096, input_channels=config.args.feature_size)
        self.class_embed = get_class(config.args.feature_size)
        self.config = config

        f_size = int(config.args.feature_size)
        self.class_query_init = nn.Parameter(torch.zeros(1, 3, f_size))
        torch.nn.init.normal_(self.class_query_init)

        self.up2 = nn.ModuleList()
        for _ in range(3):
            up = up2()
            self.up2.append(copy.deepcopy(up))

        if self.config.fuse_masks:
            self.fuse_1024 = Inter_Scale_fuse_block(config=config, mask_size=1024)
            self.fuse_4096 = Inter_Scale_fuse_block(config=config, mask_size=4096)

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)

        x, attn_weights = self.transformer(x)
        Querys = []
        Masks = []
        Masks_size = []
        attention_masks = []

        Query, attention_mask= self.Decoder_Block_0(x[0], self.class_query_init)
        attention_mask = self.up2[0](attention_mask)
        attention_masks.append(attention_mask)
        Mask = self.to_masks(attention_mask)
        Querys.append(Query)
        Masks.append(Mask)
        Masks_size.append(Mask.size()[-2:])
        Query, attention_mask = self.Decoder_Block_1(x[1], Query, attention_mask)
        if self.config.fuse_masks:
            attention_mask = self.fuse_1024(attention_masks[0],attention_mask)
        attention_mask = self.up2[1](attention_mask)
        attention_masks.append(attention_mask)
        Mask = self.to_masks(attention_mask)
        Querys.append(Query)
        Masks.append(Mask)
        Masks_size.append(Mask.size()[-2:])
        Query, attention_mask = self.Decoder_Block_2(x[2], Query, attention_mask, last_output = True)
        if self.config.fuse_masks:
            attention_mask = self.fuse_4096(attention_masks[1],attention_mask)
        attention_mask = self.up2[2](attention_mask)
        attention_masks.append(attention_mask)

        Mask = self.to_masks(attention_mask)
        Querys.append(Query)
        Masks.append(Mask)
        Masks_size.append(Mask.size()[-2:])

        Querys = torch.stack(Querys, dim = 0)
        Querys = self.class_embed(Querys)
        out = {"pred_logits": Querys[-1]}

        outputs_seg_masks = []

        size = 512

        for i_attn, attn in enumerate(Masks):
            if True:

                outputs_seg_masks.append(F.interpolate(attn, size=size, mode='bilinear', align_corners=False))
            else:
                outputs_seg_masks.append(outputs_seg_masks[i_attn - 1] +
                                         F.interpolate(attn, size=size, mode='bilinear', align_corners=False))

        out["pred_masks"] = outputs_seg_masks[-1]

        out["pred"] = self.semantic_inference(out["pred_logits"], out["pred_masks"])
        if self.training:
            outputs_seg_masks = torch.stack(outputs_seg_masks, dim=0)
            if self.config.args.use_aux_loss:
                out["aux_outputs"] = self._set_aux_loss(
                    Querys, outputs_seg_masks
                )
        else:
            return out["pred"]
        return out

    def semantic_inference(self, mask_cls, mask_pred):
        mask_cls = F.softmax(mask_cls, dim=-1)[..., :-1]
        mask_pred = mask_pred.sigmoid()
        semseg = torch.einsum("bqc,bqhw->bchw", mask_cls, mask_pred)
        return semseg

    def _set_aux_loss(self, outputs_class, outputs_seg_masks):

        return [
            {"pred_logits": a, "pred_masks": b}
            for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])
        ]

    def to_masks(self, mask):
        wh = int(math.sqrt(mask.size(dim = -1)))
        mask = mask.sum(axis = 1)
        mask = mask/8
        mask = mask.view((mask.size(dim = 0), mask.size(dim = 1), wh, wh))
        return mask

CONFIGS = {
    'ViT-B_16': configs.get_b16_config(),
    'ViT-B_32': configs.get_b32_config(),
    'ViT-L_16': configs.get_l16_config(),
    'ViT-L_32': configs.get_l32_config(),
    'ViT-H_14': configs.get_h14_config(),
    'R50-ViT-B_16': configs.get_r50_b16_config(),
    'R50-ViT-L_16': configs.get_r50_l16_config(),
    'testing': configs.get_testing(),
}
