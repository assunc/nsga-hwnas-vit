import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.onnx
from timm.layers import DropPath


OPS = {
    'none': lambda C, stride, affine: Zero(stride),
    'avg_pool_3x3': lambda C, stride, affine: nn.AvgPool2d(3, stride=stride, padding=1, count_include_pad=False),
    'max_pool_3x3': lambda C, stride, affine: nn.MaxPool2d(3, stride=stride, padding=1),
    'skip_connect': lambda C, stride, affine: Identity() if stride == 1 else FactorizedReduce(C, C, affine=affine),
    'sep_conv_3x3': lambda C, stride, affine: SepConv(C, C, 3, stride, 1, affine=affine),
    'sep_conv_5x5': lambda C, stride, affine: SepConv(C, C, 5, stride, 2, affine=affine),
    'sep_conv_7x7': lambda C, stride, affine: SepConv(C, C, 7, stride, 3, affine=affine),
    'dil_conv_3x3': lambda C, stride, affine: DilConv(C, C, 3, stride, 2, 2, affine=affine),
    'dil_conv_5x5': lambda C, stride, affine: DilConv(C, C, 5, stride, 4, 2, affine=affine),
    'conv_7x1_1x7': lambda C, stride, affine: nn.Sequential(
        nn.ReLU(inplace=False),
        nn.Conv2d(C, C, (1, 7), stride=(1, stride), padding=(0, 3), bias=False),
        nn.Conv2d(C, C, (7, 1), stride=(stride, 1), padding=(3, 0), bias=False),
        nn.BatchNorm2d(C, affine=affine)
    ),
    'vanilla_vit'       : lambda C, stride, affine: VanillaViTOp(
                            C_in=C, C_out=C, kernel_size=1, stride=stride, affine=affine, num_heads=4),
    'ffn_block_4x'      : lambda C, stride, affine: FFNOp(
                            C_in=C, C_out=C, stride=stride, affine=affine, expansion_ratio=4.0),
    'ffn_block_2x'      : lambda C, stride, affine: FFNOp(
                            C_in=C, C_out=C, stride=stride, affine=affine, expansion_ratio=2.0),
    'pool_mixer_3x3'    : lambda C, stride, affine: PoolMixerOp(
                            C_in=C, C_out=C, kernel_size=3, stride=stride, affine=affine),
    'l1_attention'      : lambda C, stride, affine: SimAOp(
                            C_in=C, C_out=C, kernel_size=1, stride=stride, affine=affine),
    'linear_sra'        : lambda C, stride, affine: LinearSRAOp(
                            C_in=C, C_out=C, kernel_size=1, stride=stride, affine=affine, pool_size=7),
    'hydra_attn'        : lambda C, stride, affine: HydraAttentionOp(
                            C_in=C, C_out=C, kernel_size=1, stride=stride, affine=affine),
    'eff_relu_attn'     : lambda C, stride, affine: EfficientReLUAttentionOp(
                            C_in=C, C_out=C, kernel_size=1, stride=stride, affine=affine),
}


class FFNOp(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=1, stride=1, affine=True, expansion_ratio=4.0):
        super(FFNOp, self).__init__()

        # Standard NAS alignment projection for dimensional matching
        if stride > 1 or C_in != C_out:
            self.preprocess = nn.Sequential(
                nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(C_out, affine=affine)
            )
        else:
            self.preprocess = nn.Identity()

        hidden_dim = int(C_out * expansion_ratio)

        # Transformer FFN implemented via 1x1 convolutions for spatial tensor compatibility
        self.net = nn.Sequential(
            nn.Conv2d(C_out, hidden_dim, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_dim, C_out, kernel_size=1, bias=False),
        )

    def forward(self, x):
        x = self.preprocess(x)
        # Residual connection standard to FFN blocks
        return x + self.net(x)


class VanillaViTOp(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=1, stride=1, affine=True, num_heads=4):
        super(VanillaViTOp, self).__init__()

        if stride > 1 or C_in != C_out:
            self.preprocess = nn.Sequential(
                nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(C_out, affine=affine)
            )
        else:
            self.preprocess = nn.Identity()

        self.C_out = C_out
        self.num_heads = num_heads
        self.head_dim = C_out // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(C_out)

        self.q_proj = nn.Conv2d(C_out, C_out, 1, bias=False)
        self.k_proj = nn.Conv2d(C_out, C_out, 1, bias=False)
        self.v_proj = nn.Conv2d(C_out, C_out, 1, bias=False)

        self.proj = nn.Conv2d(C_out, C_out, 1)

    def forward(self, x):
        x = self.preprocess(x)
        B, C, H, W = x.shape

        if torch.onnx.is_in_onnx_export():
            B, C, H, W = int(B), int(C), int(H), int(W)

        N = H * W

        # 1. Sequence prep and LayerNorm
        x_seq = x.view(B, C, N).transpose(1, 2)
        shortcut = x
        x_seq = self.norm1(x_seq)

        # 2. Convert back to spatial format using .reshape()
        x_norm_spatial = x_seq.transpose(1, 2).reshape(B, C, H, W)

        # 3. Apply projections as Convolutions instead of Linears, using .reshape()
        q = self.q_proj(x_norm_spatial).flatten(2).transpose(1, 2).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_norm_spatial).flatten(2).transpose(1, 2).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_norm_spatial).flatten(2).transpose(1, 2).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 4. Attention mechanism
        if torch.onnx.is_in_onnx_export():
            # ONNX hardware-estimation route: Unroll for 2D MatMuls
            q_3d = q.contiguous().view(B * self.num_heads, N, self.head_dim)
            k_3d = k.contiguous().view(B * self.num_heads, N, self.head_dim)
            v_3d = v.contiguous().view(B * self.num_heads, N, self.head_dim)

            q_list = torch.unbind(q_3d, dim=0)
            k_list = torch.unbind(k_3d, dim=0)
            v_list = torch.unbind(v_3d, dim=0)

            out_3d_list = []
            for q_i, k_i, v_i in zip(q_list, k_list, v_list):
                attn_i = (q_i * self.scale) @ k_i.transpose(0, 1)
                attn_i = attn_i.softmax(dim=-1)
                out_i = attn_i @ v_i
                out_3d_list.append(out_i)

            x_attn_3d = torch.stack(out_3d_list, dim=0)
            x_attn = x_attn_3d.view(B, self.num_heads, N, self.head_dim)

        else:
            # PYTORCH TRAINING ROUTE: Use native Memory-Efficient FlashAttention
            x_attn = F.scaled_dot_product_attention(q, k, v)

        # 5. Output projection
        # Convert back to spatial for final Conv2d projection
        x_attn_spatial = x_attn.transpose(1, 2).reshape(B, C, H, W)
        out = shortcut + self.proj(x_attn_spatial)

        return out


class PoolMixerOp(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=3, stride=1, affine=True):
        super(PoolMixerOp, self).__init__()
        self.stride = stride

        if stride > 1 or C_in != C_out:
            self.preprocess = nn.Sequential(
                nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(C_out, affine=affine)
            )
        else:
            self.preprocess = nn.Identity()

        self.norm = nn.GroupNorm(1, C_out) if affine else nn.Identity()
        self.pooling = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.preprocess(x)
        out = self.pooling(self.norm(x)) - x
        return out


class SimAOp(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=1, stride=1, affine=True):
        super(SimAOp, self).__init__()

        if stride > 1 or C_in != C_out:
            self.preprocess = nn.Sequential(
                nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(C_out, affine=affine)
            )
        else:
            self.preprocess = nn.Identity()

        self.C_out = C_out

        self.q_conv = nn.Conv2d(C_out, C_out, kernel_size=1, bias=False)
        self.k_conv = nn.Conv2d(C_out, C_out, kernel_size=1, bias=False)
        self.v_conv = nn.Conv2d(C_out, C_out, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(C_out, C_out, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.preprocess(x)
        B, C, H, W = x.shape

        if torch.onnx.is_in_onnx_export():
            B, C, H, W = int(B), int(C), int(H), int(W)

        N = H * W
        q = self.q_conv(x).reshape(B, C, N)
        k = self.k_conv(x).reshape(B, C, N)
        v = self.v_conv(x).reshape(B, C, N)

        q = F.normalize(q, p=1.0, dim=-1, eps=1e-7)
        k = F.normalize(k, p=1.0, dim=-1, eps=1e-7)

        if torch.onnx.is_in_onnx_export():
            # ZIGZAG FIX: unbind guarantees clean `Split` nodes
            q_list = torch.unbind(q, dim=0)
            k_list = torch.unbind(k, dim=0)
            v_list = torch.unbind(v, dim=0)

            out_list = []
            for q_i, k_i, v_i in zip(q_list, k_list, v_list):
                if N > self.C_out:
                    context_i = k_i @ v_i.transpose(0, 1)  # (C, C)
                    out_i = context_i @ q_i  # (C, N)
                else:
                    attn_i = q_i.transpose(0, 1) @ k_i  # (N, N)
                    out_i = v_i @ attn_i  # (C, N)
                out_list.append(out_i)
            out = torch.stack(out_list, dim=0)
        else:
            if N > self.C_out:
                context = torch.bmm(k, v.transpose(-2, -1))
                out = torch.bmm(context, q)
            else:
                attn = torch.bmm(q.transpose(-2, -1), k)
                out = torch.bmm(v, attn)

        out = out.reshape(B, self.C_out, H, W)
        return self.proj(out)


class LinearSRAOp(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=1, stride=1, affine=True, pool_size=7):
        super(LinearSRAOp, self).__init__()

        if stride > 1 or C_in != C_out:
            self.preprocess = nn.Sequential(
                nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(C_out, affine=affine)
            )
        else:
            self.preprocess = nn.Identity()

        self.C_out = C_out
        self.pool_size = pool_size

        self.q_proj = nn.Conv2d(C_out, C_out, 1, bias=False)
        self.k_proj = nn.Conv2d(C_out, C_out, 1, bias=False)
        self.v_proj = nn.Conv2d(C_out, C_out, 1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((self.pool_size, self.pool_size))
        self.out_proj = nn.Conv2d(C_out, C_out, 1, bias=False)

    def forward(self, x):
        x = self.preprocess(x)
        B, C, H, W = x.shape

        if torch.onnx.is_in_onnx_export():
            B, C, H, W = int(B), int(C), int(H), int(W)

        N = H * W
        q = self.q_proj(x).reshape(B, C, N).transpose(1, 2)  # (B, N, C)

        if torch.onnx.is_in_onnx_export():
            stride_h = max(1, H // self.pool_size)
            x_reduced = F.avg_pool2d(x, kernel_size=stride_h, stride=stride_h)

            P_sq = int(x_reduced.size(2)) * int(x_reduced.size(3))
        else:
            x_reduced = self.pool(x)
            P_sq = self.pool_size ** 2

        k = self.k_proj(x_reduced).reshape(B, C, P_sq).transpose(1, 2).contiguous()
        v = self.v_proj(x_reduced).reshape(B, C, P_sq).transpose(1, 2).contiguous()

        scale = C ** -0.5

        if torch.onnx.is_in_onnx_export():
            # ZIGZAG FIX: unbind guarantees clean `Split` nodes
            q_list = torch.unbind(q, dim=0)
            k_list = torch.unbind(k, dim=0)
            v_list = torch.unbind(v, dim=0)

            out_list = []
            for q_i, k_i, v_i in zip(q_list, k_list, v_list):
                attn_i = (q_i * scale) @ k_i.transpose(0, 1)
                attn_i = attn_i.softmax(dim=-1)
                out_i = attn_i @ v_i
                out_list.append(out_i)

            out = torch.stack(out_list, dim=0)
        else:
            attn = (q @ k.transpose(-2, -1)) * scale
            attn = attn.softmax(dim=-1)
            out = (attn @ v)

        out = out.transpose(1, 2).reshape(B, C, H, W)
        return self.out_proj(out)


class HydraAttentionOp(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=1, stride=1, affine=True):
        super(HydraAttentionOp, self).__init__()

        if stride > 1 or C_in != C_out:
            self.preprocess = nn.Sequential(
                nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(C_out, affine=affine)
            )
        else:
            self.preprocess = nn.Identity()

        self.C_out = C_out

        # ZIGZAG FIX: Decoupled Q, K, V projections
        self.q_conv = nn.Conv2d(C_out, C_out, 1, bias=False)
        self.k_conv = nn.Conv2d(C_out, C_out, 1, bias=False)
        self.v_conv = nn.Conv2d(C_out, C_out, 1, bias=False)

        self.proj = nn.Conv2d(C_out, C_out, 1, bias=False)

    def forward(self, x):
        x = self.preprocess(x)
        B, C, H, W = x.shape

        # ZIGZAG FIX: Enforce Static Graph Tracing
        if torch.onnx.is_in_onnx_export():
            B, C, H, W = int(B), int(C), int(H), int(W)

        N = H * W

        # Generate Q, K, V tensors (B, C, N)
        q = self.q_conv(x).reshape(B, C, N)
        k = self.k_conv(x).reshape(B, C, N)
        v = self.v_conv(x).reshape(B, C, N)

        # L2 normalization
        q = F.normalize(q, p=2.0, dim=-1, eps=1e-7)
        k = F.normalize(k, p=2.0, dim=-1, eps=1e-7)

        # Hydra calculation (Element-wise multiplication and sum, natively supported by Zigzag)
        kv = (k * v).sum(dim=-1, keepdim=True)
        out = q * kv

        out = out.reshape(B, C, H, W)
        return self.proj(out)


class EfficientReLUAttentionOp(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=1, stride=1, affine=True):
        super(EfficientReLUAttentionOp, self).__init__()

        if stride > 1 or C_in != C_out:
            self.preprocess = nn.Sequential(
                nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(C_out, affine=affine)
            )
        else:
            self.preprocess = nn.Identity()

        self.C_out = C_out

        self.q_conv = nn.Conv2d(C_out, C_out, 1, bias=False)
        self.k_conv = nn.Conv2d(C_out, C_out, 1, bias=False)
        self.v_conv = nn.Conv2d(C_out, C_out, 1, bias=False)

        self.local_conv = nn.Conv2d(C_out, C_out, 3, padding=1, groups=C_out, bias=False)
        self.proj = nn.Conv2d(C_out, C_out, 1, bias=False)

    def forward(self, x):
        x = self.preprocess(x)
        B, C, H, W = x.shape

        if torch.onnx.is_in_onnx_export():
            B, C, H, W = int(B), int(C), int(H), int(W)

        N = H * W

        q = self.q_conv(x).reshape(B, C, N)
        k = self.k_conv(x).reshape(B, C, N)
        v = self.v_conv(x).reshape(B, C, N)

        v = self.local_conv(v.reshape(B, C, H, W)).reshape(B, C, N)

        q = F.relu(q)
        k = F.relu(k)

        scale = 1.0 / N

        if torch.onnx.is_in_onnx_export():
            # ZIGZAG FIX: unbind guarantees clean `Split` nodes
            q_list = torch.unbind(q, dim=0)
            k_list = torch.unbind(k, dim=0)
            v_list = torch.unbind(v, dim=0)

            out_list = []
            for q_i, k_i, v_i in zip(q_list, k_list, v_list):
                k_v_i = k_i @ v_i.transpose(0, 1)  # (C, C)
                k_v_i = k_v_i * scale
                out_i = k_v_i @ q_i  # (C, N)
                out_list.append(out_i)

            out = torch.stack(out_list, dim=0)
        else:
            k_v = torch.bmm(k, v.transpose(-2, -1))
            k_v = k_v * scale
            out = torch.bmm(k_v, q)

        out = out.reshape(B, C, H, W)
        return self.proj(out)

class ReLUConvBN(nn.Module):

    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(ReLUConvBN, self).__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_out, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(C_out, affine=affine)
        )

    def forward(self, x):
        return self.op(x)


class DilConv(nn.Module):

    def __init__(self, C_in, C_out, kernel_size, stride, padding, dilation, affine=True):
        super(DilConv, self).__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
                      groups=C_in, bias=False),
            nn.Conv2d(C_in, C_out, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(C_out, affine=affine),
        )

    def forward(self, x):
        return self.op(x)


class SepConv(nn.Module):

    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(SepConv, self).__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding, groups=C_in, bias=False),
            nn.Conv2d(C_in, C_in, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(C_in, affine=affine),
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=1, padding=padding, groups=C_in, bias=False),
            nn.Conv2d(C_in, C_out, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(C_out, affine=affine),
        )

    def forward(self, x):
        return self.op(x)


class Identity(nn.Module):

    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class Zero(nn.Module):

    def __init__(self, stride):
        super(Zero, self).__init__()
        self.stride = stride

    def forward(self, x):
        if self.stride == 1:
            return x.mul(0.)
        return x[:, :, ::self.stride, ::self.stride].mul(0.)


class FactorizedReduce(nn.Module):

    def __init__(self, C_in, C_out, affine=True):
        super(FactorizedReduce, self).__init__()
        assert C_out % 2 == 0
        self.relu = nn.ReLU(inplace=False)
        self.conv_1 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, padding=0, bias=False)
        self.conv_2 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(C_out, affine=affine)

    def forward(self, x):
        x = self.relu(x)
        out = torch.cat([self.conv_1(x), self.conv_2(x[:, :, 1:, 1:])], dim=1)
        out = self.bn(out)
        return out


class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

