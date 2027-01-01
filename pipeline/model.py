"""
DIPCYT-X40s — Model
====================
- TPHYOLOv5PlusPlus  (Focus stem → PartialConv → CSPDarknet → SPPF → C3TR), strides 8/16/32
- FPCBAM             (Fourier Positional Convolutional Block Attention Module)
- PANet              (Path Aggregation Network with Swin Transformer blocks), strides 8/16/32/64
- TransformerPolygonHead  (encoder + decoder, anchor-conditioned polygon regression)
- FullModel          (backbone → PANet → 4 heads on D1-D4)
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm with fixed statistics and affine terms (keeps pretrained YOLOv5 features
    intact and independent of the per-GPU batch size)."""
    def __init__(self, num_features: int, eps: float = 1e-3):
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * (self.running_var + self.eps).rsqrt()
        shift = self.bias - self.running_mean * scale
        return x * scale.view(1, -1, 1, 1).to(x.dtype) + shift.view(1, -1, 1, 1).to(x.dtype)


def _make_norm(channels: int, frozen_bn: bool) -> nn.Module:
    if frozen_bn:
        return FrozenBatchNorm2d(channels)
    num_groups = min(32, channels) if channels % min(32, channels) == 0 else 1
    return nn.GroupNorm(num_groups, channels)


class StdConvBlock(nn.Module):
    """Conv2d + norm (GroupNorm, or frozen BatchNorm in a pretrained backbone) + SiLU."""
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, p: int = 1,
                 frozen_bn: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, bias=False)
        self.norm = _make_norm(out_c, frozen_bn)
        self.act  = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class PartialConv2d(nn.Module):
    """Partial convolution (paper Eq. 1): W^T(X*M) * sum(1)/sum(M), zero where sum(M)=0.
    Mask defaults to all-ones (no occlusion), which only re-weights the image border."""
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, p: int = 1,
                 frozen_bn: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, bias=False)
        self.register_buffer("mask_kernel", torch.ones(1, 1, k, k), persistent=False)
        self.stride, self.padding, self.window = s, p, float(k * k)
        self.norm = _make_norm(out_c, frozen_bn)
        self.act  = nn.SiLU()

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = x.new_ones(x.shape[0], 1, *x.shape[-2:])
        else:
            mask = mask.amax(dim=1, keepdim=True).to(x.dtype)
        with torch.no_grad():
            valid = F.conv2d(mask.float(), self.mask_kernel, stride=self.stride,
                             padding=self.padding)
            ratio = (self.window / valid.clamp(min=1.0)) * (valid > 0)
        out = self.conv(x * mask)
        return self.act(self.norm(out * ratio.to(out.dtype)))


class PConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, p: int = 1,
                 frozen_bn: bool = False):
        super().__init__()
        self.pconv = PartialConv2d(in_c, out_c, k, s, p, frozen_bn=frozen_bn)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.pconv(x, mask)


class Focus(nn.Module):
    """Space-to-depth followed by a 3×3 conv. Together this is mathematically the same
    operator as YOLOv5's 6×6 stride-2 stem, so the pretrained stem weights load exactly."""
    def __init__(self, in_c: int, out_c: int, frozen_bn: bool = False):
        super().__init__()
        self.conv = StdConvBlock(in_c * 4, out_c, k=3, s=1, p=1, frozen_bn=frozen_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([
            x[..., 0::2, 0::2],
            x[..., 1::2, 0::2],
            x[..., 0::2, 1::2],
            x[..., 1::2, 1::2],
        ], dim=1)
        return self.conv(x)


class Bottleneck(nn.Module):
    """Bottleneck with residual skip connection (matches YOLOv5)."""
    def __init__(self, channels: int, frozen_bn: bool = False):
        super().__init__()
        self.cv1 = StdConvBlock(channels, channels, k=1, s=1, p=0, frozen_bn=frozen_bn)
        self.cv2 = StdConvBlock(channels, channels, k=3, s=1, p=1, frozen_bn=frozen_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.cv2(self.cv1(x))


class C3Block(nn.Module):
    """CSP Bottleneck with 3 convolutions."""
    def __init__(self, in_c: int, out_c: int, num_blocks: int = 1, frozen_bn: bool = False):
        super().__init__()
        mid         = out_c // 2
        self.cv1    = StdConvBlock(in_c,    mid,   k=1, s=1, p=0, frozen_bn=frozen_bn)
        self.cv2    = StdConvBlock(in_c,    mid,   k=1, s=1, p=0, frozen_bn=frozen_bn)
        self.cv3    = StdConvBlock(mid * 2, out_c, k=1, s=1, p=0, frozen_bn=frozen_bn)
        self.blocks = nn.Sequential(*[Bottleneck(mid, frozen_bn) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.blocks(self.cv1(x))
        y2 = self.cv2(x)
        return self.cv3(torch.cat([y1, y2], dim=1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling — Fast."""
    def __init__(self, in_c: int, out_c: int, k: int = 5, frozen_bn: bool = False):
        super().__init__()
        mid       = in_c // 2
        self.cv1  = StdConvBlock(in_c,    mid,   k=1, s=1, p=0, frozen_bn=frozen_bn)
        self.cv2  = StdConvBlock(mid * 4, out_c, k=1, s=1, p=0, frozen_bn=frozen_bn)
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x  = self.cv1(x)
        p1 = self.pool(x)
        p2 = self.pool(p1)
        p3 = self.pool(p2)
        return self.cv2(torch.cat([x, p1, p2, p3], dim=1))


class TransformerEncoderBlock(nn.Module):
    """Pre-norm transformer encoder block used inside C3TR."""
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, num_heads, dropout=0.0, batch_first=True)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n           = self.norm1(x)
        attn_out, _ = self.attn(n, n, n, need_weights=False)
        x           = x + attn_out
        x           = x + self.ff(self.norm2(x))
        return x


class C3TR(nn.Module):
    """CSP Bottleneck with Transformer encoder layers, added as a zero-initialised residual
    so that the pretrained backbone features are unchanged at the start of training."""
    def __init__(self, in_c: int, out_c: int, num_heads: int = 8, num_layers: int = 3):
        super().__init__()
        mid      = out_c // 2
        self.cv1 = StdConvBlock(in_c,    mid,   k=1, s=1, p=0)
        self.cv2 = StdConvBlock(in_c,    mid,   k=1, s=1, p=0)
        self.cv3 = StdConvBlock(mid * 2, out_c, k=1, s=1, p=0)
        self.trs = nn.Sequential(*[
            TransformerEncoderBlock(mid, num_heads) for _ in range(num_layers)
        ])
        self.gamma = nn.Parameter(torch.full((1,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        y1     = self.cv1(x)
        tokens = y1.flatten(2).permute(0, 2, 1)
        tokens = self.trs(tokens)
        y1     = tokens.permute(0, 2, 1).reshape(B, -1, H, W)
        y2     = self.cv2(x)
        return x + self.gamma * self.cv3(torch.cat([y1, y2], dim=1))


# YOLOv5 size -> (width of the stem, bottlenecks in the four C3 stages)
BACKBONE_VARIANTS = {"s": (32, (1, 2, 3, 1)), "m": (48, (2, 4, 6, 2)), "l": (64, (3, 6, 9, 3))}


class TPHYOLOv5PlusPlus(nn.Module):
    """YOLOv5 backbone (Focus stem, PartialConv in the first two downsampling layers)
    plus a transformer block. Outputs P3, P4, P5 at strides 8, 16, 32 with 4w, 8w, 16w
    channels, where w is the stem width of the chosen variant."""
    def __init__(self, frozen_bn: bool = False, variant: str = "s"):
        super().__init__()
        if variant not in BACKBONE_VARIANTS:
            raise ValueError(f"backbone_variant must be one of {list(BACKBONE_VARIANTS)}, got {variant!r}")
        fb = frozen_bn
        w, n = BACKBONE_VARIANTS[variant]
        self.out_channels = [4 * w, 8 * w, 16 * w]
        self.focus  = Focus(3, w, frozen_bn=fb)
        self.pconv1 = PConvBlock(w, 2 * w, k=3, s=2, p=1, frozen_bn=fb)
        self.c3_1   = C3Block(2 * w, 2 * w, num_blocks=n[0], frozen_bn=fb)
        self.pconv2 = PConvBlock(2 * w, 4 * w, k=3, s=2, p=1, frozen_bn=fb)
        self.c3_2   = C3Block(4 * w, 4 * w, num_blocks=n[1], frozen_bn=fb)
        self.conv1  = StdConvBlock(4 * w, 8 * w, k=3, s=2, p=1, frozen_bn=fb)
        self.c3_3   = C3Block(8 * w, 8 * w, num_blocks=n[2], frozen_bn=fb)
        self.conv2  = StdConvBlock(8 * w, 16 * w, k=3, s=2, p=1, frozen_bn=fb)
        self.c3_4   = C3Block(16 * w, 16 * w, num_blocks=n[3], frozen_bn=fb)
        self.sppf   = SPPF(16 * w, 16 * w, k=5, frozen_bn=fb)
        self.c3tr   = C3TR(16 * w, 16 * w, num_heads=8, num_layers=3)

    def forward(self, x: torch.Tensor):
        x  = self.pconv1(self.focus(x))                 # stride 4
        x  = self.pconv2(self.c3_1(x))
        p3 = self.c3_2(x)                               # stride 8
        p4 = self.c3_3(self.conv1(p3))                  # stride 16
        x  = self.sppf(self.c3_4(self.conv2(p4)))
        p5 = self.c3tr(x)                               # stride 32
        return p3, p4, p5


class PAM(nn.Module):
    """Position Attention Module — pairwise spatial self-attention with learned α."""
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv_B  = nn.Conv2d(in_channels, in_channels // 8, 1, bias=False)
        self.conv_C  = nn.Conv2d(in_channels, in_channels // 8, 1, bias=False)
        self.conv_D  = nn.Conv2d(in_channels, in_channels,      1, bias=False)
        self.alpha   = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W
        feat_B = self.conv_B(x).view(B, -1, N)
        feat_C = self.conv_C(x).view(B, -1, N)
        S      = self.softmax(torch.bmm(feat_B.permute(0, 2, 1), feat_C))
        feat_D = self.conv_D(x).view(B, C, N)
        out    = torch.bmm(feat_D, S.permute(0, 2, 1)).view(B, C, H, W)
        return self.alpha * out + x


class FPCBAM(nn.Module):
    """FFT-augmented Channel + Spatial + Position Attention.
    XLA-safe: no in-place ops on the FFT path.
    use_pam=False skips the N×N attention matrix (OOM guard at 40×40)."""

    def __init__(self, gate_channels: int, reduction_ratio: int = 16, use_pam: bool = True):
        super().__init__()
        reduced = max(gate_channels // reduction_ratio, 1)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(gate_channels, reduced,       1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced,       gate_channels, 1, bias=False),
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=12, dilation=4, bias=False),
            nn.GroupNorm(1, 1),
            nn.Sigmoid(),
        )
        self.pam     = PAM(gate_channels) if use_pam else None
        self.use_pam = use_pam
        self.gate    = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _fft_feature(x: torch.Tensor) -> torch.Tensor:
        """High-pass filter via FFT: zero-out DC component, add residual."""
        x_f32 = x.float()
        freq   = torch.fft.rfft2(x_f32, norm='ortho')
        freq[:, :, 0, 0] = 0
        out    = torch.fft.irfft2(freq, s=x_f32.shape[-2:], norm='ortho')
        return (x_f32 + out).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self._fft_feature(x)
        avg_ch = self.channel_mlp(f.mean(dim=(2, 3), keepdim=True))
        max_ch = self.channel_mlp(f.amax(dim=(2, 3), keepdim=True))
        f_cbam = f * torch.sigmoid(avg_ch + max_ch)
        avg_sp = f_cbam.mean(dim=1, keepdim=True)
        max_sp = f_cbam.amax(dim=1, keepdim=True)
        f_cbam = f_cbam * self.spatial_att(torch.cat([avg_sp, max_sp], dim=1))
        f_pam = self.pam(f) if self.use_pam else f
        return self.gate * (f_pam + f_cbam) + x


class BNSequential(nn.Module):
    """Conv + GroupNorm + ReLU (called BNSequential for historical reasons; uses GN)."""
    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, lateral: bool = False):
        super().__init__()
        k = 1 if lateral else kernel_size
        p = 0 if lateral else padding
        self.conv = nn.Conv2d(in_c, out_c, k, stride=stride, padding=p, bias=False)
        ng = 32 if out_c % 32 == 0 else (16 if out_c % 16 == 0 else 1)
        self.norm = nn.GroupNorm(ng, out_c)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


def _window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)


def _window_reverse(windows: torch.Tensor, ws: int, H: int, W: int) -> torch.Tensor:
    B = int(windows.shape[0] / (H * W / ws / ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """Multi-head self-attention within local windows (Swin Transformer)."""
    def __init__(self, dim: int, window_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads))
        ch = torch.arange(window_size)
        cw = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(ch, cw, indexing="ij"))
        cf = torch.flatten(coords, 1)
        rel = (cf[:, :, None] - cf[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += window_size - 1
        rel[:, :, 1] += window_size - 1
        rel[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("rpi", rel.sum(-1))
        self.qkv  = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = (self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
               .permute(2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = (self.relative_position_bias_table[self.rpi.view(-1)]
                .view(N, N, -1).permute(2, 0, 1)).unsqueeze(0)
        if mask is not None:
            bias = (bias + mask.unsqueeze(1)).repeat(B_ // mask.shape[0], 1, 1, 1)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x.transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)


class SwinTransformerBlock(nn.Module):
    """Single Swin Transformer block with optional shifted-window attention."""
    def __init__(self, dim: int, num_heads: int = 8, window_size: int = 5,
                 shift_size: int = 0, mlp_ratio: float = 4.0):
        super().__init__()
        self.window_size = window_size
        self.shift_size  = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        h          = int(dim * mlp_ratio)
        self.mlp   = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def _mask(self, H: int, W: int, ws: int, ss: int, device: torch.device) -> torch.Tensor:
        img   = torch.zeros((1, H, W, 1), device=device)
        spans = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        cnt   = 0
        for h in spans:
            for w in spans:
                img[:, h, w, :] = cnt
                cnt += 1
        mw = _window_partition(img, ws).view(-1, ws * ws)
        am = mw.unsqueeze(1) - mw.unsqueeze(2)
        return am.masked_fill(am != 0, -100.0).masked_fill(am == 0, 0.0)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, L, C  = x.shape
        ws, ss   = self.window_size, self.shift_size
        if min(H, W) <= ws:
            ws, ss = min(H, W), 0
        shortcut = x
        x        = self.norm1(x).view(B, H, W, C)
        pad_r    = (ws - W % ws) % ws
        pad_b    = (ws - H % ws) % ws
        x        = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        Hp, Wp   = H + pad_b, W + pad_r
        if ss > 0:
            x    = torch.roll(x, (-ss, -ss), dims=(1, 2))
            mask = self._mask(Hp, Wp, ws, ss, x.device)
        else:
            mask = None
        win = _window_partition(x, ws).view(-1, ws * ws, C)
        win = self.attn(win, mask=mask).view(-1, ws, ws, C)
        x   = _window_reverse(win, ws, Hp, Wp)
        if ss > 0:
            x = torch.roll(x, (ss, ss), dims=(1, 2))
        if pad_r or pad_b:
            x = x[:, :H, :W, :].contiguous()
        x = shortcut + x.view(B, H * W, C)
        return x + self.mlp(self.norm2(x))


class TranBlock(nn.Module):
    """Two stacked Swin blocks: one regular, one shifted-window."""
    def __init__(self, channels: int, nhead: int = 8, window_size: int = 5):
        super().__init__()
        assert channels % nhead == 0, \
            f"channels ({channels}) must be divisible by nhead ({nhead})"
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(channels, nhead, window_size, shift_size=0),
            SwinTransformerBlock(channels, nhead, window_size,
                                 shift_size=window_size // 2),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        seq = x.flatten(2).permute(0, 2, 1)
        for blk in self.blocks:
            seq = blk(seq, H, W)
        return seq.permute(0, 2, 1).view(B, C, H, W)


class PANet(nn.Module):
    """PANet FPN: 3 backbone levels → 4 output levels (D1–D4).
    Integrates FPCBAM on laterals and bottom-up path, TranBlocks throughout."""

    def __init__(self, in_channels_list: List[int], out_channels: int,
                 fpcbam_reduction: int = 16):
        super().__init__()
        C = out_channels
        self.laterals  = nn.ModuleList([
            BNSequential(ch, C, lateral=True) for ch in in_channels_list])

        self.td_fpcbam = nn.ModuleList([
            FPCBAM(gate_channels=C, reduction_ratio=fpcbam_reduction, use_pam=False),
            FPCBAM(gate_channels=C, reduction_ratio=fpcbam_reduction, use_pam=True),
            FPCBAM(gate_channels=C, reduction_ratio=fpcbam_reduction, use_pam=True),
        ])
        self.td_p5_tran = TranBlock(C, nhead=8)
        self.d1_tran    = TranBlock(C, nhead=8)
        self.td_c3      = nn.ModuleList([C3Block(C, C, num_blocks=3) for _ in range(2)])
        self.td_fuse    = nn.ModuleList([BNSequential(C * 2, C) for _ in range(2)])

        self.bu_convs   = nn.ModuleList([BNSequential(C, C, stride=2) for _ in range(3)])
        self.bu_fuse    = nn.ModuleList([BNSequential(C * 2, C) for _ in range(3)])
        self.bu_tran    = nn.ModuleList([TranBlock(C, nhead=8) for _ in range(3)])
        self.bu_fpcbam  = nn.ModuleList([
            FPCBAM(gate_channels=C, reduction_ratio=fpcbam_reduction, use_pam=True)
            for _ in range(2)])

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        lats = [lat(f) for lat, f in zip(self.laterals, features)]
        lats = [self.td_fpcbam[i](lats[i]) for i in range(3)]

        p5_td = self.td_p5_tran(lats[2])                                   # 20×20
        p5_up    = F.interpolate(p5_td, size=lats[1].shape[-2:], mode='nearest')
        p4_fused = self.td_fuse[1](torch.cat([lats[1], p5_up], dim=1))
        p4_td    = self.td_c3[1](p4_fused)                                 # 40×40
        p4_up    = F.interpolate(p4_td, size=lats[0].shape[-2:], mode='nearest')
        p3_fused = self.td_fuse[0](torch.cat([lats[0], p4_up], dim=1))
        d1       = self.d1_tran(self.td_c3[0](p3_fused))                   # 80×80

        d1_down = self.bu_convs[0](d1)
        bu1     = self.bu_fuse[0](torch.cat([p4_td, d1_down], dim=1))
        d2      = self.bu_fpcbam[0](self.bu_tran[0](bu1))                  # 40×40

        d2_down = self.bu_convs[1](d2)
        bu2     = self.bu_fuse[1](torch.cat([p5_td, d2_down], dim=1))
        d3      = self.bu_fpcbam[1](self.bu_tran[1](bu2))                  # 20×20

        d3_down = self.bu_convs[2](d3)
        p6      = F.avg_pool2d(p5_td, kernel_size=2, stride=2)
        bu3     = self.bu_fuse[2](torch.cat([p6, d3_down], dim=1))
        d4      = self.bu_tran[2](bu3)                                     # 10×10

        return [d1, d2, d3, d4]


def _sine_embed(xy: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of normalised (x, y) points: (..., 2) → (..., dim)."""
    n = dim // 4
    freq = 10000 ** (-torch.arange(n, device=xy.device, dtype=torch.float32) / n)
    ang = xy.float().unsqueeze(-1) * (2 * math.pi) * freq * 10.0
    return torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(-2)


def _anchor_template(num_points: int, half_w: float) -> torch.Tensor:
    """Horizontal text-shaped polygon around the origin, clockwise from the top-left
    corner like the ground truth: (num_points, 2)."""
    half_h = half_w * 0.4
    top = (num_points + 1) // 2
    bottom = num_points - top
    xs_t = torch.linspace(-half_w, half_w, top)
    xs_b = torch.linspace(half_w, -half_w, bottom)
    return torch.cat([
        torch.stack([xs_t, torch.full_like(xs_t, -half_h)], dim=-1),
        torch.stack([xs_b, torch.full_like(xs_b, half_h)], dim=-1),
    ])


def _mlp(dim: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out))


class TransformerPolygonHead(nn.Module):
    """Transformer detection head: encoder, query selection, refining decoder.

    1. Every feature cell scores itself as text and proposes a polygon.
    2. The best `num_queries` cells become the decoder queries.
    3. Each decoder layer (self-attention + global cross-attention) also samples features
       at the current polygon's vertices and refines the polygon.

    Small text needs steps 1 and 3: with global attention alone, queries stay a few
    pixels off, which is enough to miss IoU 0.5 on a 13 px tall word.

    Outputs: pred_logits (B,Q,1), pred_coords (B,Q,P,2) in [0,1], ref_centers (B,Q,2);
    while training also `aux` (earlier decoder layers) and `proposals` (all cells).
    """

    def __init__(self, in_channels: int, num_queries: int = 64,
                 num_points: int = 6, num_encoder_layers: int = 2,
                 num_decoder_layers: int = 3, nhead: int = 8,
                 dim_feedforward: int = 1024, dropout: float = 0.1,
                 conf_bias_init: float = -4.6, anchor_half_width: float = 0.05,
                 aux_loss: bool = True):
        super().__init__()
        C = in_channels
        self.num_queries = num_queries
        self.num_points  = num_points
        self.aux_loss    = aux_loss

        self.proj = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1, bias=False),
            nn.GroupNorm(32 if C % 32 == 0 else 1, C),
            nn.SiLU(),
        )

        self.encoder = None
        if num_encoder_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=C, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=0.0, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=num_encoder_layers, enable_nested_tensor=False)
        self.memory_norm = nn.LayerNorm(C)

        self.register_buffer("template", _anchor_template(num_points, anchor_half_width),
                             persistent=False)
        self.cell_conf = nn.Linear(C, 1)
        self.cell_poly = _mlp(C, num_points * 2)

        self.query_in      = nn.Linear(C, C)
        self.query_pos_mlp = nn.Sequential(nn.Linear(C * 2, C), nn.GELU(), nn.Linear(C, C))
        self.sample_mlp    = nn.ModuleList([
            nn.Sequential(nn.Linear(C * (num_points + 1), C), nn.GELU(), nn.Linear(C, C))
            for _ in range(num_decoder_layers)])
        self.decoder = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=C, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=dropout, batch_first=True, norm_first=True)
            for _ in range(num_decoder_layers)])
        self.out_norm  = nn.LayerNorm(C)
        self.poly_head = nn.ModuleList([_mlp(C, num_points * 2) for _ in range(num_decoder_layers)])
        self.conf_head = nn.ModuleList([nn.Linear(C, 1) for _ in range(num_decoder_layers)])

        for poly in [self.cell_poly, *self.poly_head]:
            nn.init.zeros_(poly[-1].weight)
            nn.init.zeros_(poly[-1].bias)
        for conf in [self.cell_conf, *self.conf_head]:
            nn.init.constant_(conf.bias, conf_bias_init)

    def _query_position(self, polys: torch.Tensor) -> torch.Tensor:
        C = self.query_in.in_features
        lo, hi = polys.amin(dim=2), polys.amax(dim=2)
        emb = torch.cat([_sine_embed((lo + hi) / 2, C), _sine_embed(hi - lo, C)], dim=-1)
        return self.query_pos_mlp(emb)

    def forward(self, feat: torch.Tensor) -> dict:
        B, C, H, W = feat.shape
        device = feat.device
        ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H
        xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / W
        grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij")[::-1], dim=-1).reshape(-1, 2)

        fmap = self.proj(feat)
        memory = fmap.flatten(2).transpose(1, 2) + _sine_embed(grid, C).to(fmap.dtype)
        if self.encoder is not None:
            memory = self.encoder(memory)
        memory = self.memory_norm(memory)
        fmap = memory.transpose(1, 2).reshape(B, C, H, W)

        # 1. proposals from every cell
        cell_logits = self.cell_conf(memory).float()
        anchors = (grid[:, None, :] + self.template[None]).clamp(0.005, 0.995)
        cell_polys = (torch.logit(anchors)[None]
                      + self.cell_poly(memory).float().view(B, H * W, self.num_points, 2)).sigmoid()

        # 2. best cells become queries
        k = min(self.num_queries, H * W)
        top = cell_logits.detach()[..., 0].topk(k, dim=1).indices
        polys = cell_polys.detach().gather(
            1, top[..., None, None].expand(-1, -1, self.num_points, 2))
        tgt = self.query_in(memory.detach().gather(1, top[..., None].expand(-1, -1, C)))

        # 3. iterative refinement
        layers = []
        for layer, sample, poly_head, conf_head in zip(
                self.decoder, self.sample_mlp, self.poly_head, self.conf_head):
            points = torch.cat([polys, polys.mean(dim=2, keepdim=True)], dim=2)
            local = F.grid_sample(fmap.float(), points * 2 - 1, align_corners=False,
                                  padding_mode="border")                    # B,C,Q,P+1
            local = local.permute(0, 2, 3, 1).flatten(2)
            tgt = layer(tgt + self._query_position(polys) + sample(local), memory)
            hidden = self.out_norm(tgt)
            new_polys = (torch.logit(polys, eps=1e-4)
                         + poly_head(hidden).float().view(B, k, self.num_points, 2)).sigmoid()
            layers.append({"pred_logits": conf_head(hidden).float(), "pred_coords": new_polys})
            polys = new_polys.detach()

        out = dict(layers[-1])
        out["ref_centers"] = polys.mean(dim=2)
        if self.training:
            out["proposals"] = {"pred_logits": cell_logits, "pred_coords": cell_polys}
            out["aux"] = layers[:-1] if self.aux_loss else []
        return out


class FullModel(nn.Module):
    """DIPCYT-X40s: backbone → PANet (4 levels) → 4 TransformerPolygonHeads.

    Expects ImageNet-normalised input; the pretrained YOLOv5 backbone is fed [0, 1] RGB,
    which is what its weights were trained on."""

    ANCHOR_HALF_WIDTHS = (0.03, 0.06, 0.11, 0.22)

    def __init__(self, cfg: ModelConfig, load_pretrained: bool = True):
        super().__init__()
        self.cfg = cfg

        self.backbone = TPHYOLOv5PlusPlus(frozen_bn=cfg.pretrained_backbone,
                                          variant=cfg.backbone_variant)
        if cfg.pretrained_backbone and load_pretrained:
            from .pretrained import load_yolov5l_backbone_weights
            load_yolov5l_backbone_weights(self.backbone, cache_path=cfg.pretrained_cache_path,
                                          variant=cfg.backbone_variant)

        self.register_buffer("input_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("input_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
                             persistent=False)

        self.fpn = PANet(
            in_channels_list=self.backbone.out_channels,
            out_channels=cfg.fpn_out_channels,
            fpcbam_reduction=cfg.fpcbam_reduction_ratio,
        )
        self.heads = nn.ModuleList([
            TransformerPolygonHead(
                in_channels=cfg.fpn_out_channels,
                num_queries=cfg.num_queries,
                num_points=cfg.num_points,
                num_encoder_layers=cfg.head_encoder_layers[i],
                num_decoder_layers=cfg.head_decoder_layers,
                nhead=cfg.head_nhead,
                dim_feedforward=cfg.head_dim_feedforward,
                dropout=cfg.head_dropout,
                conf_bias_init=cfg.conf_bias_init,
                anchor_half_width=self.ANCHOR_HALF_WIDTHS[i],
                aux_loss=cfg.aux_loss,
            )
            for i in range(4)
        ])

    def forward(self, x: torch.Tensor) -> dict:
        if x.shape[-1] % 64 or x.shape[-2] % 64:
            raise ValueError(f"Image size must be a multiple of 64, got {tuple(x.shape[-2:])}")
        if self.cfg.pretrained_backbone:
            x = x * self.input_std + self.input_mean
        p3, p4, p5 = self.backbone(x)
        fpn_out = self.fpn([p3, p4, p5])

        outs = [head(fpn_out[i]) for i, head in enumerate(self.heads)]
        result = {
            key: torch.cat([o[key] for o in outs], dim=1)
            for key in ("pred_logits", "pred_coords", "ref_centers")
        }
        if "proposals" in outs[0]:
            result["proposals"] = {key: torch.cat([o["proposals"][key] for o in outs], dim=1)
                                   for key in ("pred_logits", "pred_coords")}
            result["proposals"]["head_sizes"] = [o["proposals"]["pred_logits"].shape[1] for o in outs]
        result["head_sizes"] = [o["pred_logits"].shape[1] for o in outs]
        if "aux" in outs[0]:
            result["aux"] = [
                {key: torch.cat([o["aux"][l][key] for o in outs], dim=1)
                 for key in ("pred_logits", "pred_coords")}
                for l in range(len(outs[0]["aux"]))
            ]
        return result

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True
