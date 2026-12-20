"""
models.py
Arsitektur PyTorch untuk Reduksi Noise & Restorasi Citra Low-Light:
1. StandardDnCNN (Baseline — Residual CNN)
2. ResidualAttentionNet (Proposed Upgrade — Retinex-Guided Multi-Scale Residual Attention U-Net)
3. L1SSIMEdgeLoss (Fungsi Loss Gabungan L1 + SSIM + Sobel Edge Preservation)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardDnCNN(nn.Module):
    """Baseline DnCNN Standar dengan Global Residual Learning."""

    def __init__(self, in_channels: int = 3, num_features: int = 32, num_layers: int = 12):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(num_layers - 2):
            layers.extend([
                nn.Conv2d(num_features, num_features, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(num_features),
                nn.ReLU(inplace=True),
            ])
        layers.append(nn.Conv2d(num_features, in_channels, kernel_size=3, padding=1, bias=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.net(x)
        return torch.clamp(x + residual, 0.0, 1.0)


class ChannelAttention(nn.Module):
    """Menilai bobot penting antar channel fitur (iluminasi, warna, dan tepi)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return x * self.sigmoid(attn)


class SpatialAttention(nn.Module):
    """Memfokuskan model pada area gelap, tekstur, tepi, dan struktur objek."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        spatial_weight = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * spatial_weight, spatial_weight


class ResAttentionBlock(nn.Module):
    """Blok Residual + Dual Feature Attention (Channel + Spatial / CBAM)."""

    def __init__(self, channels: int = 24):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
        )
        self.channel_attn = ChannelAttention(channels)
        self.spatial_attn = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.body(x)
        feat = self.channel_attn(feat)
        feat, spatial_map = self.spatial_attn(feat)
        return x + feat, spatial_map


class ResidualAttentionNet(nn.Module):
    """
    Proposed Model (Upgraded): Retinex-Guided Multi-Scale Residual Attention U-Net.
    - Encoder-Decoder 3 skala (menangkap pencahayaan global & detail lokal sekaligus)
    - Residual Learning + Channel & Spatial Feature Attention (CBAM)
    - Dual Head: Illumination Gain (multiplicative) + Denoising Residual (additive)
      Output = clamp(Input * (1 + Gain) + Residual, 0, 1)
      Menghasilkan warna natural, cerah merata, bebas noise, dan tepi tajam!
    - Ringan (~270K parameter, ~1.1 MB ONNX), cepat di CPU maupun Browser WASM.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 24, num_blocks: int = 2):
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 3

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.enc1 = ResAttentionBlock(c1)

        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.enc2 = ResAttentionBlock(c2)

        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.bottleneck = nn.ModuleList([ResAttentionBlock(c3) for _ in range(max(1, num_blocks))])

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c3, c2, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.fuse2 = nn.Conv2d(c2 * 2, c2, kernel_size=1, bias=True)
        self.dec2 = ResAttentionBlock(c2)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.fuse1 = nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=True)
        self.dec1 = ResAttentionBlock(c1)

        # Dual Head: 3ch illumination gain + 3ch fine denoising residual
        self.tail = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c1, in_channels * 2, kernel_size=3, padding=1, bias=True),
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        f0 = self.head(x)
        e1, _ = self.enc1(f0)
        e2, _ = self.enc2(self.down1(e1))

        b = self.down2(e2)
        for blk in self.bottleneck:
            b, _ = blk(b)

        d2 = self.up2(b)
        d2 = self.fuse2(torch.cat([d2, e2], dim=1))
        d2, _ = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = self.fuse1(torch.cat([d1, e1], dim=1))
        d1, attn_map = self.dec1(d1)

        out_params = self.tail(d1 + f0)
        gain = torch.tanh(out_params[:, :3, :, :]) * 2.5
        residual = out_params[:, 3:, :, :]
        restored = torch.clamp(x * (1.0 + gain) + residual, 0.0, 1.0)

        if return_attention:
            return restored, attn_map
        return restored


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = g.unsqueeze(1) * g.unsqueeze(0)
    window = kernel_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)
    return window


class SSIMLoss(nn.Module):
    """Differentiable Structural Similarity (SSIM) loss dalam pure PyTorch."""

    def __init__(self, window_size: int = 11, channels: int = 3):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        self.register_buffer("window", _gaussian_window(window_size, 1.5, channels))

    def ssim(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pad = self.window_size // 2
        mu1 = F.conv2d(pred, self.window, padding=pad, groups=self.channels)
        mu2 = F.conv2d(target, self.window, padding=pad, groups=self.channels)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred * pred, self.window, padding=pad, groups=self.channels) - mu1_sq
        sigma2_sq = F.conv2d(target * target, self.window, padding=pad, groups=self.channels) - mu2_sq
        sigma12 = F.conv2d(pred * target, self.window, padding=pad, groups=self.channels) - mu1_mu2

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
        )
        return ssim_map.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - self.ssim(pred, target)


class EdgeLoss(nn.Module):
    """Sobel gradient loss agar detail tepi & tekstur tetap tajam."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        px = F.conv2d(pred, self.kx, padding=1, groups=3)
        py = F.conv2d(pred, self.ky, padding=1, groups=3)
        tx = F.conv2d(target, self.kx, padding=1, groups=3)
        ty = F.conv2d(target, self.ky, padding=1, groups=3)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)


class L1SSIMLoss(nn.Module):
    """Gabungan L1 + SSIM + Sobel Edge Loss untuk restorasi jernih, natural, dan tajam."""

    def __init__(self, alpha: float = 0.70, ssim_w: float = 0.22, edge_w: float = 0.08):
        super().__init__()
        self.alpha = alpha
        self.ssim_w = ssim_w
        self.edge_w = edge_w
        self.l1 = nn.L1Loss()
        self.ssim = SSIMLoss()
        self.edge = EdgeLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            self.alpha * self.l1(pred, target)
            + self.ssim_w * self.ssim(pred, target)
            + self.edge_w * self.edge(pred, target)
        )
