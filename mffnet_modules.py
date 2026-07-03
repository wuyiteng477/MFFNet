"""MFFNet custom modules.

This file is intentionally self-contained except for standard Ultralytics
building blocks. Install it into ``ultralytics/nn/modules/mffnet.py`` and
register the classes in ``ultralytics/nn/tasks.py`` before using MFFNet.yaml.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import C3k
from ultralytics.nn.modules.conv import Conv

__all__ = ("Cut", "LSFD", "DMlp", "SMFA", "PCFN", "FMB", "MFAB", "MDCB")


class Cut(nn.Module):
    """Space-to-depth downsampling followed by 1x1 fusion."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv_fusion = nn.Conv2d(in_channels * 4, out_channels, kernel_size=1, stride=1)
        self.batch_norm = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x[:, :, 0::2, 0::2]
        x1 = x[:, :, 1::2, 0::2]
        x2 = x[:, :, 0::2, 1::2]
        x3 = x[:, :, 1::2, 1::2]
        return self.batch_norm(self.conv_fusion(torch.cat([x0, x1, x2, x3], dim=1)))


class LSFD(nn.Module):
    """Lightweight spatial-frequency downsampling block used by MFFNet."""

    def __init__(self, c1: int, c2: int) -> None:
        super().__init__()
        self.cut_c = Cut(in_channels=c1, out_channels=c2)
        self.conv = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1, groups=c1)
        self.conv_x = nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1, groups=c2)
        self.act_x = nn.GELU()
        self.batch_norm_x = nn.BatchNorm2d(c2)
        self.batch_norm_m = nn.BatchNorm2d(c2)
        self.max_m = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fusion = nn.Conv2d(3 * c2, c2, kernel_size=1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cut_c(x)
        x = self.conv(x)
        m = self.batch_norm_m(self.max_m(x))
        x = self.batch_norm_x(self.act_x(self.conv_x(x)))
        return self.fusion(torch.cat([c, x, m], dim=1))


class DMlp(nn.Module):
    def __init__(self, dim: int, growth_rate: float = 2.0) -> None:
        super().__init__()
        hidden_dim = int(dim * growth_rate)
        self.conv_0 = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 3, 1, 1, groups=dim),
            nn.Conv2d(hidden_dim, hidden_dim, 1, 1, 0),
        )
        self.act = nn.GELU()
        self.conv_1 = nn.Conv2d(hidden_dim, dim, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_1(self.act(self.conv_0(x)))


class PCFN(nn.Module):
    def __init__(self, dim: int, growth_rate: float = 2.0, p_rate: float = 0.25) -> None:
        super().__init__()
        hidden_dim = int(dim * growth_rate)
        p_dim = int(hidden_dim * p_rate)
        self.conv_0 = nn.Conv2d(dim, hidden_dim, 1, 1, 0)
        self.conv_1 = nn.Conv2d(p_dim, p_dim, 3, 1, 1)
        self.act = nn.GELU()
        self.conv_2 = nn.Conv2d(hidden_dim, dim, 1, 1, 0)
        self.p_dim = p_dim
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            x = self.act(self.conv_0(x))
            x1, x2 = torch.split(x, [self.p_dim, self.hidden_dim - self.p_dim], dim=1)
            x1 = self.act(self.conv_1(x1))
            return self.conv_2(torch.cat([x1, x2], dim=1))
        x = self.act(self.conv_0(x))
        x[:, : self.p_dim, :, :] = self.act(self.conv_1(x[:, : self.p_dim, :, :]))
        return self.conv_2(x)


class SMFA(nn.Module):
    def __init__(self, dim: int = 36) -> None:
        super().__init__()
        self.linear_0 = nn.Conv2d(dim, dim * 2, 1, 1, 0)
        self.linear_1 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.linear_2 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.lde = DMlp(dim, 2)
        self.dw_conv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.gelu = nn.GELU()
        self.down_scale = 8
        self.alpha = nn.Parameter(torch.ones((1, dim, 1, 1)))
        self.belt = nn.Parameter(torch.zeros((1, dim, 1, 1)))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        _, _, h, w = f.shape
        y, x = self.linear_0(f).chunk(2, dim=1)
        pooled = F.adaptive_max_pool2d(x, (max(1, h // self.down_scale), max(1, w // self.down_scale)))
        x_s = self.dw_conv(pooled)
        x_v = torch.var(x, dim=(-2, -1), keepdim=True)
        gate = self.gelu(self.linear_1(x_s * self.alpha + x_v * self.belt))
        x_l = x * F.interpolate(gate, size=(h, w), mode="nearest")
        return self.linear_2(x_l + self.lde(y))


class FMB(nn.Module):
    def __init__(self, dim: int, ffn_scale: float = 2.0) -> None:
        super().__init__()
        self.smfa = SMFA(dim)
        self.pcfn = PCFN(dim, ffn_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.smfa(F.normalize(x)) + x
        return self.pcfn(F.normalize(x)) + x


class C3kFMB(C3k):
    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5, k: int = 3):
        super().__init__(c1, c2, n, shortcut, g, e, k)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(FMB(c_) for _ in range(n)))


class MFAB(nn.Module):
    """MFFNet multi-scale feature aggregation block."""

    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5, g: int = 1, shortcut: bool = True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            C3kFMB(self.c, self.c, 2, shortcut, g) if c3k else FMB(self.c)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class MDCB(nn.Module):
    """MFFNet multi-dilation contextual block."""

    def __init__(self, c1: int, c2: int, dilation: Sequence[int] = (1, 3, 5), e: float = 0.5) -> None:
        super().__init__()
        if len(dilation) != 3:
            raise ValueError(f"MDCB dilation expects 3 values, got {dilation}")
        if e <= 0:
            raise ValueError(f"MDCB expansion must be positive, got {e}")
        c_mid = max(8, int(c2 * e))
        self.stem = Conv(c1, c_mid, 1, 1)
        self.branch1 = Conv(c_mid, c_mid, 3, 1, d=int(dilation[0]))
        self.branch2 = nn.Sequential(Conv(c_mid, c_mid, 3, 1), Conv(c_mid, c_mid, 3, 1, d=int(dilation[1])))
        self.branch3 = nn.Sequential(Conv(c_mid, c_mid, 3, 1), Conv(c_mid, c_mid, 5, 1, d=int(dilation[2])))
        self.fuse = Conv(c_mid * 3, c2, 1, 1, act=False)
        self.short = Conv(c1, c2, 1, 1, act=False) if c1 != c2 else nn.Identity()
        self.act = nn.SiLU()
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.stem(x)
        y = torch.cat((self.branch1(y), self.branch2(y), self.branch3(y)), dim=1)
        return self.act(self.short(x) + self.scale * self.fuse(y))
