"""Core architectural modules of SwiftFuse: SSB, DWB, DualStage, and DBCS."""

import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F
from mamba_ssm.modules.mamba_simple import Mamba

from .wave_operator import WaveOperator, _fft2d


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm operating on NCHW tensors."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


def _pw(in_ch: int, out_ch: int) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, 1, bias=True)


def _dw(channels: int, kernel_size: int = 3, reflect: bool = False) -> nn.Conv2d:
    return nn.Conv2d(
        channels,
        channels,
        kernel_size,
        padding=kernel_size // 2,
        groups=channels,
        bias=False,
        padding_mode="reflect" if reflect else "zeros",
    )


def _dp_pre(in_ch: int, out_ch: int, reflect: bool = False) -> nn.Sequential:
    return nn.Sequential(_dw(in_ch, reflect=reflect), _pw(in_ch, out_ch), LayerNorm2d(out_ch), nn.GELU())


def _gate(in_ch: int, hidden_ch: int, out_ch: int) -> nn.Sequential:
    m = nn.Sequential(_pw(in_ch, hidden_ch), nn.GELU(), _pw(hidden_ch, out_ch))
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m


class DoubleConv(nn.Sequential):
    """Standard 3x3 double convolution decoding block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class RepBlock(nn.Module):
    """Multi-branch depthwise re-parameterizable convolutional block."""

    def __init__(self, channels: int, kernel_size: int, reflect: bool = False):
        super().__init__()
        self.large = nn.Sequential(_dw(channels, kernel_size, reflect), nn.BatchNorm2d(channels))
        self.one = nn.Conv2d(channels, channels, 1, groups=channels, bias=True)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.large(x) + self.one(x) + x)


class OneWayMambaResidual(nn.Module):
    """Residual Mamba-1 sequence block used inside SSB."""

    def __init__(self, channels: int = 128):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.mixer = Mamba(d_model=channels, d_state=16, d_conv=4, expand=2, dt_rank="auto")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        t = t + self.mixer(self.norm(t))
        return t.transpose(1, 2).reshape(b, c, h, w)


class WidthMambaResidual(nn.Module):
    """Width-parametrized Mamba-1 residual branch used inside DualStage."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.mixer = Mamba(d_model=channels, d_state=16, d_conv=4, expand=2)

    def correction(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        return self.mixer(self.norm(t)).transpose(1, 2).reshape(b, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.correction(x)


class SSB(nn.Module):
    """Spatial-Spectral Synergy Block (bottleneck module)."""

    def __init__(self):
        super().__init__()
        self.pre = _dp_pre(512, 256)
        self.spatial = nn.Sequential(*[OneWayMambaResidual(128) for _ in range(3)])
        self.channel = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        self.select = nn.Sequential(nn.Linear(256, 32), nn.GELU(), nn.Linear(32, 256))
        for m in (self.channel[-1], self.select[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.fuse = _pw(256, 256)
        self.norm = LayerNorm2d(256)
        self.ffn = nn.Sequential(_pw(256, 512), nn.GELU(), _pw(512, 256))
        self.activation = nn.GELU()
        self.output = _pw(256, 512)
        self.gamma = nn.Parameter(torch.full((1, 512, 1, 1), 0.01))

    @staticmethod
    def spectral_statistics(x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            f = torch.fft.fft2(x.float(), norm="ortho")
            power = f.real.square() + f.imag.square()
            h, w = x.shape[-2:]
            fy = torch.fft.fftfreq(h, device=x.device)
            fx = torch.fft.fftfreq(w, device=x.device)
            mask = (fy[:, None].abs() <= 0.25) & (fx[None, :].abs() <= 0.25)
            el = (power * mask).sum((-2, -1))
            eh = (power * (~mask)).sum((-2, -1))
            rh = eh / (el + eh + 1e-8)
            return torch.stack([torch.log1p(el), torch.log1p(eh), rh], -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        us, uc = self.pre(x).chunk(2, 1)
        fs = self.spatial(us)
        a = 2.0 * self.channel(self.spectral_statistics(uc)).squeeze(-1).sigmoid()
        fc = uc * a[:, :, None, None]
        z = torch.cat([fs.mean((2, 3)), fc.mean((2, 3))], 1)
        weights = self.select(z).reshape(-1, 2, 128, 1, 1).softmax(1)
        fused = self.fuse(torch.cat([2.0 * weights[:, 0] * fs, 2.0 * weights[:, 1] * fc], 1))
        return x + self.gamma * self.output(self.activation(self.ffn(self.norm(fused))))


class DirectionalWaveOperator(WaveOperator):
    """Anisotropic frequency-domain damped-wave propagation operator."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        del self.t_raw
        del self.t_ch
        self.register_buffer("t_raw", torch.full((self.num_heads,), math.log(math.expm1(1.0))))
        self.register_buffer("t_ch", torch.zeros(self.hidden_dim))
        self.direction_raw = nn.Parameter(torch.zeros(self.hidden_dim))

    def direction_coefficients(self) -> Tuple[torch.Tensor, torch.Tensor]:
        a = torch.tanh(self.direction_raw)
        return 1.0 + a, 1.0 - a

    def _get_lambda(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        ax, ay = self.direction_coefficients()
        kx = 2.0 * math.pi * torch.fft.rfftfreq(W, device=device)
        ky = 2.0 * math.pi * torch.fft.fftfreq(H, device=device)
        return (
            ax[:, None, None] * kx[None, None, :].square()
            + ay[:, None, None] * ky[None, :, None].square()
        ).reshape(self.num_heads, self.head_dim, H, W // 2 + 1)

    def forward(self, x: torch.Tensor, alpha_raw: torch.Tensor = None) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            if alpha_raw is not None:
                H, W = x.shape[-2:]
                idx = (-torch.arange(H, device=x.device)) % H
                alpha_raw = alpha_raw.float()
                mask = torch.zeros((1, W // 2 + 1, 1), device=x.device)
                mask[:, 0] = 1.0
                if W % 2 == 0:
                    mask[:, -1] = 1.0
                alpha_raw = alpha_raw * (1.0 - mask) + (alpha_raw + alpha_raw[idx]) * 0.5 * mask
            return self.propagate(x.float(), alpha_raw)

    def propagate(self, x: torch.Tensor, alpha_raw: torch.Tensor = None) -> torch.Tensor:
        if alpha_raw is None:
            raise ValueError("DirectionalWaveOperator requires alpha_raw.")
        H, W = x.shape[-2:]
        B, C = x.shape[0], self.hidden_dim
        K, D = self.num_heads, self.head_dim
        u0, v0, z = self._project(x)
        x_u0 = _fft2d(u0)
        x_v0 = _fft2d(v0)
        Wr = x_u0.shape[-1]
        lam = self._get_lambda(H, W, u0.device)
        ln_lam = lam.clamp(min=1e-12).log()
        p = self.spectral_exponent.view(K, D, 1, 1)
        lam_p = torch.exp(p * ln_lam.view(K, D, H, Wr))
        t = self.propagation_time.view(K, D, 1, 1)
        alpha_ch_kd = self.alpha_ch.view(K, D)
        alpha = F.softplus(alpha_raw.unsqueeze(-1) + alpha_ch_kd.view(1, 1, K, D)).clamp(min=WaveOperator.ALPHA_MIN)
        alpha = alpha.permute(2, 3, 0, 1)
        resp_damp = torch.exp(-alpha * lam_p * t)
        omega = torch.sqrt(lam_p.clamp(min=1e-12))
        omega_safe = omega.clamp(min=1e-6)
        phase = omega * t
        envelope = torch.exp(-alpha * lam_p * t / 2.0)
        resp_cos = envelope * torch.cos(phase)
        resp_sin = envelope * torch.sin(phase) / omega_safe
        spec_dtype = x_u0.dtype
        resp_damp = resp_damp.to(spec_dtype)
        resp_cos = resp_cos.to(spec_dtype)
        resp_sin = resp_sin.to(spec_dtype)
        x_u0 = x_u0.view(B, K, D, H, Wr)
        x_v0 = x_v0.view(B, K, D, H, Wr)
        u_t_damp = resp_damp * x_u0
        u_t_wave = resp_cos * x_u0 + resp_sin * (x_v0 + alpha * lam_p / 2.0 * x_u0)
        w = self.wave_weight.view(K, 1, 1, 1)
        u_t = u_t_damp + w * (u_t_wave - u_t_damp)
        u_t = u_t.reshape(B, C, H, Wr)
        return self._gate_and_project_out(u_t, z, (H, W))


class DWB(nn.Module):
    """Directional Wave Block operating at the deepest decoding stage (8x8)."""

    def __init__(self):
        super().__init__()
        self.wave = DirectionalWaveOperator(res=8, dim=512, hidden_dim=512, num_heads=1)
        self.alpha_embed = nn.Parameter(torch.full((8, 5, 1), math.log(math.expm1(0.05))))
        self.gamma = nn.Parameter(torch.full((1, 512, 1, 1), 0.001))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.wave(x, self.alpha_embed)


class DualStage(nn.Module):
    """Dual-Branch Decoding Module combining Mamba sequence modeling and large-kernel convolution."""

    def __init__(self, in_ch: int = 512, out_ch: int = 256):
        super().__init__()
        self.project = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.mamba = WidthMambaResidual(out_ch)
        self.rep = nn.Sequential(LayerNorm2d(out_ch), RepBlock(out_ch, 7, False), nn.GELU(), _pw(out_ch, out_ch))
        self.raw_m = nn.Parameter(torch.tensor(math.atanh(0.1)))
        self.raw_r = nn.Parameter(torch.tensor(math.atanh(0.1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.project(x)
        return u + 0.1 * self.raw_m.tanh() * self.mamba.correction(u) + 0.1 * self.raw_r.tanh() * self.rep(u)


class _LaplacianBranch(nn.Module):
    def __init__(self):
        super().__init__()
        a = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
        self.register_buffer("kernel", (a[:, None] * a[None, :]).reshape(1, 1, 5, 5))
        self.n = LayerNorm2d(24)
        self.op = nn.Sequential(_dw(24, reflect=True), nn.GELU(), _pw(24, 24))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.n(x)
        lo = F.conv2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), self.kernel.expand(24, 1, 5, 5), groups=24)
        lo = F.interpolate(F.avg_pool2d(lo, 2, 2), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x + self.op(t - lo)


class _HaarBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.n = LayerNorm2d(24)
        self.op = nn.Sequential(_dw(96, reflect=True), nn.GELU(), _pw(96, 96))

    @staticmethod
    def analysis(t: torch.Tensor) -> torch.Tensor:
        a = t[..., ::2, ::2]
        b = t[..., ::2, 1::2]
        c = t[..., 1::2, ::2]
        d = t[..., 1::2, 1::2]
        return torch.cat([(a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2], 1)

    @staticmethod
    def synthesis(t: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh = t.chunk(4, 1)
        a = (ll + lh + hl + hh) / 2
        b = (ll - lh + hl - hh) / 2
        c = (ll + lh - hl - hh) / 2
        d = (ll - lh - hl + hh) / 2
        return torch.stack([torch.stack([a, b], -1), torch.stack([c, d], -1)], -3).reshape(
            t.shape[0], t.shape[1] // 4, t.shape[2] * 2, t.shape[3] * 2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.synthesis(self.op(self.analysis(self.n(x))))


class _FourierBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.n = LayerNorm2d(16)
        self.a = nn.Parameter(torch.zeros(16, 4))
        self.out = nn.Sequential(nn.GELU(), _pw(16, 16))
        y = torch.fft.fftfreq(64)[:, None]
        x = torch.fft.rfftfreq(64)[None, :]
        rho = (x * x + y * y).sqrt()
        mu = torch.tensor([0.0, 0.2, 0.4, 0.65])
        self.register_buffer("phi", torch.exp(-(rho[None] - mu[:, None, None]).square() / (2 * 0.15**2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.n(x)
        with torch.autocast(x.device.type, enabled=False):
            m = 1.0 + 0.5 * torch.tanh(torch.einsum("cj,jhw->chw", self.a, self.phi))
            y = torch.fft.irfft2(m[None] * torch.fft.rfft2(t.float(), norm="ortho"), s=(64, 64), norm="ortho")
        return x + self.out(y.to(t.dtype))


class _AxisBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.n = LayerNorm2d(24)
        self.h = nn.Conv2d(12, 12, (1, 7), padding=(0, 3), groups=12, bias=False, padding_mode="reflect")
        self.v = nn.Conv2d(12, 12, (7, 1), padding=(3, 0), groups=12, bias=False, padding_mode="reflect")
        self.out = nn.Sequential(nn.GELU(), _pw(24, 24))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.n(x).chunk(2, 1)
        return x + self.out(torch.cat([self.h(a), self.v(b)], 1))


class DBCSGenerator(nn.Module):
    """Frequency-spatial representation generator shared in design by both DBCS branches."""

    def __init__(self):
        super().__init__()
        self.lap = _LaplacianBranch()
        self.haar = _HaarBranch()
        self.fourier = _FourierBranch()
        self.fuse = _pw(64, 64)
        self.n = LayerNorm2d(64)
        self.rep = nn.Sequential(LayerNorm2d(24), RepBlock(24, 3, True), nn.GELU(), _pw(24, 24))
        self.axis = _AxisBranch()
        self.coarse = nn.Sequential(LayerNorm2d(16), RepBlock(16, 7, True), nn.GELU(), _pw(16, 16))
        self.select = _gate(64, 16, 3)
        self.out = _pw(64, 64)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        a, b, c = z.split([24, 24, 16], 1)
        t = self.n(self.fuse(torch.cat([self.lap(a), self.haar(b), self.fourier(c)], 1)))
        a, b, c = t.split([24, 24, 16], 1)
        a = a + self.rep(a)
        b = self.axis(b)
        c = c + F.interpolate(self.coarse(F.avg_pool2d(c, 4, 4)), size=c.shape[-2:], mode="bilinear", align_corners=False)
        joined = torch.cat([a, b, c], 1)
        w = self.select(joined.mean((2, 3), keepdim=True)).softmax(1)
        return self.out(torch.cat([3.0 * w[:, 0:1] * a, 3.0 * w[:, 1:2] * b, 3.0 * w[:, 2:3] * c], 1))


class DBCSSide(nn.Module):
    """Single-source branch inside DBCS."""

    def __init__(self):
        super().__init__()
        self.pre = _dp_pre(64, 64, reflect=True)
        self.n1 = LayerNorm2d(64)
        self.gen = DBCSGenerator()
        self.mix = _pw(64, 64)
        self.n2 = LayerNorm2d(64)
        self.ffn = nn.Sequential(_pw(64, 128), nn.GELU(), _dw(128, reflect=True), nn.GELU(), _pw(128, 64))
        self.post = _dp_pre(64, 64, reflect=True)
        self.gamma = nn.Parameter(torch.full((1, 64, 1, 1), 0.01))

    def finish(self, x: torch.Tensor, u: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        h = u + self.mix(k)
        t = h + self.ffn(self.n2(h))
        return x + self.gamma * self.post(t)


class DBCS(nn.Module):
    """Dual-Branch Bidirectional Cross-Source Skip-Connection Module (1/4 resolution)."""

    def __init__(self):
        super().__init__()
        self.s = DBCSSide()
        self.d = DBCSSide()
        self.gs = _gate(64, 16, 64)
        self.gd = _gate(64, 16, 64)

    def forward(self, s: torch.Tensor, d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        us = self.s.pre(s)
        ud = self.d.pre(d)
        k = self.s.gen(self.s.n1(us))
        v = self.d.gen(self.d.n1(ud))
        kh = k * (2.0 * self.gs(v.mean((2, 3), keepdim=True)).sigmoid())
        vh = v * (2.0 * self.gd(k.mean((2, 3), keepdim=True)).sigmoid())
        return self.s.finish(s, us, kh), self.d.finish(d, ud, vh)
