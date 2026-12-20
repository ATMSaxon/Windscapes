"""Baseline networks on regular 3D grids. Tensors are (batch, channel, z, y, x)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- U-Net (PDEArena style)

class ResBlock(nn.Module):
    def __init__(self, cin, cout, groups=8):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.gelu(self.n1(x)))
        h = self.c2(F.gelu(self.n2(h)))
        return h + self.skip(x)


class UNet3D(nn.Module):
    def __init__(self, cin, cout, width=32, mults=(1, 2, 4, 8), blocks=1):
        super().__init__()
        ch = [width * m for m in mults]
        self.inp = nn.Conv3d(cin, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.pool = nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.down.append(nn.Sequential(*[ResBlock(c if j == 0 else co, co) for j in range(blocks)]))
            c = co
            if i < len(ch) - 1:
                self.pool.append(nn.Conv3d(c, c, 2, stride=2))
        self.mid = ResBlock(c, c)
        self.up = nn.ModuleList()
        self.ups = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.ups.append(nn.ConvTranspose3d(c, co, 2, stride=2))
            self.up.append(nn.Sequential(*[ResBlock(2 * co if j == 0 else co, co) for j in range(blocks)]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv3d(c, cout, 1))

    def forward(self, x):
        h = self.inp(x)
        skips = []
        for i, blk in enumerate(self.down):
            h = blk(h)
            if i < len(self.pool):
                skips.append(h)
                h = self.pool[i](h)
        h = self.mid(h)
        for upc, blk in zip(self.ups, self.up):
            h = upc(h)
            h = blk(torch.cat([h, skips.pop()], 1))
        return self.out(h)


# ---------------------------------------------------------------- FNO

class SpectralConv3d(nn.Module):
    def __init__(self, cin, cout, modes):
        super().__init__()
        self.cout, self.modes = cout, modes
        m1, m2, m3 = modes
        scale = 1.0 / (cin * cout)
        # four corners of the (kz, ky) plane, kx is one-sided
        self.w = nn.Parameter(scale * torch.randn(4, cin, cout, m1, m2, m3, dtype=torch.cfloat))

    def forward(self, x):
        b, c, nz, ny, nx = x.shape
        m1, m2, m3 = self.modes
        xf = torch.fft.rfftn(x.float(), dim=(-3, -2, -1))
        out = torch.zeros(b, self.cout, nz, ny, nx // 2 + 1, dtype=torch.cfloat, device=x.device)
        sl = [(slice(0, m1), slice(0, m2)), (slice(-m1, None), slice(0, m2)),
              (slice(0, m1), slice(-m2, None)), (slice(-m1, None), slice(-m2, None))]
        for i, (sz, sy) in enumerate(sl):
            out[:, :, sz, sy, :m3] = torch.einsum("bixyz,ioxyz->boxyz", xf[:, :, sz, sy, :m3], self.w[i])
        return torch.fft.irfftn(out, s=(nz, ny, nx), dim=(-3, -2, -1))


def coords(x):
    """(b, 3, z, y, x) normalized grid coordinates, the usual extra FNO input."""
    b, _, nz, ny, nx = x.shape
    g = torch.meshgrid(*[torch.linspace(0, 1, n, device=x.device, dtype=x.dtype) for n in (nz, ny, nx)], indexing="ij")
    return torch.stack(g)[None].expand(b, -1, -1, -1, -1)


FNO_PAD = (8, 8, 16)  # extra zero cells in z, y, x so that the Fourier layers do not wrap inflow onto outflow


class FNO3D(nn.Module):
    def __init__(self, cin, cout, width=48, modes=(12, 32, 32), layers=4, pad=FNO_PAD):
        super().__init__()
        self.pad = pad
        self.lift = nn.Conv3d(cin + 3, width, 1)
        self.spec = nn.ModuleList([SpectralConv3d(width, width, modes) for _ in range(layers)])
        self.pw = nn.ModuleList([nn.Conv3d(width, width, 1) for _ in range(layers)])
        self.proj = nn.Sequential(nn.Conv3d(width, 4 * width, 1), nn.GELU(), nn.Conv3d(4 * width, cout, 1))

    def forward(self, x):
        nz, ny, nx = x.shape[-3:]
        h = F.pad(self.lift(torch.cat([x, coords(x)], 1)), (0, self.pad[2], 0, self.pad[1], 0, self.pad[0]))
        for i, (s, p) in enumerate(zip(self.spec, self.pw)):
            h2 = s(h).to(h.dtype) + p(h)
            h = F.gelu(h2) if i < len(self.spec) - 1 else h2
        return self.proj(h[..., :nz, :ny, :nx])


# ---------------------------------------------------------------- Transolver

class PhysicsAttention(nn.Module):
    """Slice attention of Transolver (Wu et al. 2024) on a structured grid, local features by conv."""

    def __init__(self, dim, heads=8, slices=64):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.local = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.fx = nn.Linear(dim, dim)
        self.slice = nn.Linear(self.dh, slices)
        self.temp = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        self.qkv = nn.Linear(self.dh, 3 * self.dh, bias=False)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, grid):
        # x: (b, n, d); grid: (nz, ny, nx)
        b, n, d = x.shape
        xl = self.local(x.transpose(1, 2).reshape(b, d, *grid)).reshape(b, d, n).transpose(1, 2)
        fx = self.fx(x).reshape(b, n, self.h, self.dh).transpose(1, 2)  # b h n dh
        xm = xl.reshape(b, n, self.h, self.dh).transpose(1, 2)
        w = torch.softmax(self.slice(xm) / self.temp.clamp(min=0.05), dim=-1)  # b h n s
        norm = w.sum(2)[..., None]  # b h s 1
        tok = torch.einsum("bhns,bhnd->bhsd", w, fx) / (norm + 1e-5)
        q, k, v = self.qkv(tok).chunk(3, -1)
        tok = F.scaled_dot_product_attention(q, k, v)
        y = torch.einsum("bhsd,bhns->bhnd", tok, w)
        return self.out(y.transpose(1, 2).reshape(b, n, d))


class TransolverBlock(nn.Module):
    def __init__(self, dim, heads, slices):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.att = PhysicsAttention(dim, heads, slices)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x, grid):
        x = x + self.att(self.n1(x), grid)
        return x + self.mlp(self.n2(x))


class Transolver3D(nn.Module):
    """Patchified Transolver: p^3 patches become points, so the token count stays manageable."""

    def __init__(self, cin, cout, dim=256, layers=8, heads=8, slices=64, patch=2):
        super().__init__()
        self.p = patch
        self.embed = nn.Conv3d(cin, dim, patch, stride=patch)
        self.pos = nn.Linear(3, dim)
        self.blocks = nn.ModuleList([TransolverBlock(dim, heads, slices) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.ConvTranspose3d(dim, cout, patch, stride=patch)

    def forward(self, x):
        h = self.embed(x)
        b, d, nz, ny, nx = h.shape
        zz, yy, xx = torch.meshgrid(*[torch.linspace(0, 1, s, device=x.device) for s in (nz, ny, nx)], indexing="ij")
        pos = torch.stack([zz, yy, xx], -1).reshape(1, -1, 3).to(h.dtype)
        t = h.flatten(2).transpose(1, 2) + self.pos(pos)
        for blk in self.blocks:
            t = blk(t, (nz, ny, nx))
        t = self.norm(t).transpose(1, 2).reshape(b, d, nz, ny, nx)
        return self.head(t)


# ---------------------------------------------------------------- F-FNO

class FactorizedSpectral(nn.Module):
    """Separable Fourier layer of F-FNO (Tran et al. 2023): one 1D spectral conv per axis, summed."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (width * width)
        self.w = nn.ParameterList([nn.Parameter(scale * torch.randn(width, width, m, dtype=torch.cfloat)) for m in modes])

    def forward(self, x):
        out = 0
        for ax, (m, w) in enumerate(zip(self.modes, self.w)):
            d = ax - 3  # -3, -2, -1 for z, y, x
            xt = x.float().movedim(d, -1)
            n = xt.shape[-1]
            xf = torch.fft.rfft(xt, dim=-1)[..., :m]  # (b, i, p, q, m)
            b, i, p, q, _ = xf.shape
            a = xf.permute(4, 0, 2, 3, 1).reshape(m, b * p * q, i)
            of = torch.bmm(a, w.permute(2, 0, 1)).view(m, b, p, q, -1).permute(1, 4, 2, 3, 0)
            out = out + torch.fft.irfft(of, n=n, dim=-1).movedim(-1, d)
        return out


class FFNO3D(nn.Module):
    def __init__(self, cin, cout, width=96, modes=(16, 32, 32), layers=8, pad=FNO_PAD):
        super().__init__()
        self.pad = pad
        self.lift = nn.Conv3d(cin + 3, width, 1)
        self.spec = nn.ModuleList([FactorizedSpectral(width, modes) for _ in range(layers)])
        self.ff = nn.ModuleList([nn.Sequential(nn.Conv3d(width, 2 * width, 1), nn.GELU(), nn.Conv3d(2 * width, width, 1))
                                 for _ in range(layers)])
        self.proj = nn.Sequential(nn.Conv3d(width, 2 * width, 1), nn.GELU(), nn.Conv3d(2 * width, cout, 1))

    def forward(self, x):
        nz, ny, nx = x.shape[-3:]
        h = F.pad(self.lift(torch.cat([x, coords(x)], 1)), (0, self.pad[2], 0, self.pad[1], 0, self.pad[0]))
        for s, f in zip(self.spec, self.ff):
            h = h + f(s(h).to(h.dtype))
        return self.proj(h[..., :nz, :ny, :nx])


# ---------------------------------------------------------------- Dilated ResNet

class DilResNet3D(nn.Module):
    """Dilated residual network of Stachenfeld et al. (2022): blocks of seven 3x3x3 convolutions with
    dilations 1, 2, 4, 8, 4, 2, 1 at full resolution."""

    def __init__(self, cin, cout, width=48, blocks=4, dil=(1, 2, 4, 8, 4, 2, 1)):
        super().__init__()
        self.enc = nn.Conv3d(cin, width, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.ModuleList([nn.Conv3d(width, width, 3, padding=d, dilation=d) for d in dil]) for _ in range(blocks)])
        self.dec = nn.Conv3d(width, cout, 3, padding=1)

    def forward(self, x):
        h = self.enc(x)
        for blk in self.blocks:
            r = h
            for c in blk:
                r = F.relu(c(r))
            h = h + r
        return self.dec(h)


# ---------------------------------------------------------------- FactFormer

class FactorizedAttention(nn.Module):
    """Axial factorized kernel of FactFormer (Li et al. 2023). For each axis, queries and keys come
    from features pooled over the other two axes; the three axial attention matrices are applied to
    the values in turn."""

    def __init__(self, dim, heads, grid):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.v = nn.Conv3d(dim, dim, 1)
        self.qk = nn.ModuleList([nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2 * dim)) for _ in range(3)])
        self.pos = nn.ParameterList([nn.Parameter(0.02 * torch.randn(n, dim)) for n in grid])
        self.out = nn.Conv3d(dim, dim, 1)

    def forward(self, x):
        b, d, nz, ny, nx = x.shape
        v = self.v(x).view(b, self.h, self.dh, nz, ny, nx)
        att = []
        for ax in range(3):
            other = tuple(a for a in (2, 3, 4) if a != ax + 2)
            f = x.mean(dim=other).transpose(1, 2) + self.pos[ax]  # (b, n_ax, d)
            q, k = self.qk[ax](f).chunk(2, -1)
            q = q.view(b, -1, self.h, self.dh).transpose(1, 2)
            k = k.view(b, -1, self.h, self.dh).transpose(1, 2)
            att.append(torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dh), -1))  # (b, h, n, n)
        v = torch.einsum("bhzw,bhdwyx->bhdzyx", att[0], v)
        v = torch.einsum("bhyw,bhdzwx->bhdzyx", att[1], v)
        v = torch.einsum("bhxw,bhdzyw->bhdzyx", att[2], v)
        return self.out(v.reshape(b, d, nz, ny, nx))


class ChannelNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.n = nn.GroupNorm(1, dim)

    def forward(self, x):
        return self.n(x)


class FactFormerBlock(nn.Module):
    def __init__(self, dim, heads, grid):
        super().__init__()
        self.n1, self.n2 = ChannelNorm(dim), ChannelNorm(dim)
        self.att = FactorizedAttention(dim, heads, grid)
        self.mlp = nn.Sequential(nn.Conv3d(dim, 2 * dim, 1), nn.GELU(), nn.Conv3d(2 * dim, dim, 1))

    def forward(self, x):
        x = x + self.att(self.n1(x))
        return x + self.mlp(self.n2(x))


class FactFormer3D(nn.Module):
    def __init__(self, cin, cout, dim=192, layers=8, heads=8, patch=2, grid=(32, 128, 128)):
        super().__init__()
        g = tuple(n // patch for n in grid)
        self.embed = nn.Conv3d(cin, dim, patch, stride=patch)
        self.blocks = nn.ModuleList([FactFormerBlock(dim, heads, g) for _ in range(layers)])
        self.norm = ChannelNorm(dim)
        self.head = nn.ConvTranspose3d(dim, cout, patch, stride=patch)

    def forward(self, x):
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


ARCHS = ("unet", "fno", "ffno", "dilresnet", "transolver", "factformer")


def build(name, cin, cout):
    if name == "unet":
        return UNet3D(cin, cout, width=48)
    if name == "fno":
        return FNO3D(cin, cout, width=32, modes=(6, 16, 16), layers=4)
    if name == "ffno":
        return FFNO3D(cin, cout, width=64, modes=(16, 32, 32), layers=6)
    if name == "dilresnet":
        return DilResNet3D(cin, cout, width=48, blocks=4)
    if name == "transolver":
        return Transolver3D(cin, cout, dim=256, layers=8, patch=2)
    if name == "factformer":
        return FactFormer3D(cin, cout, dim=192, layers=8)
    raise ValueError(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
