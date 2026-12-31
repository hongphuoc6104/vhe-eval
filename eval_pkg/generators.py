import functools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_pkg.constants import EvalRefusedError


def _binomial_filter(weights):
    a = np.asarray(weights, dtype=np.float32)
    filt = torch.from_numpy(np.outer(a, a))
    return filt / torch.sum(filt)


class BlurPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        self.channels = channels
        self.register_buffer("filt", (k[:, None] * k[None, :] / 16.0)[None, None].repeat(channels, 1, 1, 1))
        self.pad = nn.ReflectionPad2d(1)

    def forward(self, x):
        return F.conv2d(self.pad(x), self.filt.to(dtype=x.dtype), stride=2, groups=self.channels)


class ProposedResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x):
        return x + self.body(x)


class ProposedUpBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(cin, cout, 3, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False))


def _proposed_down(cin, cout):
    return [
        BlurPool(cin),
        nn.Conv2d(cin, cout, 3, padding=1, padding_mode="reflect", bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(True),
    ]


class ProposedResnetGenerator(nn.Module):
    def __init__(self, ngf=64, n_blocks=9):
        super().__init__()
        head = [nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7, bias=False), nn.BatchNorm2d(ngf), nn.ReLU(True)]
        encoder = head + _proposed_down(ngf, ngf * 2) + _proposed_down(ngf * 2, ngf * 4)
        self.model = nn.Sequential(
            *encoder,
            *(ProposedResBlock(ngf * 4) for _ in range(n_blocks)),
            ProposedUpBlock(ngf * 4, ngf * 2),
            ProposedUpBlock(ngf * 2, ngf),
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, 3, 7),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.model(x)


class CutDownsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        filt = _binomial_filter([1.0, 2.0, 1.0])
        self.register_buffer("filt", filt[None, None, :, :].repeat((channels, 1, 1, 1)))
        self.pad = nn.ReflectionPad2d([1, 1, 1, 1])

    def forward(self, inp):
        return F.conv2d(self.pad(inp), self.filt, stride=2, groups=inp.shape[1])


class CutUpsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        filt = _binomial_filter([1.0, 3.0, 3.0, 1.0]) * 4.0
        self.register_buffer("filt", filt[None, None, :, :].repeat((channels, 1, 1, 1)))
        self.pad = nn.ReplicationPad2d([1, 1, 1, 1])

    def forward(self, inp):
        out = F.conv_transpose2d(self.pad(inp), self.filt, stride=2, padding=2, groups=inp.shape[1])[:, :, 1:, 1:]
        return out[:, :, :-1, :-1].contiguous()


class CutResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        norm = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            norm(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            norm(dim),
        )

    def forward(self, x):
        return x + self.conv_block(x)


class CutResnetGenerator(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=9):
        super().__init__()
        norm = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7),
            norm(ngf),
            nn.ReLU(True),
        ]
        for mult in (1, 2):
            layers += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, padding=1),
                norm(ngf * mult * 2),
                nn.ReLU(True),
                CutDownsample(ngf * mult * 2),
            ]
        layers += [CutResnetBlock(ngf * 4) for _ in range(n_blocks)]
        for mult in (4, 2):
            layers += [
                CutUpsample(ngf * mult),
                nn.Conv2d(ngf * mult, ngf * mult // 2, kernel_size=3, padding=1),
                norm(ngf * mult // 2),
                nn.ReLU(True),
            ]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, kernel_size=7), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class CycleGANResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        norm = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=True),
            norm(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=True),
            norm(dim),
        )

    def forward(self, x):
        return x + self.conv_block(x)


class CycleGANResnetGenerator(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=9):
        super().__init__()
        norm = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=True),
            norm(ngf),
            nn.ReLU(True),
        ]
        for i in range(2):
            mult = 2 ** i
            layers += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=True),
                norm(ngf * mult * 2),
                nn.ReLU(True),
            ]
        mult = 4
        for _ in range(n_blocks):
            layers += [CycleGANResnetBlock(ngf * mult)]
        for i in range(2):
            mult = 2 ** (2 - i)
            layers += [
                nn.ConvTranspose2d(ngf * mult, mult * ngf // 2, kernel_size=3, stride=2, padding=1, output_padding=1, bias=True),
                norm(mult * ngf // 2),
                nn.ReLU(True),
            ]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def build_generator(arch):
    key = str(arch).lower()
    if key == "proposed":
        return ProposedResnetGenerator(ngf=64, n_blocks=9)
    if key in ("cut", "gcgan"):
        return CutResnetGenerator(input_nc=3, output_nc=3, ngf=64, n_blocks=9)
    if key == "cyclegan":
        return CycleGANResnetGenerator(input_nc=3, output_nc=3, ngf=64, n_blocks=9)
    raise EvalRefusedError(f"unsupported generator architecture: {arch}")


def load_generator(arch, ckpt_path, device):
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "G_ema" in raw and isinstance(raw["G_ema"], dict):
        state = raw["G_ema"]
    elif isinstance(raw, dict):
        state = raw
    else:
        raise EvalRefusedError(f"unexpected checkpoint format in {ckpt_path}")
    cleaned = {str(k).removeprefix("module."): v for k, v in state.items()}
    model = build_generator(arch)
    model.load_state_dict(cleaned, strict=True)
    for tensor in model.state_dict().values():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise EvalRefusedError(f"checkpoint contains non-finite weights: {ckpt_path}")
    model = model.float().to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
