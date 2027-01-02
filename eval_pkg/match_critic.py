import numpy as np
import torch
import torch.nn as nn

from eval_pkg.constants import EvalRefusedError
from eval_pkg.metrics import gaussian_blur

D4_NAMES = (
    "rot0",
    "rot90",
    "rot180",
    "rot270",
    "flip_rot0",
    "flip_rot90",
    "flip_rot180",
    "flip_rot270",
)
_D4_INDEX = {name: idx for idx, name in enumerate(D4_NAMES)}
ALLOWED_CRITIC_STAGES = ("detector",)


def _parse_d4_index(transform):
    if isinstance(transform, str):
        if transform not in _D4_INDEX:
            raise ValueError(f"unknown D4 transform: {transform!r}")
        return _D4_INDEX[transform]
    if isinstance(transform, (int, np.integer)) and not isinstance(transform, bool):
        idx = int(transform)
        if 0 <= idx < 8:
            return idx
    raise ValueError(f"invalid D4 transform index: {transform!r}")


def d4_apply(x, transform, dims=(-2, -1)):
    idx = _parse_d4_index(transform)
    flip = idx >= 4
    k = idx % 4
    d0, d1 = int(dims[0]), int(dims[1])
    if isinstance(x, torch.Tensor):
        out = x.flip(d1) if flip else x
        if k:
            out = torch.rot90(out, k, (d0, d1))
        return out.contiguous()
    arr = np.asarray(x)
    out = np.flip(arr, axis=d1) if flip else arr
    if k:
        out = np.rot90(out, k=k, axes=(d0, d1))
    return np.ascontiguousarray(out)


def d4_inverse(x, transform, dims=(-2, -1)):
    idx = _parse_d4_index(transform)
    flip = idx >= 4
    k = (-idx) % 4
    d0, d1 = int(dims[0]), int(dims[1])
    if isinstance(x, torch.Tensor):
        out = torch.rot90(x, k, (d0, d1)) if k else x
        if flip:
            out = out.flip(d1)
        return out.contiguous()
    arr = np.asarray(x)
    out = np.rot90(arr, k=k, axes=(d0, d1)) if k else arr
    if flip:
        out = np.flip(out, axis=d1)
    return np.ascontiguousarray(out)


def _make_encoder(cin):
    sn = nn.utils.spectral_norm
    return nn.Sequential(
        sn(nn.Conv2d(cin, 32, 4, 2, 1)),
        nn.LeakyReLU(0.2),
        sn(nn.Conv2d(32, 64, 4, 2, 1)),
        nn.LeakyReLU(0.2),
        sn(nn.Conv2d(64, 128, 4, 2, 1)),
        nn.LeakyReLU(0.2),
        sn(nn.Conv2d(128, 128, 3, 1, 1)),
    )


class MatchCritic(nn.Module):
    def __init__(self):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.source_encoder = _make_encoder(2)
        self.output_encoder = _make_encoder(3)
        self.head = nn.Sequential(
            sn(nn.Conv2d(512, 128, 1)),
            nn.LeakyReLU(0.2),
            sn(nn.Conv2d(128, 128, 3, 1, 1)),
            nn.LeakyReLU(0.2),
            sn(nn.Conv2d(128, 128, 3, 1, 1)),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 3, 1, 1),
        )

    def forward(self, source, output):
        a = self.source_encoder(source.float().contiguous())
        b = self.output_encoder(output.float().contiguous())
        feat = torch.cat([a, b, (a - b).abs(), a * b], dim=1).contiguous()
        return self.head(feat)


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


def tho_to_intensity(x):
    x01 = ((x.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    w = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=x.device).view(1, 3, 1, 1)
    return (x01 * w).sum(dim=1, keepdim=True).contiguous()


def source_repr(intensity, sign=1.0):
    x = intensity.float().clamp(0.0, 1.0)
    if x.ndim == 3:
        x = x.unsqueeze(1)
    x = x.contiguous()
    d1 = gaussian_blur(x, 1.2) - gaussian_blur(x, 5.0)
    d2 = gaussian_blur(x, 3.0) - gaussian_blur(x, 10.0)
    eps = (2.0 / 255.0) ** 2
    n1 = d1 / torch.sqrt(gaussian_blur((d1 * d1).contiguous(), 10.0).clamp(min=0.0) + eps)
    n2 = d2 / torch.sqrt(gaussian_blur((d2 * d2).contiguous(), 10.0).clamp(min=0.0) + eps)
    s = torch.cat([n1, n2], dim=1)
    if isinstance(sign, torch.Tensor):
        sg = sign.to(device=s.device, dtype=torch.float32)
        if sg.ndim == 1:
            sg = sg.view(-1, 1, 1, 1)
        s = s * sg
    elif float(sign) != 1.0:
        s = s * float(sign)
    return s.contiguous()


def tho_source_repr(x, sign=1.0):
    return source_repr(tho_to_intensity(x), sign=sign)


def load_match_critic(ckpt_path, device):
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "stage" in raw and raw["stage"] is not None:
        if str(raw["stage"]) not in ALLOWED_CRITIC_STAGES:
            raise EvalRefusedError(f"unexpected critic checkpoint stage {raw['stage']!r} in {ckpt_path}")
    if isinstance(raw, dict) and "critic" in raw and isinstance(raw["critic"], dict):
        state = raw["critic"]
    elif isinstance(raw, dict):
        state = raw
    else:
        raise EvalRefusedError(f"unexpected critic checkpoint format in {ckpt_path}")
    cleaned = {str(k).removeprefix("module."): v for k, v in state.items()}
    model = MatchCritic()
    model.load_state_dict(cleaned, strict=True)
    for tensor in model.state_dict().values():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise EvalRefusedError(f"critic checkpoint contains non-finite weights: {ckpt_path}")
    model = model.float().to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
