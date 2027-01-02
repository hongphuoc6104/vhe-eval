import torch
import torch.nn as nn

from eval_pkg.constants import EvalRefusedError
from eval_pkg.metrics import gaussian_blur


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
        if str(raw["stage"]) != "step3_match":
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
