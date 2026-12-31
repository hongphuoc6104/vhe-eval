from pathlib import Path
import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_pkg.constants import (
    PHIKON_FILENAME,
    PHIKON_REPO_ID,
    PHIKON_SHA256,
    PHIKON_SIZE,
    EvalRefusedError,
)
from eval_pkg.io_utils import sha256_file, write_bytes_atomic
from eval_pkg.linear import SafeLinear


def ensure_phikon_weights(weights_dir, allow_download=True):
    root = Path(weights_dir) / "phikon_v2"
    target = root / PHIKON_FILENAME
    sidecar = root / (PHIKON_FILENAME + ".sha256")
    if target.is_file() and target.stat().st_size == PHIKON_SIZE:
        if sidecar.is_file() and sidecar.read_text(encoding="utf-8").strip().split()[:1] == [PHIKON_SHA256]:
            return target
        digest = sha256_file(target)
        if digest == PHIKON_SHA256:
            write_bytes_atomic(sidecar, (digest + "\n").encode("utf-8"))
            return target
        raise EvalRefusedError("Phikon-v2 sha256 mismatch in cached weights")
    if not allow_download:
        raise EvalRefusedError("Phikon-v2 weights not found locally and download is disabled")
    from huggingface_hub import hf_hub_download

    root.mkdir(parents=True, exist_ok=True)
    fetched = Path(
        hf_hub_download(
            repo_id=PHIKON_REPO_ID,
            filename=PHIKON_FILENAME,
            local_dir=str(root),
        )
    )
    if fetched.resolve() != target.resolve():
        shutil.copyfile(fetched, target)
    digest = sha256_file(target)
    if target.stat().st_size != PHIKON_SIZE or digest != PHIKON_SHA256:
        target.unlink(missing_ok=True)
        raise EvalRefusedError("Phikon-v2 sha256 mismatch after download")
    write_bytes_atomic(sidecar, (digest + "\n").encode("utf-8"))
    return target


class _Dinov2PatchEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 1024, kernel_size=16, stride=16)

    def forward(self, x):
        return self.projection(x).flatten(2).transpose(1, 2)


class _Dinov2Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.empty(1, 1, 1024))
        self.mask_token = nn.Parameter(torch.empty(1, 1024))
        self.patch_embeddings = _Dinov2PatchEmbeddings()
        self.position_embeddings = nn.Parameter(torch.empty(1, 197, 1024))

    def forward(self, x):
        b = x.shape[0]
        patches = self.patch_embeddings(x)
        cls = self.cls_token.expand(b, -1, -1)
        return torch.cat((cls, patches), dim=1) + self.position_embeddings


class _Dinov2SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = SafeLinear(1024, 1024)
        self.key = SafeLinear(1024, 1024)
        self.value = SafeLinear(1024, 1024)

    def forward(self, x):
        b, n, _ = x.shape
        q = self.query(x).view(b, n, 16, 64).transpose(1, 2)
        k = self.key(x).view(b, n, 16, 64).transpose(1, 2)
        v = self.value(x).view(b, n, 16, 64).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        return attn.transpose(1, 2).reshape(b, n, 1024)


class _Dinov2SelfOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = SafeLinear(1024, 1024)

    def forward(self, x):
        return self.dense(x)


class _Dinov2Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = _Dinov2SelfAttention()
        self.output = _Dinov2SelfOutput()

    def forward(self, x):
        return self.output(self.attention(x))


class _Dinov2LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.empty(1024))

    def forward(self, x):
        return x * self.lambda1


class _Dinov2MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = SafeLinear(1024, 4096)
        self.fc2 = SafeLinear(4096, 1024)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="none"))


class _Dinov2Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(1024, eps=1e-6)
        self.attention = _Dinov2Attention()
        self.layer_scale1 = _Dinov2LayerScale()
        self.norm2 = nn.LayerNorm(1024, eps=1e-6)
        self.mlp = _Dinov2MLP()
        self.layer_scale2 = _Dinov2LayerScale()

    def forward(self, x):
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        x = x + self.layer_scale2(self.mlp(self.norm2(x)))
        return x


class _Dinov2Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList([_Dinov2Layer() for _ in range(24)])

    def forward(self, x):
        for block in self.layer:
            x = block(x)
        return x


class PhikonV2Extractor(nn.Module):
    def __init__(self, weights_path, device):
        super().__init__()
        from safetensors.torch import load_file

        self.embeddings = _Dinov2Embeddings()
        self.encoder = _Dinov2Encoder()
        self.layernorm = nn.LayerNorm(1024, eps=1e-6)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))
        state = load_file(str(weights_path), device="cpu")
        params = dict(self.named_parameters())
        extra = set(state.keys()) - set(params.keys())
        missing = set(params.keys()) - set(state.keys())
        if extra or missing:
            raise EvalRefusedError(f"Phikon-v2 weight keys mismatch: extra={len(extra)} missing={len(missing)}")
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(state[name].float())
        self.to(device).eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.loaded_source = f"phikon_v2:{Path(weights_path).name}"

    @torch.no_grad()
    def forward(self, x01):
        x = F.interpolate(x01.float(), size=(224, 224), mode="bilinear", align_corners=False)
        xn = (x - self.mean) / self.std
        h = self.embeddings(xn)
        h = self.encoder(h)
        h = self.layernorm(h)
        return h[:, 0, :].float().cpu()


class InceptionV3Extractor(nn.Module):
    def __init__(self, device, allow_download=True):
        super().__init__()
        from torchvision import models as tv_models

        hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
        cached = sorted(hub_dir.glob("inception_v3_google-*.pth")) if hub_dir.is_dir() else []
        if allow_download:
            inc = tv_models.inception_v3(weights=tv_models.Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
            self.loaded_source = "inception_v3:IMAGENET1K_V1"
        elif cached:
            inc = tv_models.inception_v3(weights=None, aux_logits=True, init_weights=False)
            state = torch.load(cached[0], map_location="cpu", weights_only=True)
            inc.load_state_dict(state, strict=False)
            self.loaded_source = f"inception_v3_cached:{cached[0].name}"
        else:
            raise EvalRefusedError("Inception-v3 weights not found locally and download is disabled")
        inc.fc = nn.Identity()
        self.inception = inc.float().to(device).eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x01):
        x_inc = F.interpolate(x01.float(), size=(299, 299), mode="bilinear", align_corners=False)
        xn = (x_inc - 0.5) / 0.5
        out = self.inception(xn)
        if hasattr(out, "logits"):
            out = out.logits
        return out.reshape(out.shape[0], -1).float().cpu()


def load_feature_extractor(name, device, weights_dir="./weights", allow_download=True):
    key = str(name).lower()
    if key == "phikon_v2":
        weights_path = ensure_phikon_weights(weights_dir, allow_download=allow_download)
        return PhikonV2Extractor(weights_path, device=device)
    if key == "inception_v3":
        return InceptionV3Extractor(device=device, allow_download=allow_download)
    raise EvalRefusedError(f"unsupported feature extractor: {name}")
