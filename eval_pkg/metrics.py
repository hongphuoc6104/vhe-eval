import math

import numpy as np
import torch
import torch.nn.functional as F

from eval_pkg.constants import RUIFROK_HE_DAB, SEED, STABILITY_KEYS


def gaussian_blur(t, sigma):
    r = int(3.0 * sigma + 0.5)
    grid = torch.arange(-r, r + 1, dtype=torch.float32, device=t.device)
    k = torch.exp(-(grid * grid) / (2.0 * sigma * sigma))
    k = k / k.sum()
    c = t.shape[1]
    mode = "reflect" if (t.shape[-2] > r and t.shape[-1] > r) else "replicate"
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode=mode), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(t, (0, 0, r, r), mode=mode), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def hem_channel(y, inv_m):
    y01 = ((y.float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(min=1.0 / 255.0)
    return torch.einsum("bchw,cd->bdhw", -torch.log(y01), inv_m)[:, :1]


def luma_channel(y):
    w = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=y.device).view(1, 3, 1, 1)
    return (y.float() * w).sum(dim=1, keepdim=True)


def spatial_corr(p, q, border):
    if border > 0 and p.shape[-2] > 2 * border and p.shape[-1] > 2 * border:
        p = p[..., border:-border, border:-border]
        q = q[..., border:-border, border:-border]
    pf = p.flatten(1)
    qf = q.flatten(1)
    pf = pf - pf.mean(dim=1, keepdim=True)
    qf = qf - qf.mean(dim=1, keepdim=True)
    c = (pf * qf).sum(dim=1) / (pf.norm(dim=1) * qf.norm(dim=1) + 1e-8)
    return c.detach().cpu().numpy()


def compute_stability(g, tho_u8, device, bs=8, border=24):
    inv_np = np.linalg.inv(np.asarray(RUIFROK_HE_DAB, dtype=np.float64)).astype(np.float32)
    inv_m = torch.from_numpy(inv_np).to(device)
    gen_rng = torch.Generator(device="cpu")
    gen_rng.manual_seed(0)

    def band(t):
        return gaussian_blur(t, 1.2) - gaussian_blur(t, 5.0)

    def coarse(t):
        return gaussian_blur(t, 5.0) - gaussian_blur(t, 24.0)

    buckets = {k: [] for k in STABILITY_KEYS}
    with torch.no_grad():
        for i in range(0, len(tho_u8), bs):
            batch_u8 = np.stack(tho_u8[i : i + bs], axis=0)
            x_cpu = (torch.from_numpy(batch_u8).float() / 127.5 - 1.0).permute(0, 3, 1, 2).contiguous()
            nz_cpu = torch.randn(x_cpu.shape, generator=gen_rng, dtype=torch.float32) * (4.0 / 127.5)
            x = x_cpu.to(device)
            nz = nz_cpu.to(device)
            y = g(x)
            y_hb = band(hem_channel(y, inv_m))
            y_lc = coarse(luma_channel(y))
            x_lb = band(luma_channel(x))
            x_lc = coarse(luma_channel(x))
            buckets["in_fine"].append(spatial_corr(x_lb, band(luma_channel(y)), border))
            buckets["in_coarse"].append(spatial_corr(x_lc, y_lc, border))
            transforms = (
                ("rot90", lambda t: torch.rot90(t, 1, (2, 3)).contiguous(), lambda t: torch.rot90(t, -1, (2, 3)).contiguous()),
                ("flip", lambda t: t.flip(3).contiguous(), lambda t: t.flip(3).contiguous()),
                ("shift2", lambda t: torch.roll(t, (2, 2), (2, 3)).contiguous(), lambda t: torch.roll(t, (-2, -2), (2, 3)).contiguous()),
                ("noise", lambda t: t + nz, lambda t: t),
            )
            for tname, fwd, inv in transforms:
                z = inv(g(fwd(x)))
                buckets[f"nuc_{tname}"].append(spatial_corr(y_hb, band(hem_channel(z, inv_m)), border))
                buckets[f"coarse_{tname}"].append(spatial_corr(y_lc, coarse(luma_channel(z)), border))

    summary = {}
    stats = {}
    per_crop = {}
    for k in STABILITY_KEYS:
        vals = np.concatenate(buckets[k], axis=0).astype(np.float64)
        fin = vals[np.isfinite(vals)]
        summary[k] = round(float(fin.mean()), 6) if fin.size else None
        stats[k] = {
            "mean": round(float(fin.mean()), 6) if fin.size else None,
            "median": round(float(np.median(fin)), 6) if fin.size else None,
            "std": round(float(fin.std(ddof=1)), 6) if fin.size > 1 else None,
            "n_finite": int(fin.size),
            "n_total": int(vals.size),
        }
        per_crop[k] = [float(v) if math.isfinite(float(v)) else None for v in vals]
    return {
        "n_crops": len(tho_u8),
        "border": int(border),
        "noise_sigma_u8": 4.0,
        "noise_seed": 0,
        "summary": summary,
        "stats": stats,
    }, per_crop


def kid_bootstrap_ci(f1, f2, n_boot=1000, sub_size=None, seed=SEED, device=None):
    x = f1.detach().cpu().numpy().astype(np.float64, copy=False) if isinstance(f1, torch.Tensor) else np.asarray(f1, dtype=np.float64)
    y = f2.detach().cpu().numpy().astype(np.float64, copy=False) if isinstance(f2, torch.Tensor) else np.asarray(f2, dtype=np.float64)
    n1, d = int(x.shape[0]), int(x.shape[1])
    n2 = int(y.shape[0])
    m = min(n1, n2) if sub_size is None or int(sub_size) <= 0 else min(int(sub_size), n1, n2)
    if m < 2 or d < 1:
        return {"kid": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": int(m), "n_boot": int(n_boot)}
    kxx = (x @ x.T / float(d) + 1.0) ** 3
    kyy = (y @ y.T / float(d) + 1.0) ** 3
    kxy = (x @ y.T / float(d) + 1.0) ** 3
    point = float(
        (kxx.sum() - np.trace(kxx)) / float(n1 * (n1 - 1))
        + (kyy.sum() - np.trace(kyy)) / float(n2 * (n2 - 1))
        - 2.0 * kxy.mean()
    )
    rng = np.random.default_rng(seed)
    vals = np.empty(int(n_boot), dtype=np.float64)
    denom = float(m * (m - 1))
    for bi in range(int(n_boot)):
        i1 = rng.integers(0, n1, size=m)
        i2 = rng.integers(0, n2, size=m)
        kx = kxx[np.ix_(i1, i1)]
        ky = kyy[np.ix_(i2, i2)]
        k12 = kxy[np.ix_(i1, i2)]
        vals[bi] = (kx.sum() - np.trace(kx)) / denom + (ky.sum() - np.trace(ky)) / denom - 2.0 * k12.mean()
    return {
        "kid": point,
        "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "n": int(m),
        "n_boot": int(n_boot),
    }


def extract_all_features(imgs_u8, extractor, device, bs=32):
    feats = []
    for i in range(0, len(imgs_u8), bs):
        batch = np.stack([im.astype(np.float32) / 255.0 for im in imgs_u8[i : i + bs]], axis=0)
        t = torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).to(device)
        with torch.no_grad():
            f = extractor(t).detach().cpu().float()
        feats.append(f)
    return torch.cat(feats, dim=0)


def run_generator_on_crops(g, tho_u8, device, bs=8):
    outs = []
    for i in range(0, len(tho_u8), bs):
        batch = np.stack([im.astype(np.float32) / 255.0 for im in tho_u8[i : i + bs]], axis=0)
        t = torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).to(device) * 2.0 - 1.0
        with torch.no_grad():
            pred = g(t).clamp(-1.0, 1.0)
        pred_u8 = ((pred * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for j in range(pred_u8.shape[0]):
            outs.append(pred_u8[j])
    return outs
