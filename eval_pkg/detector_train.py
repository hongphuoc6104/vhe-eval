import argparse
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_pkg.constants import NUM_FOLDS, RUIFROK_HE_DAB, SEED, EvalRefusedError
from eval_pkg.detector_audit import CELL_STRIDE, refuse_test_bank_path
from eval_pkg.io_utils import device_label, pick_eval_device, redact_text, utc_now, write_json
from eval_pkg.match_critic import MatchCritic, d4_apply, source_repr
from eval_pkg.metrics import gaussian_blur
from eval_pkg.photometry import compute_adaptive_tissue_glass_masks

DETECTOR_TRAIN_SCHEMA = "detector_train_v1"
DETECTOR_LR = 1e-4
DETECTOR_BETAS = (0.5, 0.999)
DETECTOR_MIN_LEARN_STEPS = 2000
DETECTOR_MAX_FINAL_LOSS = 0.5

CRITIC_SEED_OFFSET = 918273
SOURCE_EPS = 2.0 / 255.0
SOURCE_NOISE_STD = 2.0 / 255.0
PERTURB_NOISE_STD = 4.0 / 255.0
RGB_DIFF_THRESH = 4.0 / 255.0
H_DIFF_THRESH = 0.05
MIN_WEIGHT_SUM = 1e-3
MIN_H_VISIBILITY = 0.2
EDIT_KINDS = ("splice", "roll", "erase_h", "add_h", "wrong_source")

_RUIFROK = np.asarray(RUIFROK_HE_DAB, dtype=np.float64)
HE_TO_OD = torch.from_numpy(_RUIFROK.astype(np.float32))
OD_TO_HE = torch.from_numpy(np.linalg.inv(_RUIFROK).astype(np.float32))


def init_weights(module, gain=0.02):
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.normal_(getattr(m, "weight_orig", m.weight), 0.0, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, gain)
            nn.init.zeros_(m.bias)


def new_critic_generator(seed):
    return torch.Generator(device="cpu").manual_seed(int(seed) + CRITIC_SEED_OFFSET)


def build_critic(seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed) + CRITIC_SEED_OFFSET)
        critic = MatchCritic()
        init_weights(critic)
    return critic.float().to(device)


def random_signs(batch, generator, device):
    bits = torch.randint(0, 2, (batch,), generator=generator, dtype=torch.float32)
    return (bits * 2.0 - 1.0).to(device)


def source_from_intensity(intensity, sign=None):
    return source_repr(intensity, sign=1.0 if sign is None else sign)


def rgb_to_conc(y):
    y01 = ((y.float() + 1.0) * 0.5).clamp(1.0 / 255.0, 1.0)
    od = -torch.log(y01)
    return torch.matmul(od.permute(0, 2, 3, 1).contiguous(), OD_TO_HE.to(y.device))


def clamped_conc(y):
    c = rgb_to_conc(y)
    return torch.stack([c[..., 0].clamp_min(0.0), c[..., 1].clamp_min(0.0), c[..., 2]], dim=-1)


def conc_to_rgb(c):
    od = torch.matmul(c.contiguous(), HE_TO_OD.to(c.device))
    y01 = torch.exp(-od).clamp(0.0, 1.0)
    return (y01.permute(0, 3, 1, 2) * 2.0 - 1.0).contiguous()


def render_from_conc(c_h, c_e, generator, device):
    b = c_h.shape[0]
    h_on = (torch.rand((b, 1, 1, 1), generator=generator) >= 0.5).float()
    a_h = (h_on * torch.rand((b, 1, 1, 1), generator=generator)).to(device)
    a_e = (0.5 + torch.rand((b, 1, 1, 1), generator=generator)).to(device)
    sigma = float(0.3 + 1.2 * torch.rand((), generator=generator).item())
    intensity = torch.exp(-(a_h * c_h.unsqueeze(1) + a_e * c_e.unsqueeze(1))).contiguous()
    intensity = gaussian_blur(intensity, sigma)
    noise = (torch.randn(intensity.shape, generator=generator, dtype=torch.float32) * SOURCE_NOISE_STD).to(device)
    return (intensity + noise).clamp(0.0, 1.0).contiguous(), a_h.flatten()


def render_pseudo_source(y, generator, sign=None):
    c = clamped_conc(y)
    intensity, _ = render_from_conc(c[..., 0], c[..., 1], generator, y.device)
    return source_from_intensity(intensity, sign)


def perturb(output, generator):
    out = (output.float() + 1.0) * 0.5
    noise = (torch.randn(out.shape, generator=generator, dtype=torch.float32) * PERTURB_NOISE_STD).to(out.device)
    sigma = float(0.3 + 0.7 * torch.rand((), generator=generator).item())
    out = gaussian_blur((out + noise).clamp(0.0, 1.0).contiguous(), sigma)
    return (out * 2.0 - 1.0).contiguous()


@torch.no_grad()
def glass_and_tissue(x):
    x01 = ((x.float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
    mask_dev = x01.device if x01.device.type == "cuda" else torch.device("cpu")
    g, t = compute_adaptive_tissue_glass_masks(x01.to(mask_dev).contiguous())
    return g.to(x.device).contiguous(), t.to(x.device).contiguous()


def sample_ellipse_mask(h, w, tissue_hw, generator, device):
    scale = min(h, w) / 384.0
    d_min = max(4.0, 24.0 * scale)
    d_max = max(d_min + 1.0, 128.0 * scale)
    rx = float(0.5 * (d_min + (d_max - d_min) * torch.rand((), generator=generator).item()))
    ry = float(0.5 * (d_min + (d_max - d_min) * torch.rand((), generator=generator).item()))
    angle = float(math.pi * torch.rand((), generator=generator).item())
    pts = torch.nonzero(tissue_hw.detach().cpu() > 0.5, as_tuple=False)
    if pts.numel() > 0:
        pick = int(torch.randint(0, pts.shape[0], (1,), generator=generator).item())
        cy = float(pts[pick, 0].item())
        cx = float(pts[pick, 1].item())
    else:
        cy = float(torch.rand((), generator=generator).item() * max(1, h - 1))
        cx = float(torch.rand((), generator=generator).item() * max(1, w - 1))
    fw = max(3.0, 0.25 * min(rx, ry))
    yy = torch.arange(h, dtype=torch.float32).view(h, 1) - cy
    xx = torch.arange(w, dtype=torch.float32).view(1, w) - cx
    cos_t = math.cos(angle)
    sin_t = math.sin(angle)
    u = xx * cos_t + yy * sin_t
    v = -xx * sin_t + yy * cos_t
    dist = torch.sqrt((u / rx) ** 2 + (v / ry) ** 2 + 1e-12)
    sdf = (1.0 - dist) * min(rx, ry)
    m = ((sdf + fw * 0.5) / fw).clamp(0.0, 1.0)
    m = m * m * (3.0 - 2.0 * m)
    return m.unsqueeze(0).to(device).contiguous()


def choose_anchor_kinds(batch, generator):
    if batch == 1:
        return ["clean" if int(torch.randint(0, 2, (1,), generator=generator).item()) == 0 else "sham"]
    n_safe = (batch + 1) // 2
    kinds = ["clean" if i % 2 == 0 else "sham" for i in range(n_safe)]
    for _ in range(batch - n_safe):
        kinds.append(EDIT_KINDS[int(torch.randint(0, len(EDIT_KINDS), (1,), generator=generator).item())])
    order = torch.randperm(batch, generator=generator).tolist()
    return [kinds[idx] for idx in order]


def apply_masked_anchor(kind, idx, other, y_rt, c_all, mask, generator):
    base = y_rt[idx]
    cov = F.avg_pool2d(mask.unsqueeze(0).contiguous(), CELL_STRIDE, stride=CELL_STRIDE)[0]
    if kind == "sham":
        jh = float(0.95 + 0.10 * torch.rand((), generator=generator).item())
        je = float(0.95 + 0.10 * torch.rand((), generator=generator).item())
        c_alt = c_all[idx : idx + 1].clone()
        c_alt[..., 0] = c_alt[..., 0] * jh
        c_alt[..., 1] = c_alt[..., 1] * je
        out = mask * conc_to_rgb(c_alt)[0] + (1.0 - mask) * base
        return out.contiguous(), torch.zeros_like(cov), torch.ones_like(cov)
    if kind == "splice":
        out = mask * y_rt[other] + (1.0 - mask) * base
        diff = (out - base).abs().mean(0, keepdim=True) * 0.5
        changed = F.avg_pool2d(diff.unsqueeze(0).contiguous(), CELL_STRIDE, stride=CELL_STRIDE)[0] > RGB_DIFF_THRESH
    elif kind == "roll":
        dist = float(torch.randint(12, 33, (1,), generator=generator).item())
        ang = float(2.0 * math.pi * torch.rand((), generator=generator).item())
        dy = int(round(dist * math.sin(ang)))
        dx = int(round(dist * math.cos(ang)))
        rolled = torch.roll(base, shifts=(dy, dx), dims=(-2, -1)).contiguous()
        out = mask * rolled + (1.0 - mask) * base
        diff = (out - base).abs().mean(0, keepdim=True) * 0.5
        changed = F.avg_pool2d(diff.unsqueeze(0).contiguous(), CELL_STRIDE, stride=CELL_STRIDE)[0] > RGB_DIFF_THRESH
    elif kind == "erase_h":
        c_alt = c_all[idx : idx + 1].clone()
        c_alt[..., 0] = c_alt[..., 0] * 0.1
        out = mask * conc_to_rgb(c_alt)[0] + (1.0 - mask) * base
        dh = mask * (c_all[idx, ..., 0] - c_alt[0, ..., 0]).abs().unsqueeze(0)
        changed = F.avg_pool2d(dh.unsqueeze(0).contiguous(), CELL_STRIDE, stride=CELL_STRIDE)[0] > H_DIFF_THRESH
    elif kind == "add_h":
        c_alt = c_all[idx : idx + 1].clone()
        c_alt[..., 0] = torch.maximum(c_alt[..., 0], c_all[other : other + 1, ..., 0])
        out = mask * conc_to_rgb(c_alt)[0] + (1.0 - mask) * base
        dh = mask * (c_alt[0, ..., 0] - c_all[idx, ..., 0]).abs().unsqueeze(0)
        changed = F.avg_pool2d(dh.unsqueeze(0).contiguous(), CELL_STRIDE, stride=CELL_STRIDE)[0] > H_DIFF_THRESH
    else:
        raise ValueError(f"Unknown anchor kind: {kind!r}.")
    positive = (cov >= 0.25) & changed
    target = positive.float()
    valid = ((cov == 0.0) | positive).float()
    return out.contiguous(), target.contiguous(), valid.contiguous()


def make_anchors(y, generator, kinds=None, sign=None, return_details=False):
    y = y.float().contiguous()
    b, _, h, w = y.shape
    device = y.device
    c_all = clamped_conc(y)
    y_rt = conc_to_rgb(c_all)
    intensity, h_visibility = render_from_conc(c_all[..., 0], c_all[..., 1], generator, device)
    if sign is None:
        sign = random_signs(b, generator, device)
    sources = source_from_intensity(intensity, sign)
    tissue = glass_and_tissue(y)[1]
    weight = F.avg_pool2d(tissue.contiguous(), CELL_STRIDE, stride=CELL_STRIDE)
    if kinds is None:
        kinds = choose_anchor_kinds(b, generator)
    src_list, out_list, tgt_list, val_list, mask_list = [], [], [], [], []
    zero_mask = torch.zeros((1, h, w), device=device, dtype=torch.float32)
    gh, gw = h // CELL_STRIDE, w // CELL_STRIDE
    for i, kind in enumerate(kinds):
        if b >= 2:
            shift = int(torch.randint(1, b, (1,), generator=generator).item())
            other = (i + shift) % b
        else:
            if kind in ("splice", "add_h", "wrong_source"):
                raise ValueError(f"Anchor kind {kind!r} requires batch size >= 2.")
            other = i
        if kind == "clean":
            src_list.append(sources[i])
            out_list.append(y_rt[i])
            tgt_list.append(torch.zeros((1, gh, gw), device=device, dtype=torch.float32))
            val_list.append(torch.ones((1, gh, gw), device=device, dtype=torch.float32))
            mask_list.append(zero_mask)
        elif kind == "wrong_source":
            src_list.append(sources[other])
            out_list.append(y_rt[i])
            tgt_list.append(torch.ones((1, gh, gw), device=device, dtype=torch.float32))
            val_list.append(torch.ones((1, gh, gw), device=device, dtype=torch.float32))
            mask_list.append(torch.ones((1, h, w), device=device, dtype=torch.float32))
        else:
            mask = sample_ellipse_mask(h, w, tissue[i, 0], generator, device)
            out_i, tgt_i, val_i = apply_masked_anchor(kind, i, other, y_rt, c_all, mask, generator)
            if kind in ("erase_h", "add_h") and float(h_visibility[i]) < MIN_H_VISIBILITY:
                val_i = val_i * (1.0 - tgt_i)
            src_list.append(sources[i])
            out_list.append(out_i)
            tgt_list.append(tgt_i)
            val_list.append(val_i)
            mask_list.append(mask)
    batch_src = torch.stack(src_list, dim=0).contiguous()
    batch_out = torch.stack(out_list, dim=0).contiguous()
    batch_tgt = torch.stack(tgt_list, dim=0).contiguous()
    batch_val = torch.stack(val_list, dim=0).contiguous()
    if return_details:
        return batch_src, batch_out, batch_tgt, batch_val, weight.contiguous(), {
            "kinds": list(kinds),
            "masks": torch.stack(mask_list, dim=0).contiguous(),
            "y_rt": y_rt,
            "sources": sources,
            "h_visibility": h_visibility,
        }
    return batch_src, batch_out, batch_tgt, batch_val, weight.contiguous()


def anchor_loss(logits, target, valid, weight):
    logits = logits.float()
    target = target.float()
    bce = target * F.softplus(-logits) + (1.0 - target) * F.softplus(logits)
    whole = (target.flatten(1).amin(1) == 1.0).float().view(-1, 1, 1, 1)
    classes = []
    for groups in (((1.0 - target),), (target * (1.0 - whole), target * whole)):
        means = []
        for group in groups:
            w = weight * valid * group
            denom = w.sum()
            if float(denom) > MIN_WEIGHT_SUM:
                means.append((bce * w).sum() / denom)
        if means:
            classes.append(torch.stack(means).mean())
    if not classes:
        return None
    return torch.stack(classes).mean()


def _save_torch_atomic(path, payload):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.part")
    try:
        with tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _open_train_he_mmap(data_dir, fold):
    refuse_test_bank_path(data_dir)
    fold_int = int(fold)
    if fold_int < 0 or fold_int >= NUM_FOLDS:
        raise EvalRefusedError(f"fold must be in 0..{NUM_FOLDS - 1}, got {fold}")
    he_path = Path(data_dir) / f"fold_{fold_int}" / "10X_full" / "train_he.npy"
    refuse_test_bank_path(he_path)
    if not he_path.is_file():
        raise EvalRefusedError(f"missing training H&E file: {he_path}")
    arr = np.load(str(he_path), mmap_mode="r")
    if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[3] != 3:
        raise EvalRefusedError(f"train_he: invalid dtype or shape {arr.shape}")
    if arr.shape[0] < 1:
        raise EvalRefusedError("train_he: array is empty")
    if arr.shape[1] != arr.shape[2] or arr.shape[1] < 32 or arr.shape[1] % CELL_STRIDE != 0:
        raise EvalRefusedError(f"train_he: crop size must be square >= 32 and divisible by {CELL_STRIDE}")
    return arr, he_path


def _sample_augmented_batch(train_arr, batch_size, data_gen, device):
    n = int(train_arr.shape[0])
    idxs = torch.randint(0, n, (int(batch_size),), generator=data_gen).tolist()
    tids = torch.randint(0, 8, (int(batch_size),), generator=data_gen).tolist()
    crops = []
    for idx, tid in zip(idxs, tids):
        img = np.array(train_arr[int(idx)], copy=True)
        t = (torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1.0).contiguous()
        crops.append(d4_apply(t, int(tid), dims=(-2, -1)))
    return torch.stack(crops, dim=0).contiguous().to(device)


def train_detector(
    fold,
    data_dir,
    out_dir,
    device,
    steps=2000,
    batch_size=12,
    seed=None,
    lr=DETECTOR_LR,
):
    fold_int = int(fold)
    steps_int = int(steps)
    bs_int = int(batch_size)
    if steps_int < 1:
        raise EvalRefusedError("steps must be >= 1")
    if bs_int < 1:
        raise EvalRefusedError("batch_size must be >= 1")
    if not math.isfinite(float(lr)) or float(lr) <= 0.0:
        raise EvalRefusedError("lr must be positive and finite")
    refuse_test_bank_path(data_dir)
    refuse_test_bank_path(out_dir)
    out_root = Path(out_dir)
    pt_path = out_root / f"detector_fold{fold_int}.pt"
    json_path = out_root / f"detector_fold{fold_int}.json"
    refuse_test_bank_path(pt_path)
    refuse_test_bank_path(json_path)

    seed_int = (SEED + fold_int) if seed is None else int(seed)
    train_arr, _ = _open_train_he_mmap(data_dir, fold_int)
    n_crops = int(train_arr.shape[0])
    crop_size = int(train_arr.shape[1])

    critic = build_critic(seed_int, device)
    critic.train()
    data_gen = torch.Generator(device="cpu").manual_seed(seed_int)
    critic_gen = new_critic_generator(seed_int)
    opt = torch.optim.Adam(critic.parameters(), lr=float(lr), betas=DETECTOR_BETAS)

    began = time.monotonic()
    hist = []
    loss_every_100 = []
    for step in range(1, steps_int + 1):
        he = _sample_augmented_batch(train_arr, bs_int, data_gen, device)
        src, o, tgt, ok, wt = make_anchors(he, critic_gen)
        out_p = perturb(o, critic_gen)
        logits = critic(src, out_p)
        loss = anchor_loss(logits, tgt, ok, wt)
        if loss is None:
            raise EvalRefusedError(f"anchor loss undefined at step {step}")
        loss_val = float(loss.detach().cpu().item())
        if not math.isfinite(loss_val):
            raise EvalRefusedError(f"non-finite training loss at step {step}: {loss_val}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        hist.append(loss_val)
        if step % 100 == 0:
            win = hist[-100:]
            loss_every_100.append(
                {
                    "step": step,
                    "mean_loss": round(float(sum(win) / len(win)), 6),
                    "seconds": round(float(time.monotonic() - began), 3),
                }
            )

    elapsed = float(time.monotonic() - began)
    last_win = hist[-100:]
    final_loss_100 = float(sum(last_win) / len(last_win))
    if steps_int % 100 != 0:
        rem = steps_int % 100
        tail = hist[-rem:]
        loss_every_100.append(
            {
                "step": steps_int,
                "mean_loss": round(float(sum(tail) / len(tail)), 6),
                "seconds": round(elapsed, 3),
            }
        )

    settings = {
        "fold": fold_int,
        "steps": steps_int,
        "batch_size": bs_int,
        "seed": seed_int,
        "lr": float(lr),
        "betas": [float(DETECTOR_BETAS[0]), float(DETECTOR_BETAS[1])],
        "crop_size": crop_size,
        "n_train_he_crops": n_crops,
        "augmentation": "d4_per_crop",
    }

    did_not_learn = steps_int >= DETECTOR_MIN_LEARN_STEPS and not (final_loss_100 < DETECTOR_MAX_FINAL_LOSS)
    report = {
        "schema": DETECTOR_TRAIN_SCHEMA,
        "stage": "detector",
        "fold": fold_int,
        "steps": steps_int,
        "device": device_label(device),
        "seconds": round(elapsed, 3),
        "settings": settings,
        "loss_every_100": loss_every_100,
        "final_loss_100": round(final_loss_100, 6),
        "learned": not did_not_learn,
        "checkpoint": None if did_not_learn else pt_path.name,
        "created_utc": utc_now(),
    }
    write_json(json_path, report)

    if did_not_learn:
        raise EvalRefusedError(
            f"detector did not learn: mean loss over last 100 steps is {final_loss_100:.4f} (must be < {DETECTOR_MAX_FINAL_LOSS})"
        )

    cpu_state = {}
    for k, v in critic.state_dict().items():
        t = v.detach().cpu().float().contiguous() if v.is_floating_point() else v.detach().cpu().contiguous()
        if t.is_floating_point() and not bool(torch.isfinite(t).all()):
            raise EvalRefusedError(f"non-finite detector weight in {k}")
        cpu_state[k] = t

    payload = {
        "critic": cpu_state,
        "stage": "detector",
        "step": steps_int,
        "args": settings,
    }
    _save_torch_atomic(pt_path, payload)

    del critic, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
    return report, pt_path, json_path


def train_detector_main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--fold", type=int, required=True, choices=range(NUM_FOLDS))
    ap.add_argument("--data-dir", default="../vhe-data")
    ap.add_argument("--out-dir", default="./detector_results")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)
    try:
        refuse_test_bank_path(args.data_dir)
        refuse_test_bank_path(args.out_dir)
        dev = pick_eval_device(args.device, allow_cpu=args.allow_cpu)
        report, pt_path, json_path = train_detector(
            fold=args.fold,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            device=dev,
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        print(
            f"Trained detector fold {args.fold}: steps={report['steps']} "
            f"final_loss_100={report['final_loss_100']:.4f} seconds={report['seconds']:.1f} "
            f"device={report['device']} saved={pt_path.name} log={json_path.name}"
        )
        return 0
    except (EvalRefusedError, OSError, RuntimeError, ValueError) as exc:
        print(f"REFUSED: {redact_text(exc)}", file=sys.stderr)
        return 2
