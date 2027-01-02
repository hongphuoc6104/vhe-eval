import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from eval_pkg.constants import SEED, EvalRefusedError
from eval_pkg.generators import load_generator
from eval_pkg.io_utils import (
    device_label,
    pick_eval_device,
    read_json,
    redact_text,
    sha256_file,
    utc_now,
    write_json,
)
from eval_pkg.match_critic import load_match_critic, source_repr, tho_source_repr
from eval_pkg.metrics import run_generator_on_crops
from eval_pkg.photometry import compute_adaptive_tissue_glass_masks

DETECTOR_AUDIT_SCHEMA = "detector_audit_v1"
SCOPE_DISCLAIMER = (
    "This audit measures spatial correspondence sensitivity between source structure "
    "and H&E output, not biological correctness."
)
EDIT_TYPES = ("elastic_warp", "rotated_patch", "region_blur_merge")
TOP_K_FRAC = 0.10
CLEAN_TARGET_FPR = 0.05
CELL_STRIDE = 8


def refuse_test_bank_path(path):
    raw = Path(path)
    candidates = [raw]
    try:
        candidates.append(raw.resolve())
    except OSError:
        pass
    for cand in candidates:
        if any(part.lower() == "10x_test" for part in cand.parts):
            raise EvalRefusedError(f"detector audit refuses test bank path containing 10X_test: {path}")


def _select_crop_indices(pids, max_crops, rng):
    n = len(pids)
    if max_crops is None or int(max_crops) <= 0 or n <= int(max_crops):
        return list(range(n))
    limit = int(max_crops)
    by_pid = {}
    for idx, p in enumerate(pids):
        by_pid.setdefault(int(p), []).append(idx)
    uniq = sorted(by_pid)
    selected = []
    remaining = {}
    base_take = 2 if limit >= 2 * len(uniq) else 1
    for p in uniq:
        idxs = list(by_pid[p])
        rng.shuffle(idxs)
        k = min(len(idxs), base_take)
        selected.extend(idxs[:k])
        if len(idxs) > k:
            remaining[p] = idxs[k:]
    if len(selected) > limit:
        rng.shuffle(selected)
        return sorted(selected[:limit])
    pool = [idx for p in sorted(remaining) for idx in remaining[p]]
    rng.shuffle(pool)
    need = limit - len(selected)
    if need > 0 and pool:
        selected.extend(pool[:need])
    return sorted(selected)


def load_validation_bank(bank_dir, max_crops=400, seed=SEED):
    refuse_test_bank_path(bank_dir)
    root = Path(bank_dir)
    if not root.is_dir():
        raise EvalRefusedError(f"validation bank directory not found: {root}")
    required = (
        root / "val_tho.npy",
        root / "val_he.npy",
        root / "val_tho_records.json",
        root / "val_he_records.json",
    )
    for fp in required:
        refuse_test_bank_path(fp)
        if not fp.is_file():
            raise EvalRefusedError(f"missing validation bank file: {fp.name}")
    tho_arr = np.load(str(root / "val_tho.npy"), mmap_mode="r")
    he_arr = np.load(str(root / "val_he.npy"), mmap_mode="r")
    tho_recs = read_json(root / "val_tho_records.json")
    he_recs = read_json(root / "val_he_records.json")
    for label, arr, recs in (("val_tho", tho_arr, tho_recs), ("val_he", he_arr, he_recs)):
        if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[3] != 3:
            raise EvalRefusedError(f"{label}: invalid array dtype or shape {arr.shape}")
        if arr.shape[1] != arr.shape[2] or arr.shape[1] < 32 or arr.shape[1] % CELL_STRIDE != 0:
            raise EvalRefusedError(f"{label}: crop size must be square >= 32 and divisible by {CELL_STRIDE}")
        if not isinstance(recs, list) or len(recs) != len(arr):
            raise EvalRefusedError(f"{label}: record count does not match array length")
        for r in recs:
            if not isinstance(r, dict) or type(r.get("patient_id")) is not int:
                raise EvalRefusedError(f"{label}: invalid patient_id entry in records")
    if tho_arr.shape[1:3] != he_arr.shape[1:3]:
        raise EvalRefusedError("val_tho and val_he crop sizes do not match")
    tho_pids_all = [int(r["patient_id"]) for r in tho_recs]
    he_pids_all = [int(r["patient_id"]) for r in he_recs]
    rng = np.random.default_rng(int(seed))
    tho_sel = _select_crop_indices(tho_pids_all, max_crops, rng)
    he_sel = _select_crop_indices(he_pids_all, max_crops, rng)
    tho_imgs = [np.array(tho_arr[i], copy=True) for i in tho_sel]
    he_imgs = [np.array(he_arr[i], copy=True) for i in he_sel]
    tho_pids = [tho_pids_all[i] for i in tho_sel]
    he_pids = [he_pids_all[i] for i in he_sel]
    if len(set(he_pids)) < 2 or len(set(tho_pids)) < 2:
        raise EvalRefusedError("validation bank requires at least 2 distinct patients per domain")
    return {
        "tho": tho_imgs,
        "tho_pids": tho_pids,
        "he": he_imgs,
        "he_pids": he_pids,
        "crop_size": int(he_arr.shape[1]),
    }


def _bilinear_sample_np(img_f32, ys, xs):
    h, w = img_f32.shape[:2]
    ys_c = np.clip(ys.astype(np.float32, copy=False), 0.0, float(h - 1))
    xs_c = np.clip(xs.astype(np.float32, copy=False), 0.0, float(w - 1))
    y0 = np.floor(ys_c).astype(np.int32)
    x0 = np.floor(xs_c).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys_c - y0)[..., None]
    wx = (xs_c - x0)[..., None]
    v00 = img_f32[y0, x0]
    v01 = img_f32[y0, x1]
    v10 = img_f32[y1, x0]
    v11 = img_f32[y1, x1]
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return top * (1.0 - wy) + bot * wy


def _gaussian_blur_np(img_f32, sigma):
    if float(sigma) <= 0.0:
        return img_f32.astype(np.float32, copy=True)
    sig = float(sigma)
    r = max(1, int(3.0 * sig + 0.5))
    grid = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(grid * grid) / (2.0 * sig * sig))
    k = k / k.sum()
    h, w = img_f32.shape[:2]
    mode = "reflect" if (h > r and w > r) else "edge"
    px = np.pad(img_f32.astype(np.float32, copy=False), ((0, 0), (r, r), (0, 0)), mode=mode)
    horiz = np.zeros_like(img_f32, dtype=np.float32)
    for idx, kv in enumerate(k):
        horiz += float(kv) * px[:, idx : idx + w, :]
    py = np.pad(horiz, ((r, r), (0, 0), (0, 0)), mode=mode)
    out = np.zeros_like(img_f32, dtype=np.float32)
    for idx, kv in enumerate(k):
        out += float(kv) * py[idx : idx + h, :, :]
    return out


def _cell_mean(arr_hw):
    h, w = arr_hw.shape
    return arr_hw.reshape(h // CELL_STRIDE, CELL_STRIDE, w // CELL_STRIDE, CELL_STRIDE).mean(axis=(1, 3))


def _elliptical_feathered_mask(h, w, cy, cx, ry, rx, inner_frac=0.72):
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    d = np.sqrt(((yy - float(cy)) / float(ry)) ** 2 + ((xx - float(cx)) / float(rx)) ** 2)
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[d <= inner_frac] = 1.0
    trans = (d > inner_frac) & (d < 1.0)
    if np.any(trans):
        t = (d[trans] - inner_frac) / (1.0 - inner_frac)
        alpha[trans] = 0.5 * (1.0 + np.cos(np.pi * t))
    support = d < 1.0
    return alpha, support


def _sample_edit_center(h, w, margin, tissue_mask, rng):
    lo_y = min(max(1, int(margin)), h // 2)
    hi_y = max(lo_y + 1, h - lo_y)
    lo_x = min(max(1, int(margin)), w // 2)
    hi_x = max(lo_x + 1, w - lo_x)
    if tissue_mask is not None:
        interior = np.zeros((h, w), dtype=bool)
        interior[lo_y:hi_y, lo_x:hi_x] = True
        cand = interior & (np.asarray(tissue_mask) > 0.5)
        ys, xs = np.nonzero(cand)
        if ys.size > 0:
            pick = int(rng.integers(0, ys.size))
            return int(ys[pick]), int(xs[pick])
    return int(rng.integers(lo_y, hi_y)), int(rng.integers(lo_x, hi_x))


def _sample_radii(h, w, rng):
    s_min = float(min(h, w))
    r_lo = max(0.18 * s_min, 7.0 if s_min < 48.0 else 10.0)
    r_hi = max(r_lo + 1.0, min(0.28 * s_min, 0.38 * s_min))
    ry = float(rng.uniform(r_lo, r_hi))
    rx = float(rng.uniform(r_lo, r_hi))
    return ry, rx


def _labels_from_alpha(alpha, cy, cx, sham):
    h, w = alpha.shape
    if sham:
        return np.zeros((h // CELL_STRIDE, w // CELL_STRIDE), dtype=np.int32)
    labels = (_cell_mean(alpha) >= 0.5).astype(np.int32)
    if int(labels.sum()) == 0:
        labels[min(int(cy) // CELL_STRIDE, labels.shape[0] - 1), min(int(cx) // CELL_STRIDE, labels.shape[1] - 1)] = 1
    return labels


def render_source_variant(he_u8, rng):
    rgb01 = np.asarray(he_u8, dtype=np.float32) / 255.0
    h, w = rgb01.shape[:2]
    weights = rng.uniform(0.15, 1.0, size=3).astype(np.float32)
    weights = weights / float(weights.sum())
    gray = rgb01[..., 0] * weights[0] + rgb01[..., 1] * weights[1] + rgb01[..., 2] * weights[2]
    gamma = float(rng.uniform(0.7, 1.45))
    gray = np.power(np.clip(gray, 0.0, 1.0), gamma).astype(np.float32)
    yn = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xn = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    f1, f2 = float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.5, 1.5))
    p1, p2, p3 = rng.uniform(0.0, 2.0 * math.pi, size=3)
    a1, a2, a3 = rng.uniform(-0.08, 0.08, size=3)
    shade = (
        1.0
        + float(a1) * np.cos(math.pi * f1 * yn + float(p1))
        + float(a2) * np.cos(math.pi * f2 * xn + float(p2))
        + float(a3) * np.sin(0.5 * math.pi * (yn + xn) + float(p3))
    )
    shade = np.clip(shade, 0.78, 1.22).astype(np.float32)
    return np.clip(gray * shade, 0.0, 1.0).astype(np.float32)


def apply_elastic_warp(img_u8, rng, tissue_mask=None, sham=False):
    h, w = img_u8.shape[:2]
    s_min = float(min(h, w))
    ry, rx = _sample_radii(h, w, rng)
    margin = max(2, int(math.ceil(max(ry, rx))) + 1)
    cy, cx = _sample_edit_center(h, w, margin, tissue_mask, rng)
    alpha, support = _elliptical_feathered_mask(h, w, cy, cx, ry, rx, inner_frac=0.72)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    if sham:
        dy = np.zeros((h, w), dtype=np.float32)
        dx = np.zeros((h, w), dtype=np.float32)
    else:
        fy = np.zeros((h, w), dtype=np.float32)
        fx = np.zeros((h, w), dtype=np.float32)
        for _ in range(3):
            wy = 2.0 * math.pi / float(rng.uniform(0.25 * s_min, 0.60 * s_min))
            wx = 2.0 * math.pi / float(rng.uniform(0.25 * s_min, 0.60 * s_min))
            py, px = float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(0.0, 2.0 * math.pi))
            fy += np.sin(wy * yy + py) * np.cos(wx * xx + px)
            wy2 = 2.0 * math.pi / float(rng.uniform(0.25 * s_min, 0.60 * s_min))
            wx2 = 2.0 * math.pi / float(rng.uniform(0.25 * s_min, 0.60 * s_min))
            py2, px2 = float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(0.0, 2.0 * math.pi))
            fx += np.cos(wy2 * yy + py2) * np.sin(wx2 * xx + px2)
        mag = np.sqrt(fy * fy + fx * fx)
        rms = float(np.sqrt(np.mean(mag[support] ** 2))) if np.any(support) else 1.0
        amp = max(1.5, float(rng.uniform(0.035, 0.065) * s_min))
        scale = amp / max(rms, 1e-6)
        dy = (fy * scale * alpha).astype(np.float32)
        dx = (fx * scale * alpha).astype(np.float32)
    sampled = _bilinear_sample_np(img_u8.astype(np.float32), yy + dy, xx + dx)
    out = img_u8.copy()
    out[support] = np.clip(np.rint(sampled[support]), 0.0, 255.0).astype(np.uint8)
    labels = _labels_from_alpha(alpha, cy, cx, sham=sham)
    return out, alpha, support, labels


def apply_rotated_patch(img_u8, rng, tissue_mask=None, sham=False):
    h, w = img_u8.shape[:2]
    ry, rx = _sample_radii(h, w, rng)
    margin = max(2, int(math.ceil(max(ry, rx))) + 1)
    cy, cx = _sample_edit_center(h, w, margin, tissue_mask, rng)
    alpha, support = _elliptical_feathered_mask(h, w, cy, cx, ry, rx, inner_frac=0.72)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    angle_deg = 0 if sham else int(rng.choice([90, 180]))
    if angle_deg == 0:
        ys, xs = yy, xx
    elif angle_deg == 90:
        ys = float(cy) - (xx - float(cx))
        xs = float(cx) + (yy - float(cy))
    else:
        ys = 2.0 * float(cy) - yy
        xs = 2.0 * float(cx) - xx
    img_f = img_u8.astype(np.float32)
    rot_f = _bilinear_sample_np(img_f, ys, xs)
    blended = img_f * (1.0 - alpha[..., None]) + rot_f * alpha[..., None]
    out = img_u8.copy()
    out[support] = np.clip(np.rint(blended[support]), 0.0, 255.0).astype(np.uint8)
    labels = _labels_from_alpha(alpha, cy, cx, sham=sham)
    return out, alpha, support, labels


def apply_region_blur_merge(img_u8, rng, tissue_mask=None, sham=False):
    h, w = img_u8.shape[:2]
    s_min = float(min(h, w))
    ry, rx = _sample_radii(h, w, rng)
    margin = max(2, int(math.ceil(max(ry, rx))) + 1)
    cy, cx = _sample_edit_center(h, w, margin, tissue_mask, rng)
    alpha, support = _elliptical_feathered_mask(h, w, cy, cx, ry, rx, inner_frac=0.72)
    sigma = 0.0 if sham else max(2.0, float(rng.uniform(0.022, 0.036) * s_min))
    img_f = img_u8.astype(np.float32)
    blurred = _gaussian_blur_np(img_f, sigma)
    blended = img_f * (1.0 - alpha[..., None]) + blurred * alpha[..., None]
    out = img_u8.copy()
    out[support] = np.clip(np.rint(blended[support]), 0.0, 255.0).astype(np.uint8)
    labels = _labels_from_alpha(alpha, cy, cx, sham=sham)
    return out, alpha, support, labels


def apply_splice_patch(target_u8, donor_u8, rng, tissue_mask=None):
    h, w = target_u8.shape[:2]
    ry, rx = _sample_radii(h, w, rng)
    margin = max(2, int(math.ceil(max(ry, rx))) + 1)
    cy, cx = _sample_edit_center(h, w, margin, tissue_mask, rng)
    alpha, support = _elliptical_feathered_mask(h, w, cy, cx, ry, rx, inner_frac=0.72)
    shift_y = int(rng.integers(0, h))
    shift_x = int(rng.integers(0, w))
    donor_shifted = np.roll(donor_u8, shift=(shift_y, shift_x), axis=(0, 1))
    blended = (
        target_u8.astype(np.float32) * (1.0 - alpha[..., None])
        + donor_shifted.astype(np.float32) * alpha[..., None]
    )
    out = target_u8.copy()
    out[support] = np.clip(np.rint(blended[support]), 0.0, 255.0).astype(np.uint8)
    labels = _labels_from_alpha(alpha, cy, cx, sham=False)
    return out, alpha, support, labels


EDIT_FUNCTIONS = {
    "elastic_warp": apply_elastic_warp,
    "rotated_patch": apply_rotated_patch,
    "region_blur_merge": apply_region_blur_merge,
}


def weighted_auroc(scores, labels, weights=None):
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int32).ravel()
    w = np.ones_like(s, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    valid = np.isfinite(s) & np.isfinite(w) & (w > 0.0)
    s, y, w = s[valid], y[valid], w[valid]
    if s.size == 0:
        return float("nan")
    pos_w = w * (y == 1)
    neg_w = w * (y == 0)
    p_tot = float(pos_w.sum())
    n_tot = float(neg_w.sum())
    if p_tot <= 0.0 or n_tot <= 0.0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    p_ord = pos_w[order]
    n_ord = neg_w[order]
    starts = np.concatenate(([0], np.flatnonzero(s_ord[1:] != s_ord[:-1]) + 1))
    p_grp = np.add.reduceat(p_ord, starts)
    n_grp = np.add.reduceat(n_ord, starts)
    cum_neg_before = np.cumsum(n_grp) - n_grp
    num = float(np.sum(p_grp * (cum_neg_before + 0.5 * n_grp)))
    return num / (p_tot * n_tot)


def weighted_average_precision(scores, labels, weights=None):
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int32).ravel()
    w = np.ones_like(s, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    valid = np.isfinite(s) & np.isfinite(w) & (w > 0.0)
    s, y, w = s[valid], y[valid], w[valid]
    if s.size == 0:
        return float("nan")
    pos_w = w * (y == 1)
    p_tot = float(pos_w.sum())
    if p_tot <= 0.0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    p_ord = pos_w[order]
    w_ord = w[order]
    starts = np.concatenate(([0], np.flatnonzero(s_ord[1:] != s_ord[:-1]) + 1))
    p_grp = np.add.reduceat(p_ord, starts)
    w_grp = np.add.reduceat(w_ord, starts)
    tp = np.cumsum(p_grp)
    tot = np.cumsum(w_grp)
    mask = p_grp > 0.0
    return float(np.sum(p_grp[mask] * (tp[mask] / tot[mask])) / p_tot)


def top_k_weighted_mean(values, weights, frac=TOP_K_FRAC):
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    valid = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(valid):
        fin = np.isfinite(v)
        if not np.any(fin):
            return float("nan")
        v = v[fin]
        w = np.ones_like(v, dtype=np.float64)
    else:
        v = v[valid]
        w = w[valid]
    order = np.argsort(-v, kind="mergesort")
    v_ord = v[order]
    w_ord = w[order]
    target = max(1e-12, float(frac) * float(w_ord.sum()))
    cw = np.cumsum(w_ord)
    cut = int(np.searchsorted(cw, target, side="left"))
    if cut >= v_ord.size:
        return float(np.sum(v_ord * w_ord) / float(w_ord.sum()))
    prev_w = float(cw[cut - 1]) if cut > 0 else 0.0
    prev_sum = float(np.sum(v_ord[:cut] * w_ord[:cut])) if cut > 0 else 0.0
    rem = max(0.0, target - prev_w)
    return (prev_sum + rem * float(v_ord[cut])) / target


def clean_fpr_threshold(clean_scores, clean_weights, target_fpr=CLEAN_TARGET_FPR):
    s = np.asarray(clean_scores, dtype=np.float64).ravel()
    w = np.asarray(clean_weights, dtype=np.float64).ravel()
    valid = np.isfinite(s) & np.isfinite(w) & (w > 0.0)
    if not np.any(valid):
        fin = np.isfinite(s)
        s = s[fin]
        w = np.ones_like(s, dtype=np.float64)
    else:
        s = s[valid]
        w = w[valid]
    if s.size == 0:
        return float("nan"), float("nan")
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    w_ord = w[order]
    cw = np.cumsum(w_ord)
    tot = float(cw[-1])
    idx = int(np.searchsorted(cw, (1.0 - float(target_fpr)) * tot, side="left"))
    idx = min(max(idx, 0), s_ord.size - 1)
    tau = float(s_ord[idx])
    fpr = float(w_ord[s_ord > tau].sum() / tot)
    return tau, fpr


def weighted_fpr_at_threshold(scores, weights, threshold):
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    valid = np.isfinite(s) & np.isfinite(w) & (w > 0.0)
    if not np.any(valid):
        fin = np.isfinite(s)
        s = s[fin]
        w = np.ones_like(s, dtype=np.float64)
    else:
        s = s[valid]
        w = w[valid]
    if s.size == 0 or not math.isfinite(float(threshold)):
        return float("nan")
    return float(w[s > float(threshold)].sum() / float(w.sum()))


def _clean_float(val):
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _make_boot_multiplicity(n_patients, n_boot, rng):
    draws = rng.integers(0, n_patients, size=(int(n_boot), int(n_patients)))
    m = np.zeros((int(n_boot), int(n_patients)), dtype=np.float64)
    row_idx = np.arange(int(n_boot))[:, None]
    np.add.at(m, (row_idx, draws), 1.0)
    return m


def _summarize_boot(point, boot_vals):
    arr = np.asarray(boot_vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return {
        "value": _clean_float(point),
        "ci_low": _clean_float(np.percentile(fin, 2.5)) if fin.size else None,
        "ci_high": _clean_float(np.percentile(fin, 97.5)) if fin.size else None,
    }


def _bootstrap_auroc(scores, labels, weights, pid_idx, n_patients, boot_m, chunk_groups=4096):
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int32).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    p = np.asarray(pid_idx, dtype=np.int32).ravel()
    valid = np.isfinite(s) & np.isfinite(w) & (w > 0.0)
    s, y, w, p = s[valid], y[valid], w[valid], p[valid]
    if s.size == 0:
        return float("nan"), np.full(len(boot_m), np.nan, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    w_ord = w[order]
    p_ord = p[order]
    starts = np.concatenate(([0], np.flatnonzero(s_ord[1:] != s_ord[:-1]) + 1))
    n_grp = starts.size
    ends = np.empty(n_grp, dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = s_ord.size
    u_mat = np.zeros((n_patients, n_patients), dtype=np.float64)
    p_vec = np.zeros(n_patients, dtype=np.float64)
    n_vec = np.zeros(n_patients, dtype=np.float64)
    cum_neg = np.zeros(n_patients, dtype=np.float64)
    for g0 in range(0, n_grp, chunk_groups):
        g1 = min(n_grp, g0 + chunk_groups)
        i0 = int(starts[g0])
        i1 = int(ends[g1 - 1])
        lengths = ends[g0:g1] - starts[g0:g1]
        local_g = np.repeat(np.arange(g1 - g0, dtype=np.int32), lengths)
        p_sl = p_ord[i0:i1]
        y_sl = y_ord[i0:i1]
        w_sl = w_ord[i0:i1]
        a_blk = np.zeros((g1 - g0, n_patients), dtype=np.float64)
        b_blk = np.zeros((g1 - g0, n_patients), dtype=np.float64)
        pos_m = y_sl == 1
        neg_m = y_sl == 0
        if np.any(pos_m):
            np.add.at(a_blk, (local_g[pos_m], p_sl[pos_m]), w_sl[pos_m])
        if np.any(neg_m):
            np.add.at(b_blk, (local_g[neg_m], p_sl[neg_m]), w_sl[neg_m])
        c_blk = cum_neg[None, :] + np.cumsum(b_blk, axis=0) - b_blk
        u_mat += a_blk.T @ (c_blk + 0.5 * b_blk)
        p_vec += a_blk.sum(axis=0)
        b_sum = b_blk.sum(axis=0)
        n_vec += b_sum
        cum_neg += b_sum
    p_tot = float(p_vec.sum())
    n_tot = float(n_vec.sum())
    point = float(u_mat.sum() / (p_tot * n_tot)) if (p_tot > 0.0 and n_tot > 0.0) else float("nan")
    num = np.einsum("bi,ij,bj->b", boot_m, u_mat, boot_m)
    den = (boot_m @ p_vec) * (boot_m @ n_vec)
    vals = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)
    return point, vals


def _bootstrap_ap(scores, labels, weights, pid_idx, boot_m):
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int32).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    p = np.asarray(pid_idx, dtype=np.int32).ravel()
    valid = np.isfinite(s) & np.isfinite(w) & (w > 0.0)
    s, y, w, p = s[valid], y[valid], w[valid], p[valid]
    if s.size == 0:
        return float("nan"), np.full(len(boot_m), np.nan, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    w_ord = w[order]
    p_ord = p[order]
    pos_ord = w_ord * (y_ord == 1)
    change = np.flatnonzero(s_ord[1:] != s_ord[:-1])
    end_idx = np.concatenate((change, [s_ord.size - 1]))
    cum_p0 = np.cumsum(pos_ord)[end_idx]
    cum_t0 = np.cumsum(w_ord)[end_idx]
    p_tot0 = float(cum_p0[-1])
    if p_tot0 > 0.0:
        dp0 = np.diff(cum_p0, prepend=0.0)
        m0 = dp0 > 0.0
        point = float(np.sum(dp0[m0] * (cum_p0[m0] / cum_t0[m0])) / p_tot0)
    else:
        point = float("nan")
    vals = np.full(len(boot_m), np.nan, dtype=np.float64)
    for b in range(len(boot_m)):
        mult = boot_m[b, p_ord]
        wb = w_ord * mult
        pb = pos_ord * mult
        cp = np.cumsum(pb)[end_idx]
        ptot = float(cp[-1])
        if ptot <= 0.0:
            continue
        ct = np.cumsum(wb)[end_idx]
        dp = np.diff(cp, prepend=0.0)
        m = dp > 0.0
        vals[b] = float(np.sum(dp[m] * (cp[m] / ct[m])) / ptot)
    return point, vals


def _bootstrap_sham_fpr(clean_s, clean_w, clean_p, sham_s, sham_w, sham_p, boot_m, target_fpr=CLEAN_TARGET_FPR):
    tau, clean_fpr = clean_fpr_threshold(clean_s, clean_w, target_fpr=target_fpr)
    sham_fpr = weighted_fpr_at_threshold(sham_s, sham_w, tau)
    vals = np.full(len(boot_m), np.nan, dtype=np.float64)
    for b in range(len(boot_m)):
        cw_b = clean_w * boot_m[b, clean_p]
        sw_b = sham_w * boot_m[b, sham_p]
        if float(cw_b.sum()) <= 0.0 or float(sw_b.sum()) <= 0.0:
            continue
        tau_b, _ = clean_fpr_threshold(clean_s, cw_b, target_fpr=target_fpr)
        vals[b] = weighted_fpr_at_threshold(sham_s, sw_b, tau_b)
    return tau, clean_fpr, sham_fpr, vals


def _compute_tissue_masks_and_cell_weights(imgs_u8, device, bs=16):
    dev = device if getattr(device, "type", "cpu") == "cuda" else torch.device("cpu")
    px_masks = []
    cell_weights = []
    with torch.no_grad():
        for i in range(0, len(imgs_u8), bs):
            batch = np.stack([im.astype(np.float32) / 255.0 for im in imgs_u8[i : i + bs]], axis=0)
            t01 = torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).to(dev)
            _, mt = compute_adaptive_tissue_glass_masks(t01)
            cw = F.avg_pool2d(mt, kernel_size=CELL_STRIDE, stride=CELL_STRIDE)
            mt_np = mt[:, 0].cpu().numpy()
            cw_np = cw[:, 0].cpu().numpy()
            for j in range(mt_np.shape[0]):
                px_masks.append(mt_np[j])
                cell_weights.append(cw_np[j].astype(np.float64))
    cw_arr = np.stack(cell_weights, axis=0)
    if float(cw_arr.sum()) <= 1e-12:
        cw_arr = np.ones_like(cw_arr, dtype=np.float64)
    crop_w = cw_arr.mean(axis=(1, 2))
    if float(crop_w.sum()) <= 1e-12:
        crop_w = np.ones_like(crop_w, dtype=np.float64)
    return px_masks, cw_arr, crop_w


def _imgs_to_m11_tensor(imgs_u8, device):
    batch = np.stack([im.astype(np.float32) / 127.5 - 1.0 for im in imgs_u8], axis=0)
    return torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).to(device)


def _compute_rendered_sources(intensities_hw, device, bs=16):
    outs = []
    with torch.no_grad():
        for i in range(0, len(intensities_hw), bs):
            batch = np.stack(intensities_hw[i : i + bs], axis=0).astype(np.float32)
            t = torch.from_numpy(np.ascontiguousarray(batch[:, None, :, :])).to(device)
            s = source_repr(t, sign=1.0).cpu().numpy()
            outs.append(s)
    return np.concatenate(outs, axis=0)


def _compute_tho_sources(tho_u8, device, bs=16):
    outs = []
    with torch.no_grad():
        for i in range(0, len(tho_u8), bs):
            t = _imgs_to_m11_tensor(tho_u8[i : i + bs], device)
            s = tho_source_repr(t, sign=1.0).cpu().numpy()
            outs.append(s)
    return np.concatenate(outs, axis=0)


def _score_critic_maps(critic, sources_np, outputs_u8, device, bs=8):
    maps = []
    with torch.no_grad():
        for i in range(0, len(outputs_u8), bs):
            s_t = torch.from_numpy(np.ascontiguousarray(sources_np[i : i + bs].astype(np.float32))).to(device)
            o_t = _imgs_to_m11_tensor(outputs_u8[i : i + bs], device)
            logits = critic(s_t, o_t)[:, 0].float().cpu().numpy()
            maps.append(logits.astype(np.float64))
    return np.concatenate(maps, axis=0)


def _crop_scores_from_maps(logit_maps, cell_weights, frac=TOP_K_FRAC):
    return np.asarray(
        [top_k_weighted_mean(logit_maps[i], cell_weights[i], frac=frac) for i in range(len(logit_maps))],
        dtype=np.float64,
    )


def _other_patient_indices(pids, rng):
    out = []
    for i, p in enumerate(pids):
        cands = [j for j, q in enumerate(pids) if q != p]
        out.append(cands[int(rng.integers(0, len(cands)))])
    return out


def _same_patient_wrong_indices(pids, rng):
    by_pid = {}
    for idx, p in enumerate(pids):
        by_pid.setdefault(int(p), []).append(idx)
    pairs = []
    for p in sorted(by_pid):
        idxs = by_pid[p]
        if len(idxs) < 2:
            continue
        for pos, i in enumerate(idxs):
            shift = int(rng.integers(1, len(idxs)))
            j = idxs[(pos + shift) % len(idxs)]
            pairs.append((i, j))
    return pairs


def _format_ci(entry):
    if entry is None or entry.get("value") is None:
        return "n/a"
    v = entry["value"]
    lo = entry.get("ci_low")
    hi = entry.get("ci_high")
    if lo is None or hi is None:
        return f"{v:.4f}"
    return f"{v:.4f} [{lo:.4f}, {hi:.4f}]"


def format_audit_table(report):
    lines = [
        "MatchCritic Independent Audit Summary (validation bank only)",
        report["scope_disclaimer"],
        "",
        "Real H&E edits (independent renderer):",
        f"{'Edit':<20} {'Cell AUROC [95% CI]':<26} {'Crop AUROC [95% CI]':<26} {'Cell AP [95% CI]':<26} {'Sham FPR@5% [95% CI]':<26}",
    ]
    he = report["real_he_edits"]
    for name in EDIT_TYPES:
        row = he["per_edit"][name]
        lines.append(
            f"{name:<20} {_format_ci(row['cell_auroc']):<26} {_format_ci(row['crop_auroc']):<26} "
            f"{_format_ci(row['cell_ap']):<26} {_format_ci(row['sham_fpr_at_5pct_clean']):<26}"
        )
    lines.append(
        f"{'MEAN / POOLED':<20} {_format_ci(he['mean_cell_auroc']):<26} {_format_ci(he['mean_crop_auroc']):<26} "
        f"{_format_ci(he['mean_cell_ap']):<26} {_format_ci(he['sham_fpr_pooled_at_5pct_clean']):<26}"
    )
    lines.append("")
    tg = report["real_tho_generator"]
    lines.append("Real tho + generator output:")
    lines.append(
        f"  same-patient wrong source crop AUROC: {_format_ci(tg['same_patient_wrong_source']['crop_auroc'])}"
    )
    lines.append(
        f"  same-patient wrong source cell AUROC: {_format_ci(tg['same_patient_wrong_source']['cell_auroc'])}"
    )
    lines.append(
        f"  spliced patch localisation cell AUROC: {_format_ci(tg['splice_localisation']['cell_auroc'])}"
    )
    lines.append("")
    ua = report["unary_shortcut_audit"]
    he_ua = ua["real_he_edits"]
    sp_ua = ua["generator_splice_localisation"]
    lines.append("Unary shortcut audit (cell AUROC):")
    lines.append(
        f"  real H&E edits mean: true={_format_ci(he_ua['mean_true_source_cell_auroc'])} "
        f"other_pat={_format_ci(he_ua['mean_other_patient_source_cell_auroc'])} "
        f"blank={_format_ci(he_ua['mean_blank_source_cell_auroc'])} "
        f"gap_other={_format_ci(he_ua['mean_gap_vs_other_patient'])} "
        f"gap_blank={_format_ci(he_ua['mean_gap_vs_blank'])}"
    )
    lines.append(
        f"  generator splice:    true={_format_ci(sp_ua['true_source_cell_auroc'])} "
        f"other_pat={_format_ci(sp_ua['other_patient_source_cell_auroc'])} "
        f"blank={_format_ci(sp_ua['blank_source_cell_auroc'])} "
        f"gap_other={_format_ci(sp_ua['gap_vs_other_patient'])} "
        f"gap_blank={_format_ci(sp_ua['gap_vs_blank'])}"
    )
    return "\n".join(lines)


def run_detector_audit(
    critic_path,
    generator_path,
    bank_dir,
    device,
    max_crops=400,
    seed=SEED,
    n_boot=500,
    batch_size=8,
):
    refuse_test_bank_path(bank_dir)
    bank = load_validation_bank(bank_dir, max_crops=max_crops, seed=seed)
    critic = load_match_critic(critic_path, device)
    generator = load_generator("proposed", generator_path, device)

    he_imgs = bank["he"]
    he_pids = bank["he_pids"]
    tho_imgs = bank["tho"]
    tho_pids = bank["tho_pids"]
    crop_size = bank["crop_size"]
    grid_h = crop_size // CELL_STRIDE
    grid_w = crop_size // CELL_STRIDE

    rng = np.random.default_rng(int(seed) + 17)
    he_px_masks, he_cell_w, he_crop_w = _compute_tissue_masks_and_cell_weights(he_imgs, device, bs=batch_size)
    he_uniq_pids = sorted(set(he_pids))
    he_pid_map = {p: i for i, p in enumerate(he_uniq_pids)}
    he_pid_idx = np.asarray([he_pid_map[p] for p in he_pids], dtype=np.int32)
    he_cell_pid_idx = np.repeat(he_pid_idx[:, None, None], grid_h, axis=1)
    he_cell_pid_idx = np.repeat(he_cell_pid_idx, grid_w, axis=2)
    he_boot_m = _make_boot_multiplicity(len(he_uniq_pids), n_boot, np.random.default_rng(int(seed) + 101))

    rendered_I = [render_source_variant(im, rng) for im in he_imgs]
    he_src_true = _compute_rendered_sources(rendered_I, device, bs=batch_size)
    he_other_idx = _other_patient_indices(he_pids, rng)
    he_src_other = he_src_true[he_other_idx]
    he_src_blank = np.zeros_like(he_src_true, dtype=np.float32)

    clean_maps = _score_critic_maps(critic, he_src_true, he_imgs, device, bs=batch_size)
    clean_maps_other = _score_critic_maps(critic, he_src_other, he_imgs, device, bs=batch_size)
    clean_maps_blank = _score_critic_maps(critic, he_src_blank, he_imgs, device, bs=batch_size)
    clean_crop_scores = _crop_scores_from_maps(clean_maps, he_cell_w)
    clean_crop_scores_other = _crop_scores_from_maps(clean_maps_other, he_cell_w)
    clean_crop_scores_blank = _crop_scores_from_maps(clean_maps_blank, he_cell_w)
    clean_tau, clean_fpr = clean_fpr_threshold(clean_crop_scores, he_crop_w, target_fpr=CLEAN_TARGET_FPR)

    per_edit_report = {}
    unary_he_per_edit = {}
    edit_cell_auroc_pts = []
    edit_cell_auroc_boots = []
    edit_cell_ap_pts = []
    edit_cell_ap_boots = []
    edit_crop_auroc_pts = []
    edit_crop_auroc_boots = []
    edit_crop_ap_pts = []
    edit_crop_ap_boots = []
    unary_other_pts = []
    unary_other_boots = []
    unary_blank_pts = []
    unary_blank_boots = []
    pooled_sham_scores = []
    pooled_sham_weights = []
    pooled_sham_pids = []

    for edit_name in EDIT_TYPES:
        fn = EDIT_FUNCTIONS[edit_name]
        edited_imgs = []
        edited_labels = []
        sham_imgs = []
        for i, im in enumerate(he_imgs):
            ed_im, _, _, ed_lbl = fn(im, rng, tissue_mask=he_px_masks[i], sham=False)
            sh_im, _, _, _ = fn(im, rng, tissue_mask=he_px_masks[i], sham=True)
            edited_imgs.append(ed_im)
            edited_labels.append(ed_lbl)
            sham_imgs.append(sh_im)
        lbl_arr = np.stack(edited_labels, axis=0)

        ed_maps = _score_critic_maps(critic, he_src_true, edited_imgs, device, bs=batch_size)
        sh_maps = _score_critic_maps(critic, he_src_true, sham_imgs, device, bs=batch_size)
        ed_maps_other = _score_critic_maps(critic, he_src_other, edited_imgs, device, bs=batch_size)
        ed_maps_blank = _score_critic_maps(critic, he_src_blank, edited_imgs, device, bs=batch_size)

        cell_auroc_pt, cell_auroc_bt = _bootstrap_auroc(
            ed_maps, lbl_arr, he_cell_w, he_cell_pid_idx, len(he_uniq_pids), he_boot_m
        )
        cell_ap_pt, cell_ap_bt = _bootstrap_ap(ed_maps, lbl_arr, he_cell_w, he_cell_pid_idx, he_boot_m)

        ed_crop_scores = _crop_scores_from_maps(ed_maps, he_cell_w)
        sh_crop_scores = _crop_scores_from_maps(sh_maps, he_cell_w)
        crop_scores_both = np.concatenate([clean_crop_scores, ed_crop_scores])
        crop_labels_both = np.concatenate(
            [np.zeros(len(he_imgs), dtype=np.int32), np.ones(len(he_imgs), dtype=np.int32)]
        )
        crop_weights_both = np.concatenate([he_crop_w, he_crop_w])
        crop_pids_both = np.concatenate([he_pid_idx, he_pid_idx])

        crop_auroc_pt, crop_auroc_bt = _bootstrap_auroc(
            crop_scores_both, crop_labels_both, crop_weights_both, crop_pids_both, len(he_uniq_pids), he_boot_m
        )
        crop_ap_pt, crop_ap_bt = _bootstrap_ap(
            crop_scores_both, crop_labels_both, crop_weights_both, crop_pids_both, he_boot_m
        )
        _, _, sham_fpr_pt, sham_fpr_bt = _bootstrap_sham_fpr(
            clean_crop_scores,
            he_crop_w,
            he_pid_idx,
            sh_crop_scores,
            he_crop_w,
            he_pid_idx,
            he_boot_m,
            target_fpr=CLEAN_TARGET_FPR,
        )

        other_pt, other_bt = _bootstrap_auroc(
            ed_maps_other, lbl_arr, he_cell_w, he_cell_pid_idx, len(he_uniq_pids), he_boot_m
        )
        blank_pt, blank_bt = _bootstrap_auroc(
            ed_maps_blank, lbl_arr, he_cell_w, he_cell_pid_idx, len(he_uniq_pids), he_boot_m
        )
        ed_crop_other = _crop_scores_from_maps(ed_maps_other, he_cell_w)
        ed_crop_blank = _crop_scores_from_maps(ed_maps_blank, he_cell_w)
        crop_other_pt, crop_other_bt = _bootstrap_auroc(
            np.concatenate([clean_crop_scores_other, ed_crop_other]),
            crop_labels_both,
            crop_weights_both,
            crop_pids_both,
            len(he_uniq_pids),
            he_boot_m,
        )
        crop_blank_pt, crop_blank_bt = _bootstrap_auroc(
            np.concatenate([clean_crop_scores_blank, ed_crop_blank]),
            crop_labels_both,
            crop_weights_both,
            crop_pids_both,
            len(he_uniq_pids),
            he_boot_m,
        )

        per_edit_report[edit_name] = {
            "cell_auroc": _summarize_boot(cell_auroc_pt, cell_auroc_bt),
            "cell_ap": _summarize_boot(cell_ap_pt, cell_ap_bt),
            "crop_auroc": _summarize_boot(crop_auroc_pt, crop_auroc_bt),
            "crop_ap": _summarize_boot(crop_ap_pt, crop_ap_bt),
            "sham_fpr_at_5pct_clean": _summarize_boot(sham_fpr_pt, sham_fpr_bt),
        }
        unary_he_per_edit[edit_name] = {
            "true_source_cell_auroc": _summarize_boot(cell_auroc_pt, cell_auroc_bt),
            "other_patient_source_cell_auroc": _summarize_boot(other_pt, other_bt),
            "blank_source_cell_auroc": _summarize_boot(blank_pt, blank_bt),
            "gap_vs_other_patient": _summarize_boot(cell_auroc_pt - other_pt, cell_auroc_bt - other_bt),
            "gap_vs_blank": _summarize_boot(cell_auroc_pt - blank_pt, cell_auroc_bt - blank_bt),
            "true_source_crop_auroc": _summarize_boot(crop_auroc_pt, crop_auroc_bt),
            "other_patient_source_crop_auroc": _summarize_boot(crop_other_pt, crop_other_bt),
            "blank_source_crop_auroc": _summarize_boot(crop_blank_pt, crop_blank_bt),
            "crop_gap_vs_other_patient": _summarize_boot(
                crop_auroc_pt - crop_other_pt, crop_auroc_bt - crop_other_bt
            ),
            "crop_gap_vs_blank": _summarize_boot(
                crop_auroc_pt - crop_blank_pt, crop_auroc_bt - crop_blank_bt
            ),
        }

        edit_cell_auroc_pts.append(cell_auroc_pt)
        edit_cell_auroc_boots.append(cell_auroc_bt)
        edit_cell_ap_pts.append(cell_ap_pt)
        edit_cell_ap_boots.append(cell_ap_bt)
        edit_crop_auroc_pts.append(crop_auroc_pt)
        edit_crop_auroc_boots.append(crop_auroc_bt)
        edit_crop_ap_pts.append(crop_ap_pt)
        edit_crop_ap_boots.append(crop_ap_bt)
        unary_other_pts.append(other_pt)
        unary_other_boots.append(other_bt)
        unary_blank_pts.append(blank_pt)
        unary_blank_boots.append(blank_bt)
        pooled_sham_scores.append(sh_crop_scores)
        pooled_sham_weights.append(he_crop_w)
        pooled_sham_pids.append(he_pid_idx)

    _, _, sham_pool_pt, sham_pool_bt = _bootstrap_sham_fpr(
        clean_crop_scores,
        he_crop_w,
        he_pid_idx,
        np.concatenate(pooled_sham_scores),
        np.concatenate(pooled_sham_weights),
        np.concatenate(pooled_sham_pids),
        he_boot_m,
        target_fpr=CLEAN_TARGET_FPR,
    )

    mean_cell_auroc_pt = float(np.mean(edit_cell_auroc_pts))
    mean_cell_auroc_bt = np.mean(np.stack(edit_cell_auroc_boots, axis=0), axis=0)
    mean_cell_ap_pt = float(np.mean(edit_cell_ap_pts))
    mean_cell_ap_bt = np.mean(np.stack(edit_cell_ap_boots, axis=0), axis=0)
    mean_crop_auroc_pt = float(np.mean(edit_crop_auroc_pts))
    mean_crop_auroc_bt = np.mean(np.stack(edit_crop_auroc_boots, axis=0), axis=0)
    mean_crop_ap_pt = float(np.mean(edit_crop_ap_pts))
    mean_crop_ap_bt = np.mean(np.stack(edit_crop_ap_boots, axis=0), axis=0)
    mean_other_pt = float(np.mean(unary_other_pts))
    mean_other_bt = np.mean(np.stack(unary_other_boots, axis=0), axis=0)
    mean_blank_pt = float(np.mean(unary_blank_pts))
    mean_blank_bt = np.mean(np.stack(unary_blank_boots, axis=0), axis=0)

    pred_imgs = run_generator_on_crops(generator, tho_imgs, device, bs=batch_size)
    tho_px_masks, tho_cell_w, tho_crop_w = _compute_tissue_masks_and_cell_weights(pred_imgs, device, bs=batch_size)
    tho_uniq_pids = sorted(set(tho_pids))
    tho_pid_map = {p: i for i, p in enumerate(tho_uniq_pids)}
    tho_pid_idx = np.asarray([tho_pid_map[p] for p in tho_pids], dtype=np.int32)
    tho_cell_pid_idx = np.repeat(tho_pid_idx[:, None, None], grid_h, axis=1)
    tho_cell_pid_idx = np.repeat(tho_cell_pid_idx, grid_w, axis=2)
    tho_boot_m = _make_boot_multiplicity(len(tho_uniq_pids), n_boot, np.random.default_rng(int(seed) + 202))

    tho_src_true = _compute_tho_sources(tho_imgs, device, bs=batch_size)
    tho_other_idx = _other_patient_indices(tho_pids, rng)
    tho_src_other = tho_src_true[tho_other_idx]
    tho_src_blank = np.zeros_like(tho_src_true, dtype=np.float32)

    gen_clean_maps = _score_critic_maps(critic, tho_src_true, pred_imgs, device, bs=batch_size)
    gen_clean_scores = _crop_scores_from_maps(gen_clean_maps, tho_cell_w)

    same_pairs = _same_patient_wrong_indices(tho_pids, rng)
    if same_pairs:
        sp_out_idx = [i for i, _ in same_pairs]
        sp_src_idx = [j for _, j in same_pairs]
        sp_preds = [pred_imgs[i] for i in sp_out_idx]
        sp_wrong_maps = _score_critic_maps(critic, tho_src_true[sp_src_idx], sp_preds, device, bs=batch_size)
        sp_right_maps = gen_clean_maps[sp_out_idx]
        sp_cell_w = tho_cell_w[sp_out_idx]
        sp_crop_w = tho_crop_w[sp_out_idx]
        sp_pids = [tho_pids[i] for i in sp_out_idx]
        sp_uniq_pids = sorted(set(sp_pids))
        sp_pid_map = {p: i for i, p in enumerate(sp_uniq_pids)}
        sp_pid_idx = np.asarray([sp_pid_map[p] for p in sp_pids], dtype=np.int32)
        sp_cell_pid_idx = np.repeat(sp_pid_idx[:, None, None], grid_h, axis=1)
        sp_cell_pid_idx = np.repeat(sp_cell_pid_idx, grid_w, axis=2)
        sp_boot_m = _make_boot_multiplicity(len(sp_uniq_pids), n_boot, np.random.default_rng(int(seed) + 303))

        sp_right_scores = gen_clean_scores[sp_out_idx]
        sp_wrong_scores = _crop_scores_from_maps(sp_wrong_maps, sp_cell_w)
        sp_crop_scores_all = np.concatenate([sp_right_scores, sp_wrong_scores])
        sp_crop_labels_all = np.concatenate(
            [np.zeros(len(sp_out_idx), dtype=np.int32), np.ones(len(sp_out_idx), dtype=np.int32)]
        )
        sp_crop_w_all = np.concatenate([sp_crop_w, sp_crop_w])
        sp_crop_p_all = np.concatenate([sp_pid_idx, sp_pid_idx])

        sp_crop_auroc_pt, sp_crop_auroc_bt = _bootstrap_auroc(
            sp_crop_scores_all, sp_crop_labels_all, sp_crop_w_all, sp_crop_p_all, len(sp_uniq_pids), sp_boot_m
        )
        sp_crop_ap_pt, sp_crop_ap_bt = _bootstrap_ap(
            sp_crop_scores_all, sp_crop_labels_all, sp_crop_w_all, sp_crop_p_all, sp_boot_m
        )

        sp_cell_scores_all = np.concatenate([sp_right_maps, sp_wrong_maps], axis=0)
        sp_cell_labels_all = np.concatenate(
            [np.zeros_like(sp_right_maps, dtype=np.int32), np.ones_like(sp_wrong_maps, dtype=np.int32)], axis=0
        )
        sp_cell_w_all = np.concatenate([sp_cell_w, sp_cell_w], axis=0)
        sp_cell_p_all = np.concatenate([sp_cell_pid_idx, sp_cell_pid_idx], axis=0)
        sp_cell_auroc_pt, sp_cell_auroc_bt = _bootstrap_auroc(
            sp_cell_scores_all, sp_cell_labels_all, sp_cell_w_all, sp_cell_p_all, len(sp_uniq_pids), sp_boot_m
        )
        sp_cell_ap_pt, sp_cell_ap_bt = _bootstrap_ap(
            sp_cell_scores_all, sp_cell_labels_all, sp_cell_w_all, sp_cell_p_all, sp_boot_m
        )
        same_patient_report = {
            "n_pairs": len(same_pairs),
            "n_patients": len(sp_uniq_pids),
            "crop_auroc": _summarize_boot(sp_crop_auroc_pt, sp_crop_auroc_bt),
            "crop_ap": _summarize_boot(sp_crop_ap_pt, sp_crop_ap_bt),
            "cell_auroc": _summarize_boot(sp_cell_auroc_pt, sp_cell_auroc_bt),
            "cell_ap": _summarize_boot(sp_cell_ap_pt, sp_cell_ap_bt),
        }
    else:
        empty_ci = {"value": None, "ci_low": None, "ci_high": None}
        same_patient_report = {
            "n_pairs": 0,
            "n_patients": 0,
            "crop_auroc": dict(empty_ci),
            "crop_ap": dict(empty_ci),
            "cell_auroc": dict(empty_ci),
            "cell_ap": dict(empty_ci),
        }

    by_tho_pid = {}
    for idx, p in enumerate(tho_pids):
        by_tho_pid.setdefault(int(p), []).append(idx)
    spliced_preds = []
    spliced_labels = []
    for i, im in enumerate(pred_imgs):
        same_cands = [j for j in by_tho_pid[tho_pids[i]] if j != i]
        if same_cands:
            donor_idx = same_cands[int(rng.integers(0, len(same_cands)))]
        else:
            donor_idx = tho_other_idx[i]
        sp_im, _, _, sp_lbl = apply_splice_patch(im, pred_imgs[donor_idx], rng, tissue_mask=tho_px_masks[i])
        spliced_preds.append(sp_im)
        spliced_labels.append(sp_lbl)
    sp_lbl_arr = np.stack(spliced_labels, axis=0)

    sp_maps_true = _score_critic_maps(critic, tho_src_true, spliced_preds, device, bs=batch_size)
    sp_maps_other = _score_critic_maps(critic, tho_src_other, spliced_preds, device, bs=batch_size)
    sp_maps_blank = _score_critic_maps(critic, tho_src_blank, spliced_preds, device, bs=batch_size)

    loc_cell_auroc_pt, loc_cell_auroc_bt = _bootstrap_auroc(
        sp_maps_true, sp_lbl_arr, tho_cell_w, tho_cell_pid_idx, len(tho_uniq_pids), tho_boot_m
    )
    loc_cell_ap_pt, loc_cell_ap_bt = _bootstrap_ap(sp_maps_true, sp_lbl_arr, tho_cell_w, tho_cell_pid_idx, tho_boot_m)
    loc_other_pt, loc_other_bt = _bootstrap_auroc(
        sp_maps_other, sp_lbl_arr, tho_cell_w, tho_cell_pid_idx, len(tho_uniq_pids), tho_boot_m
    )
    loc_blank_pt, loc_blank_bt = _bootstrap_auroc(
        sp_maps_blank, sp_lbl_arr, tho_cell_w, tho_cell_pid_idx, len(tho_uniq_pids), tho_boot_m
    )

    sp_crop_scores = _crop_scores_from_maps(sp_maps_true, tho_cell_w)
    loc_crop_scores_all = np.concatenate([gen_clean_scores, sp_crop_scores])
    loc_crop_labels_all = np.concatenate(
        [np.zeros(len(tho_imgs), dtype=np.int32), np.ones(len(tho_imgs), dtype=np.int32)]
    )
    loc_crop_w_all = np.concatenate([tho_crop_w, tho_crop_w])
    loc_crop_p_all = np.concatenate([tho_pid_idx, tho_pid_idx])
    loc_crop_auroc_pt, loc_crop_auroc_bt = _bootstrap_auroc(
        loc_crop_scores_all, loc_crop_labels_all, loc_crop_w_all, loc_crop_p_all, len(tho_uniq_pids), tho_boot_m
    )
    loc_crop_ap_pt, loc_crop_ap_bt = _bootstrap_ap(
        loc_crop_scores_all, loc_crop_labels_all, loc_crop_w_all, loc_crop_p_all, tho_boot_m
    )

    del critic, generator
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    return {
        "schema": DETECTOR_AUDIT_SCHEMA,
        "scope_disclaimer": SCOPE_DISCLAIMER,
        "bank_dir": str(Path(bank_dir)),
        "critic_path": str(Path(critic_path)),
        "critic_sha256": sha256_file(critic_path),
        "generator_path": str(Path(generator_path)),
        "generator_sha256": sha256_file(generator_path),
        "device": device_label(device),
        "seed": int(seed),
        "n_boot": int(n_boot),
        "max_crops": int(max_crops),
        "n_val_he_crops": len(he_imgs),
        "n_val_he_patients": len(he_uniq_pids),
        "n_val_tho_crops": len(tho_imgs),
        "n_val_tho_patients": len(tho_uniq_pids),
        "renderer": "weighted_gray_random_weights_gamma_lowfreq_shading",
        "cell_grid": [grid_h, grid_w],
        "top_k_frac": TOP_K_FRAC,
        "clean_target_fpr": CLEAN_TARGET_FPR,
        "real_he_edits": {
            "per_edit": per_edit_report,
            "mean_cell_auroc": _summarize_boot(mean_cell_auroc_pt, mean_cell_auroc_bt),
            "mean_cell_ap": _summarize_boot(mean_cell_ap_pt, mean_cell_ap_bt),
            "mean_crop_auroc": _summarize_boot(mean_crop_auroc_pt, mean_crop_auroc_bt),
            "mean_crop_ap": _summarize_boot(mean_crop_ap_pt, mean_crop_ap_bt),
            "clean_5pct_threshold": _clean_float(clean_tau),
            "clean_fpr_at_threshold": _clean_float(clean_fpr),
            "sham_fpr_pooled_at_5pct_clean": _summarize_boot(sham_pool_pt, sham_pool_bt),
        },
        "real_tho_generator": {
            "same_patient_wrong_source": same_patient_report,
            "splice_localisation": {
                "n_crops": len(tho_imgs),
                "n_patients": len(tho_uniq_pids),
                "cell_auroc": _summarize_boot(loc_cell_auroc_pt, loc_cell_auroc_bt),
                "cell_ap": _summarize_boot(loc_cell_ap_pt, loc_cell_ap_bt),
                "crop_auroc": _summarize_boot(loc_crop_auroc_pt, loc_crop_auroc_bt),
                "crop_ap": _summarize_boot(loc_crop_ap_pt, loc_crop_ap_bt),
            },
        },
        "unary_shortcut_audit": {
            "real_he_edits": {
                "per_edit": unary_he_per_edit,
                "mean_true_source_cell_auroc": _summarize_boot(mean_cell_auroc_pt, mean_cell_auroc_bt),
                "mean_other_patient_source_cell_auroc": _summarize_boot(mean_other_pt, mean_other_bt),
                "mean_blank_source_cell_auroc": _summarize_boot(mean_blank_pt, mean_blank_bt),
                "mean_gap_vs_other_patient": _summarize_boot(
                    mean_cell_auroc_pt - mean_other_pt, mean_cell_auroc_bt - mean_other_bt
                ),
                "mean_gap_vs_blank": _summarize_boot(
                    mean_cell_auroc_pt - mean_blank_pt, mean_cell_auroc_bt - mean_blank_bt
                ),
            },
            "generator_splice_localisation": {
                "true_source_cell_auroc": _summarize_boot(loc_cell_auroc_pt, loc_cell_auroc_bt),
                "other_patient_source_cell_auroc": _summarize_boot(loc_other_pt, loc_other_bt),
                "blank_source_cell_auroc": _summarize_boot(loc_blank_pt, loc_blank_bt),
                "gap_vs_other_patient": _summarize_boot(
                    loc_cell_auroc_pt - loc_other_pt, loc_cell_auroc_bt - loc_other_bt
                ),
                "gap_vs_blank": _summarize_boot(
                    loc_cell_auroc_pt - loc_blank_pt, loc_cell_auroc_bt - loc_blank_bt
                ),
            },
        },
        "created_utc": utc_now(),
    }


def audit_critic_main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--critic", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-crops", type=int, default=400)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)
    try:
        refuse_test_bank_path(args.bank)
        dev = pick_eval_device(args.device, allow_cpu=args.allow_cpu)
        report = run_detector_audit(
            critic_path=args.critic,
            generator_path=args.generator,
            bank_dir=args.bank,
            device=dev,
            max_crops=args.max_crops,
            seed=args.seed,
            n_boot=args.n_boot,
            batch_size=args.batch_size,
        )
        write_json(args.out, report)
        print(format_audit_table(report))
        return 0
    except (EvalRefusedError, OSError, RuntimeError, ValueError) as exc:
        print(f"REFUSED: {redact_text(exc)}", file=sys.stderr)
        return 2
