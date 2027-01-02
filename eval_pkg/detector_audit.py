import argparse
import hashlib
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
from eval_pkg.match_critic import (
    D4_NAMES,
    d4_apply,
    d4_inverse,
    load_match_critic,
    source_repr,
    tho_source_repr,
)
from eval_pkg.metrics import run_generator_on_crops
from eval_pkg.photometry import (
    compute_adaptive_tissue_glass_masks,
    laplacian_3x3,
    luma_u8_f64,
)

DETECTOR_AUDIT_SCHEMA = "detector_audit_v1"
GENERATOR_ARCHS = ("proposed", "cut", "cyclegan", "gcgan")
SCOPE_DISCLAIMER = (
    "This audit measures spatial correspondence sensitivity between source structure "
    "and H&E output, not biological correctness."
)
HEADLINE_EDIT_TYPES = ("elastic_warp", "rotated_patch")
BLUR_PROBE_EDIT = "region_blur_merge"
EDIT_TYPES = ("elastic_warp", "rotated_patch", "region_blur_merge")
SOURCE_FREE_FEATURES = ("neg_lap_energy", "pos_lap_energy", "neg_variance")
TOP_K_FRAC = 0.10
CLEAN_TARGET_FPR = 0.05
CELL_STRIDE = 8
MIN_CELL_DIFF_U8 = 2.0
AP_BOOT_MAX_BINS = 2048


def refuse_test_bank_path(path):
    raw = Path(path)
    candidates = [raw]
    try:
        candidates.append(raw.resolve())
    except OSError:
        pass
    for cand in candidates:
        if any("10x_test" in part.strip().lower() for part in cand.parts):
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


def _extract_safe_record(rec, img_u8):
    crop_sha = rec.get("crop_sha256")
    if not isinstance(crop_sha, str) or not crop_sha.strip():
        crop_sha = hashlib.sha256(np.ascontiguousarray(img_u8).tobytes()).hexdigest()
    else:
        crop_sha = crop_sha.strip().lower()
    image_md5 = rec.get("image_md5")
    if isinstance(image_md5, str) and image_md5.strip():
        image_md5 = image_md5.strip().lower()
    else:
        image_md5 = None
    y0 = rec.get("y0") if type(rec.get("y0")) is int else None
    x0 = rec.get("x0") if type(rec.get("x0")) is int else None
    return {
        "patient_id": int(rec["patient_id"]),
        "crop_sha256": crop_sha,
        "image_md5": image_md5,
        "y0": y0,
        "x0": x0,
    }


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
    tho_safe_recs = [_extract_safe_record(tho_recs[idx], img) for idx, img in zip(tho_sel, tho_imgs)]
    he_safe_recs = [_extract_safe_record(he_recs[idx], img) for idx, img in zip(he_sel, he_imgs)]
    tho_pids = [r["patient_id"] for r in tho_safe_recs]
    he_pids = [r["patient_id"] for r in he_safe_recs]
    if len(set(he_pids)) < 2 or len(set(tho_pids)) < 2:
        raise EvalRefusedError("validation bank requires at least 2 distinct patients per domain")
    return {
        "tho": tho_imgs,
        "tho_pids": tho_pids,
        "tho_records": tho_safe_recs,
        "he": he_imgs,
        "he_pids": he_pids,
        "he_records": he_safe_recs,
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


def _catmull_rom_sample_np(img_f32, ys, xs):
    h, w = img_f32.shape[:2]
    ys_c = np.clip(ys.astype(np.float32, copy=False), 0.0, float(h - 1))
    xs_c = np.clip(xs.astype(np.float32, copy=False), 0.0, float(w - 1))
    y0 = np.floor(ys_c).astype(np.int32)
    x0 = np.floor(xs_c).astype(np.int32)
    ty = (ys_c - y0).astype(np.float32)
    tx = (xs_c - x0).astype(np.float32)

    def _w(t):
        t2 = t * t
        t3 = t2 * t
        return (
            -0.5 * t + t2 - 0.5 * t3,
            1.0 - 2.5 * t2 + 1.5 * t3,
            0.5 * t + 2.0 * t2 - 1.5 * t3,
            -0.5 * t2 + 0.5 * t3,
        )

    wy = _w(ty)
    wx = _w(tx)
    iy = [np.clip(y0 + d, 0, h - 1) for d in (-1, 0, 1, 2)]
    ix = [np.clip(x0 + d, 0, w - 1) for d in (-1, 0, 1, 2)]
    out = np.zeros((h, w, img_f32.shape[2]), dtype=np.float32)
    for r in range(4):
        row = np.zeros_like(out)
        for c in range(4):
            row += img_f32[iy[r], ix[c]] * wx[c][..., None]
        out += row * wy[r][..., None]
    return out


def matched_identity_resample(img_u8):
    h, w = img_u8.shape[:2]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    f = img_u8.astype(np.float32)
    s1 = _bilinear_sample_np(f, yy + 0.5, xx + 0.5)
    s2 = _bilinear_sample_np(s1, yy - 0.5, xx - 0.5)
    return np.clip(np.rint(s2), 0.0, 255.0).astype(np.uint8)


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


def _elliptical_feathered_mask(h, w, cy, cx, ry, rx, feather_px=None):
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    d = np.sqrt(((yy - float(cy)) / float(ry)) ** 2 + ((xx - float(cx)) / float(rx)) ** 2)
    if feather_px is None:
        feather_px = max(2.0, min(11.5, 0.03 * float(min(h, w))))
    inner_frac = max(0.65, 1.0 - float(feather_px) / max(min(float(ry), float(rx)), 1.0))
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
    if s_min < 48.0:
        r_lo = max(0.24 * s_min, 8.0)
        r_hi = max(r_lo + 1.0, 0.36 * s_min)
    elif s_min < 128.0:
        r_lo = max(0.22 * s_min, 14.0)
        r_hi = max(r_lo + 1.0, min(0.30 * s_min, 0.36 * s_min))
    else:
        r_lo = 0.20 * s_min
        r_hi = 0.28 * s_min
    ry = float(rng.uniform(r_lo, r_hi))
    rx = float(rng.uniform(r_lo, r_hi))
    return ry, rx


def _labels_and_valid(alpha, base_u8, edited_u8, sham=False, min_diff=MIN_CELL_DIFF_U8):
    h, w = alpha.shape
    gh, gw = h // CELL_STRIDE, w // CELL_STRIDE
    if sham:
        return np.zeros((gh, gw), dtype=np.int32), np.ones((gh, gw), dtype=bool)
    ca = _cell_mean(alpha)
    diff_px = np.abs(edited_u8.astype(np.float32) - base_u8.astype(np.float32)).mean(axis=-1)
    cdiff = _cell_mean(diff_px)
    outside = ca <= 0.001
    inside = ca >= 0.999
    pos = inside & (cdiff >= float(min_diff))
    valid = outside | pos
    return pos.astype(np.int32), valid


def _apply_sham_nuisance(base_u8, alpha, support, rng):
    f = base_u8.astype(np.float32)
    signs_g = rng.choice([-1.0, 1.0], size=3).astype(np.float32)
    gain = (1.0 + signs_g * rng.uniform(0.018, 0.04, size=3)).astype(np.float32)
    signs_o = rng.choice([-1.0, 1.0], size=3).astype(np.float32)
    offset = (signs_o * rng.uniform(2.0, 4.5, size=3)).astype(np.float32)
    jittered = np.clip(f * gain[None, None, :] + offset[None, None, :], 0.0, 255.0)
    blended = f * (1.0 - alpha[..., None]) + jittered * alpha[..., None]
    out = base_u8.copy()
    out[support] = np.clip(np.rint(blended[support]), 0.0, 255.0).astype(np.uint8)
    labels, valid = _labels_and_valid(alpha, base_u8, out, sham=True)
    return out, alpha, support, labels, valid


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


def apply_elastic_warp(img_u8, rng, tissue_mask=None, sham=False, already_resampled=False):
    base_u8 = img_u8 if already_resampled else matched_identity_resample(img_u8)
    h, w = base_u8.shape[:2]
    ry, rx = _sample_radii(h, w, rng)
    margin = max(2, int(math.ceil(max(ry, rx))) + 2)
    cy, cx = _sample_edit_center(h, w, margin, tissue_mask, rng)
    alpha, support = _elliptical_feathered_mask(h, w, cy, cx, ry, rx)
    if sham:
        return _apply_sham_nuisance(base_u8, alpha, support, rng)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    d = np.sqrt(((yy - float(cy)) / float(ry)) ** 2 + ((xx - float(cx)) / float(rx)) ** 2)
    theta_mag = float(np.clip(rng.uniform(7.5, 11.5) / max(0.35 * min(ry, rx), 1.0), 0.22, 0.85))
    theta0 = theta_mag * (1.0 if rng.random() < 0.5 else -1.0)
    env = np.where(d < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(d, 0.0, 1.0))), 0.0).astype(np.float32)
    th = theta0 * env
    dy_c = yy - float(cy)
    dx_c = xx - float(cx)
    ys = float(cy) + dy_c * np.cos(th) - dx_c * np.sin(th)
    xs = float(cx) + dy_c * np.sin(th) + dx_c * np.cos(th)
    f = base_u8.astype(np.float32)
    warped = _catmull_rom_sample_np(f, ys, xs)
    lp_w = _gaussian_blur_np(warped, 1.0)
    hp_w = warped - lp_w
    g_o = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    g_w = 0.299 * warped[..., 0] + 0.587 * warped[..., 1] + 0.114 * warped[..., 2]
    core = alpha >= 0.999
    ref_mask = core if np.any(core) else support
    e_o = float(np.mean(laplacian_3x3(g_o)[ref_mask] ** 2))
    e_w = float(np.mean(laplacian_3x3(g_w)[ref_mask] ** 2))
    gain = float(np.clip(math.sqrt(e_o / e_w), 0.90, 1.25)) if (e_o > 1e-6 and e_w > 1e-6) else 1.0
    restored = lp_w + gain * hp_w
    out = base_u8.copy()
    out[support] = np.clip(np.rint(restored[support]), 0.0, 255.0).astype(np.uint8)
    labels, valid = _labels_and_valid(alpha, base_u8, out, sham=False)
    return out, alpha, support, labels, valid


def apply_rotated_patch(img_u8, rng, tissue_mask=None, sham=False, already_resampled=False):
    base_u8 = img_u8 if already_resampled else matched_identity_resample(img_u8)
    h, w = base_u8.shape[:2]
    ry, rx = _sample_radii(h, w, rng)
    margin = max(2, int(math.ceil(max(ry, rx))) + 1)
    cy, cx = _sample_edit_center(h, w, margin, tissue_mask, rng)
    alpha, support = _elliptical_feathered_mask(h, w, cy, cx, ry, rx)
    if sham:
        return _apply_sham_nuisance(base_u8, alpha, support, rng)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    angle_deg = int(rng.choice([90, 180]))
    if angle_deg == 90:
        ys = float(cy) - (xx - float(cx))
        xs = float(cx) + (yy - float(cy))
    else:
        ys = 2.0 * float(cy) - yy
        xs = 2.0 * float(cx) - xx
    img_f = base_u8.astype(np.float32)
    rot_f = _bilinear_sample_np(img_f, ys, xs)
    blended = img_f * (1.0 - alpha[..., None]) + rot_f * alpha[..., None]
    out = base_u8.copy()
    out[support] = np.clip(np.rint(blended[support]), 0.0, 255.0).astype(np.uint8)
    labels, valid = _labels_and_valid(alpha, base_u8, out, sham=False)
    return out, alpha, support, labels, valid


def apply_region_blur_merge(img_u8, rng, tissue_mask=None, sham=False, already_resampled=False):
    base_u8 = img_u8 if already_resampled else matched_identity_resample(img_u8)
    h, w = base_u8.shape[:2]
    s_min = float(min(h, w))
    ry, rx = _sample_radii(h, w, rng)
    margin = max(2, int(math.ceil(max(ry, rx))) + 1)
    cy, cx = _sample_edit_center(h, w, margin, tissue_mask, rng)
    alpha, support = _elliptical_feathered_mask(h, w, cy, cx, ry, rx)
    if sham:
        return _apply_sham_nuisance(base_u8, alpha, support, rng)
    sigma = max(2.0, float(rng.uniform(0.022, 0.036) * s_min))
    img_f = base_u8.astype(np.float32)
    blurred = _gaussian_blur_np(img_f, sigma)
    blended = img_f * (1.0 - alpha[..., None]) + blurred * alpha[..., None]
    out = base_u8.copy()
    out[support] = np.clip(np.rint(blended[support]), 0.0, 255.0).astype(np.uint8)
    labels, valid = _labels_and_valid(alpha, base_u8, out, sham=False)
    return out, alpha, support, labels, valid


def apply_splice_patch(target_u8, donor_u8, rng, tissue_mask=None, already_resampled=False):
    base_u8 = target_u8 if already_resampled else matched_identity_resample(target_u8)
    donor_base = donor_u8 if already_resampled else matched_identity_resample(donor_u8)
    h, w = base_u8.shape[:2]
    ry, rx = _sample_radii(h, w, rng)
    margin = max(2, int(math.ceil(max(ry, rx))) + 1)
    cy, cx = _sample_edit_center(h, w, margin, tissue_mask, rng)
    alpha, support = _elliptical_feathered_mask(h, w, cy, cx, ry, rx)
    ys_s, xs_s = np.nonzero(support)
    y0, y1 = int(ys_s.min()), int(ys_s.max()) + 1
    x0, x1 = int(xs_s.min()), int(xs_s.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    dy0 = int(rng.integers(0, h - bh + 1))
    dx0 = int(rng.integers(0, w - bw + 1))
    base_f = base_u8.astype(np.float32)
    donor_aligned = base_f.copy()
    donor_aligned[y0:y1, x0:x1] = donor_base[dy0 : dy0 + bh, dx0 : dx0 + bw].astype(np.float32)
    blended = base_f * (1.0 - alpha[..., None]) + donor_aligned * alpha[..., None]
    out = base_u8.copy()
    out[support] = np.clip(np.rint(blended[support]), 0.0, 255.0).astype(np.uint8)
    labels, valid = _labels_and_valid(alpha, base_u8, out, sham=False)
    return out, alpha, support, labels, valid


EDIT_FUNCTIONS = {
    "elastic_warp": apply_elastic_warp,
    "rotated_patch": apply_rotated_patch,
    "region_blur_merge": apply_region_blur_merge,
}


def _validate_scores_labels_weights(scores, labels, weights):
    s = np.asarray(scores, dtype=np.float64).ravel()
    y_raw = np.asarray(labels).ravel()
    w = np.ones_like(s, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if s.size != y_raw.size or s.size != w.size:
        raise ValueError("scores, labels, and weights must have identical length")
    if not np.isfinite(w).all() or np.any(w < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    keep = w > 0.0
    s_k = s[keep]
    y_k = y_raw[keep]
    w_k = w[keep]
    if s_k.size == 0:
        return s_k, np.empty(0, dtype=np.int32), w_k
    if not np.isfinite(s_k).all():
        raise ValueError("scores contain non-finite values")
    if y_k.dtype.kind == "f" and not np.all(np.isfinite(y_k)):
        raise ValueError("labels contain non-finite values")
    if not np.all((y_k == 0) | (y_k == 1)):
        raise ValueError("labels must be binary {0, 1}")
    return s_k, y_k.astype(np.int32), w_k


def weighted_auroc(scores, labels, weights=None):
    s, y, w = _validate_scores_labels_weights(scores, labels, weights)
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
    s, y, w = _validate_scores_labels_weights(scores, labels, weights)
    if s.size == 0:
        return float("nan")
    pos_w = w * (y == 1)
    neg_w = w * (y == 0)
    p_tot = float(pos_w.sum())
    n_tot = float(neg_w.sum())
    if p_tot <= 0.0 or n_tot <= 0.0:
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
    if v.size != w.size:
        raise ValueError("values and weights must have identical length")
    if not np.isfinite(w).all() or np.any(w < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    keep = w > 0.0
    if not np.any(keep):
        return float("nan")
    v = v[keep]
    w = w[keep]
    if not np.isfinite(v).all():
        raise ValueError("values contain non-finite entries")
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
    if s.size != w.size:
        raise ValueError("scores and weights must have identical length")
    if not np.isfinite(w).all() or np.any(w < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    keep = w > 0.0
    if not np.any(keep):
        return float("nan"), float("nan")
    s = s[keep]
    w = w[keep]
    if not np.isfinite(s).all():
        raise ValueError("scores contain non-finite values")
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
    if s.size != w.size:
        raise ValueError("scores and weights must have identical length")
    if not np.isfinite(w).all() or np.any(w < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    keep = w > 0.0
    if not np.any(keep) or not math.isfinite(float(threshold)):
        return float("nan")
    s = s[keep]
    w = w[keep]
    if not np.isfinite(s).all():
        raise ValueError("scores contain non-finite values")
    return float(w[s > float(threshold)].sum() / float(w.sum()))


def _clean_float(val):
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _make_boot_multiplicity(n_patients, n_boot, rng):
    if int(n_boot) < 1:
        raise ValueError("n_boot must be >= 1")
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
    s_raw = np.asarray(scores, dtype=np.float64).ravel()
    w_raw = np.asarray(weights, dtype=np.float64).ravel()
    p_raw = np.asarray(pid_idx, dtype=np.int32).ravel()
    if s_raw.size != p_raw.size:
        raise ValueError("pid_idx length does not match scores")
    s, y, w = _validate_scores_labels_weights(s_raw, labels, w_raw)
    p = p_raw[w_raw > 0.0]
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


def _bootstrap_ap(scores, labels, weights, pid_idx, boot_m, max_bins=AP_BOOT_MAX_BINS):
    s_raw = np.asarray(scores, dtype=np.float64).ravel()
    w_raw = np.asarray(weights, dtype=np.float64).ravel()
    p_raw = np.asarray(pid_idx, dtype=np.int32).ravel()
    if s_raw.size != p_raw.size:
        raise ValueError("pid_idx length does not match scores")
    s, y, w = _validate_scores_labels_weights(s_raw, labels, w_raw)
    p = p_raw[w_raw > 0.0]
    n_patients = int(boot_m.shape[1])
    if s.size == 0:
        return float("nan"), np.full(len(boot_m), np.nan, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    w_ord = w[order]
    p_ord = p[order]
    pos_ord = w_ord * (y_ord == 1)
    neg_ord = w_ord * (y_ord == 0)
    change = np.flatnonzero(s_ord[1:] != s_ord[:-1])
    starts = np.concatenate(([0], change + 1))
    end_idx = np.concatenate((change, [s_ord.size - 1]))
    cum_p0 = np.cumsum(pos_ord)[end_idx]
    cum_t0 = np.cumsum(w_ord)[end_idx]
    p_tot0 = float(cum_p0[-1])
    n_tot0 = float(neg_ord.sum())
    if p_tot0 > 0.0 and n_tot0 > 0.0:
        dp0 = np.diff(cum_p0, prepend=0.0)
        m0 = dp0 > 0.0
        point = float(np.sum(dp0[m0] * (cum_p0[m0] / cum_t0[m0])) / p_tot0)
    else:
        point = float("nan")
    n_grp = starts.size
    if n_grp <= int(max_bins):
        lengths = np.diff(np.concatenate((starts, [s_ord.size])))
        bin_id = np.repeat(np.arange(n_grp, dtype=np.int32), lengths)
        n_bins = n_grp
    else:
        edges = np.linspace(0, n_grp, int(max_bins) + 1, dtype=np.int64)
        bin_starts = starts[edges[:-1]]
        bin_ends = np.concatenate((starts[edges[1:-1]], [s_ord.size]))
        lengths = bin_ends - bin_starts
        bin_id = np.repeat(np.arange(int(max_bins), dtype=np.int32), lengths)
        n_bins = int(max_bins)
    a_mat = np.zeros((n_bins, n_patients), dtype=np.float64)
    n_mat = np.zeros((n_bins, n_patients), dtype=np.float64)
    np.add.at(a_mat, (bin_id, p_ord), pos_ord)
    np.add.at(n_mat, (bin_id, p_ord), neg_ord)
    t_mat = a_mat + n_mat
    vals = np.full(len(boot_m), np.nan, dtype=np.float64)
    boot_chunk = 128
    for b0 in range(0, len(boot_m), boot_chunk):
        b1 = min(len(boot_m), b0 + boot_chunk)
        mb = boot_m[b0:b1].T
        pb = a_mat @ mb
        nb = n_mat @ mb
        tb = t_mat @ mb
        cp = np.cumsum(pb, axis=0)
        ct = np.cumsum(tb, axis=0)
        ptot = cp[-1]
        ntot = nb.sum(axis=0)
        valid_b = (ptot > 0.0) & (ntot > 0.0)
        if np.any(valid_b):
            prec = np.where(ct > 0.0, cp / np.where(ct > 0.0, ct, 1.0), 0.0)
            ap_blk = np.sum(pb * prec, axis=0) / np.where(valid_b, ptot, 1.0)
            vals[b0:b1] = np.where(valid_b, ap_blk, np.nan)
    return point, vals


def _crossfit_sham_fpr(clean_s, clean_w, clean_p, sham_s, sham_w, sham_p, n_patients, boot_m, target_fpr=CLEAN_TARGET_FPR):
    taus = []
    clean_num = 0.0
    clean_den = 0.0
    sham_num = 0.0
    sham_den = 0.0
    for pid in range(n_patients):
        tr_mask = clean_p != pid
        va_clean = clean_p == pid
        va_sham = sham_p == pid
        if not np.any(tr_mask):
            continue
        tau_p, _ = clean_fpr_threshold(clean_s[tr_mask], clean_w[tr_mask], target_fpr=target_fpr)
        if not math.isfinite(tau_p):
            continue
        taus.append(tau_p)
        if np.any(va_clean):
            cw = clean_w[va_clean]
            clean_num += float(cw[clean_s[va_clean] > tau_p].sum())
            clean_den += float(cw.sum())
        if np.any(va_sham):
            sw = sham_w[va_sham]
            sham_num += float(sw[sham_s[va_sham] > tau_p].sum())
            sham_den += float(sw.sum())
    med_tau = float(np.median(taus)) if taus else float("nan")
    clean_fpr = (clean_num / clean_den) if clean_den > 0.0 else float("nan")
    sham_fpr = (sham_num / sham_den) if sham_den > 0.0 else float("nan")

    vals = np.full(len(boot_m), np.nan, dtype=np.float64)
    for b in range(len(boot_m)):
        m = boot_m[b]
        active = np.flatnonzero(m > 0.0)
        if active.size < 2:
            continue
        cw_all = clean_w * m[clean_p]
        sw_all = sham_w * m[sham_p]
        b_num = 0.0
        b_den = 0.0
        for pid in active:
            tr_w = np.where(clean_p != pid, cw_all, 0.0)
            if float(tr_w.sum()) <= 0.0:
                continue
            tau_bp, _ = clean_fpr_threshold(clean_s, tr_w, target_fpr=target_fpr)
            if not math.isfinite(tau_bp):
                continue
            va_sham = sham_p == pid
            if np.any(va_sham):
                sw = sw_all[va_sham]
                b_num += float(sw[sham_s[va_sham] > tau_bp].sum())
                b_den += float(sw.sum())
        if b_den > 0.0:
            vals[b] = b_num / b_den
    return med_tau, clean_fpr, sham_fpr, vals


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
            mt_np = (mt[:, 0] > 0.5).cpu().numpy()
            cw_np = cw[:, 0].cpu().numpy()
            for j in range(mt_np.shape[0]):
                px_masks.append(mt_np[j])
                cell_weights.append(cw_np[j].astype(np.float64))
    cw_arr = np.stack(cell_weights, axis=0)
    crop_w = cw_arr.mean(axis=(1, 2))
    return px_masks, cw_arr, crop_w


def _imgs_to_m11_tensor(imgs_u8, device):
    batch = np.stack([im.astype(np.float32) / 127.5 - 1.0 for im in imgs_u8], axis=0)
    return torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).to(device)


def _compute_rendered_sources_batched(he_imgs, rng, device, bs=16):
    outs = []
    with torch.no_grad():
        for i in range(0, len(he_imgs), bs):
            batch_I = np.stack([render_source_variant(im, rng) for im in he_imgs[i : i + bs]], axis=0)
            t = torch.from_numpy(np.ascontiguousarray(batch_I[:, None, :, :])).to(device)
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


def _score_critic_maps(critic, sources_np, outputs_u8, device, bs=8, src_indices=None, blank_source=False):
    maps = []
    with torch.no_grad():
        for i in range(0, len(outputs_u8), bs):
            chunk = outputs_u8[i : i + bs]
            o_t = _imgs_to_m11_tensor(chunk, device)
            if blank_source:
                s_t = torch.zeros((len(chunk), 2, o_t.shape[2], o_t.shape[3]), dtype=torch.float32, device=device)
            elif src_indices is not None:
                idx_sl = src_indices[i : i + bs]
                s_t = torch.from_numpy(np.ascontiguousarray(sources_np[idx_sl].astype(np.float32))).to(device)
            else:
                s_t = torch.from_numpy(np.ascontiguousarray(sources_np[i : i + bs].astype(np.float32))).to(device)
            logits = critic(s_t, o_t)[:, 0].float()
            if not bool(torch.isfinite(logits).all()):
                raise EvalRefusedError("MatchCritic produced non-finite logits")
            maps.append(logits.cpu().numpy().astype(np.float64))
    return np.concatenate(maps, axis=0)


def _score_critic_maps_d4(critic, sources_np, outputs_u8, device, tid, bs=8):
    maps = []
    with torch.no_grad():
        for i in range(0, len(outputs_u8), bs):
            chunk = outputs_u8[i : i + bs]
            o_t = d4_apply(_imgs_to_m11_tensor(chunk, device), tid)
            s_t = torch.from_numpy(np.ascontiguousarray(sources_np[i : i + bs].astype(np.float32))).to(device)
            s_t = d4_apply(s_t, tid)
            logits = critic(s_t, o_t)[:, 0].float()
            if not bool(torch.isfinite(logits).all()):
                raise EvalRefusedError("MatchCritic produced non-finite logits")
            maps.append(d4_inverse(logits, tid).cpu().numpy().astype(np.float64))
    return np.concatenate(maps, axis=0)


def weighted_pearson_corr(a, b, weights):
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    vw = np.asarray(weights, dtype=np.float64).ravel()
    if va.size != vb.size or va.size != vw.size:
        raise ValueError("arrays and weights must have identical length")
    keep = vw > 0.0
    if int(keep.sum()) < 2:
        return float("nan")
    va = va[keep]
    vb = vb[keep]
    vw = vw[keep]
    w_sum = float(vw.sum())
    if w_sum <= 0.0:
        return float("nan")
    ma = float(np.sum(vw * va) / w_sum)
    mb = float(np.sum(vw * vb) / w_sum)
    da = va - ma
    db = vb - mb
    var_a = float(np.sum(vw * da * da))
    var_b = float(np.sum(vw * db * db))
    if var_a <= 1e-18 or var_b <= 1e-18:
        return float("nan")
    cov = float(np.sum(vw * da * db))
    return float(np.clip(cov / math.sqrt(var_a * var_b), -1.0, 1.0))


def _crop_scores_from_maps(logit_maps, cell_weights, frac=TOP_K_FRAC):
    return np.asarray(
        [top_k_weighted_mean(logit_maps[i], cell_weights[i], frac=frac) for i in range(len(logit_maps))],
        dtype=np.float64,
    )


def _source_free_cell_maps(img_u8):
    g = luma_u8_f64(img_u8)
    h, w = g.shape
    gh, gw = h // CELL_STRIDE, w // CELL_STRIDE
    lap = laplacian_3x3(g)
    lap_e = (lap * lap).reshape(gh, CELL_STRIDE, gw, CELL_STRIDE).mean(axis=(1, 3))
    var = g.reshape(gh, CELL_STRIDE, gw, CELL_STRIDE).var(axis=(1, 3))
    return {
        "neg_lap_energy": -lap_e,
        "pos_lap_energy": lap_e,
        "neg_variance": -var,
    }


def _compute_clean_source_free_crops(imgs_u8, cell_weights):
    out = {k: np.empty(len(imgs_u8), dtype=np.float64) for k in SOURCE_FREE_FEATURES}
    for i, im in enumerate(imgs_u8):
        fmap = _source_free_cell_maps(im)
        for k in SOURCE_FREE_FEATURES:
            out[k][i] = top_k_weighted_mean(fmap[k], cell_weights[i], frac=TOP_K_FRAC)
    return out


def _eval_source_free_baseline(clean_sf_crops, edited_imgs, labels_arr, valid_arr, cell_w, crop_w):
    eff_cell_w = cell_w * valid_arr.astype(np.float64)
    n = len(edited_imgs)
    crop_labels = np.concatenate([np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)])
    crop_weights = np.concatenate([crop_w, crop_w])
    per_feat_maps = {k: [] for k in SOURCE_FREE_FEATURES}
    for im in edited_imgs:
        fmap = _source_free_cell_maps(im)
        for k in SOURCE_FREE_FEATURES:
            per_feat_maps[k].append(fmap[k])
    res = {}
    for k in SOURCE_FREE_FEATURES:
        arr = np.stack(per_feat_maps[k], axis=0)
        cell_auc = weighted_auroc(arr, labels_arr, eff_cell_w)
        ed_crops = _crop_scores_from_maps(arr, cell_w)
        crop_auc = weighted_auroc(np.concatenate([clean_sf_crops[k], ed_crops]), crop_labels, crop_weights)
        res[k] = {
            "cell_auroc": _clean_float(cell_auc),
            "crop_auroc": _clean_float(crop_auc),
        }
    return res


def _tiles_overlap(rec_a, rec_b, crop_size):
    if rec_a["image_md5"] is None or rec_b["image_md5"] is None:
        return False
    if rec_a["image_md5"] != rec_b["image_md5"]:
        return False
    ya, xa = rec_a["y0"], rec_a["x0"]
    yb, xb = rec_b["y0"], rec_b["x0"]
    if ya is None or xa is None or yb is None or xb is None:
        return False
    return abs(ya - yb) < int(crop_size) and abs(xa - xb) < int(crop_size)


def _other_patient_indices(pids, recs, rng):
    out = []
    n_dup_fallback = 0
    for i, p in enumerate(pids):
        cands = [j for j, q in enumerate(pids) if q != p and recs[j]["crop_sha256"] != recs[i]["crop_sha256"]]
        if not cands:
            cands = [j for j, q in enumerate(pids) if q != p]
            n_dup_fallback += 1
        out.append(cands[int(rng.integers(0, len(cands)))])
    return out, n_dup_fallback


def _same_patient_wrong_indices(pids, recs, crop_size, rng):
    by_pid = {}
    for idx, p in enumerate(pids):
        by_pid.setdefault(int(p), []).append(idx)
    pairs = []
    n_single_pat = 0
    n_excl_dup_overlap = 0
    n_same_md5_fallback = 0
    for p in sorted(by_pid):
        idxs = by_pid[p]
        if len(idxs) < 2:
            n_single_pat += 1
            continue
        for i in idxs:
            ra = recs[i]
            non_dup = [
                j
                for j in idxs
                if j != i
                and recs[j]["crop_sha256"] != ra["crop_sha256"]
                and not _tiles_overlap(ra, recs[j], crop_size)
            ]
            if not non_dup:
                n_excl_dup_overlap += 1
                continue
            diff_md5 = [
                j
                for j in non_dup
                if ra["image_md5"] is None or recs[j]["image_md5"] is None or recs[j]["image_md5"] != ra["image_md5"]
            ]
            if diff_md5:
                j = diff_md5[int(rng.integers(0, len(diff_md5)))]
            else:
                j = non_dup[int(rng.integers(0, len(non_dup)))]
                n_same_md5_fallback += 1
            pairs.append((i, j))
    stats = {
        "n_excluded_single_crop_patients": n_single_pat,
        "n_excluded_duplicate_or_overlap_crops": n_excl_dup_overlap,
        "n_same_image_md5_fallbacks": n_same_md5_fallback,
    }
    return pairs, stats


def _choose_splice_donors(pids, recs, crop_size, rng):
    by_pid = {}
    for idx, p in enumerate(pids):
        by_pid.setdefault(int(p), []).append(idx)
    selected = []
    n_same_md5_fallback = 0
    n_cross_patient_fallback = 0
    n_excluded_duplicate = 0
    for i, p in enumerate(pids):
        ra = recs[i]
        same_pool = [
            j
            for j in by_pid[int(p)]
            if j != i
            and recs[j]["crop_sha256"] != ra["crop_sha256"]
            and not _tiles_overlap(ra, recs[j], crop_size)
        ]
        if same_pool:
            diff_md5 = [
                j
                for j in same_pool
                if ra["image_md5"] is None or recs[j]["image_md5"] is None or recs[j]["image_md5"] != ra["image_md5"]
            ]
            if diff_md5:
                donor = diff_md5[int(rng.integers(0, len(diff_md5)))]
            else:
                donor = same_pool[int(rng.integers(0, len(same_pool)))]
                n_same_md5_fallback += 1
            selected.append((i, donor))
            continue
        cross_pool = [
            j for j, q in enumerate(pids) if q != p and recs[j]["crop_sha256"] != ra["crop_sha256"]
        ]
        if cross_pool:
            donor = cross_pool[int(rng.integers(0, len(cross_pool)))]
            n_cross_patient_fallback += 1
            selected.append((i, donor))
        else:
            n_excluded_duplicate += 1
    stats = {
        "n_same_image_md5_fallbacks": n_same_md5_fallback,
        "n_cross_patient_donor_fallbacks": n_cross_patient_fallback,
        "n_excluded_duplicate_crops": n_excluded_duplicate,
    }
    return selected, stats


def _format_ci(entry):
    if entry is None or entry.get("value") is None:
        return "n/a"
    v = entry["value"]
    lo = entry.get("ci_low")
    hi = entry.get("ci_high")
    if lo is None or hi is None:
        return f"{v:.4f}"
    return f"{v:.4f} [{lo:.4f}, {hi:.4f}]"


def _fmt_sf_pair(sf_entry):
    if not isinstance(sf_entry, dict):
        return "n/a"
    parts = []
    for k, tag in (("neg_lap_energy", "-lapE"), ("pos_lap_energy", "+lapE"), ("neg_variance", "-var")):
        b = sf_entry.get(k) or {}
        c = b.get("cell_auroc")
        r = b.get("crop_auroc")
        cs = f"{c:.3f}" if c is not None else "n/a"
        rs = f"{r:.3f}" if r is not None else "n/a"
        parts.append(f"{tag}={cs}/{rs}")
    return " ".join(parts)


def format_audit_table(report):
    lines = [
        "MatchCritic Independent Audit Summary (validation bank only)",
        report["scope_disclaimer"],
        "",
        "Real H&E headline edits (independent renderer, matched sub-pixel resample):",
        f"{'Edit':<22} {'Cell AUROC [95% CI]':<26} {'Crop AUROC [95% CI]':<26} {'Cell AP [95% CI]':<26} {'Sham FPR@5% [95% CI]':<26}",
    ]
    he = report["real_he_edits"]
    for name in HEADLINE_EDIT_TYPES:
        row = he["per_edit"][name]
        lines.append(
            f"{name:<22} {_format_ci(row['cell_auroc']):<26} {_format_ci(row['crop_auroc']):<26} "
            f"{_format_ci(row['cell_ap']):<26} {_format_ci(row['sham_fpr_at_5pct_clean']):<26}"
        )
    lines.append(
        f"{'HEADLINE MEAN/POOLED':<22} {_format_ci(he['mean_cell_auroc']):<26} {_format_ci(he['mean_crop_auroc']):<26} "
        f"{_format_ci(he['mean_cell_ap']):<26} {_format_ci(he['sham_fpr_pooled_at_5pct_clean']):<26}"
    )
    blur = he["blur_sensitivity_probe"]
    lines.append("")
    lines.append("Blur sensitivity probe (excluded from headline mean):")
    lines.append(
        f"{BLUR_PROBE_EDIT:<22} {_format_ci(blur['cell_auroc']):<26} {_format_ci(blur['crop_auroc']):<26} "
        f"{_format_ci(blur['cell_ap']):<26} {_format_ci(blur['sham_fpr_at_5pct_clean']):<26}"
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
    lines.append("Unary shortcut audit (cell AUROC / crop AUROC):")
    lines.append(
        f"  headline H&E cell: true={_format_ci(he_ua['mean_true_source_cell_auroc'])} "
        f"other_pat={_format_ci(he_ua['mean_other_patient_source_cell_auroc'])} "
        f"blank={_format_ci(he_ua['mean_blank_source_cell_auroc'])} "
        f"gap_other={_format_ci(he_ua['mean_gap_vs_other_patient'])} "
        f"gap_blank={_format_ci(he_ua['mean_gap_vs_blank'])}"
    )
    lines.append(
        f"  headline H&E crop: true={_format_ci(he_ua['mean_true_source_crop_auroc'])} "
        f"other_pat={_format_ci(he_ua['mean_other_patient_source_crop_auroc'])} "
        f"blank={_format_ci(he_ua['mean_blank_source_crop_auroc'])} "
        f"gap_other={_format_ci(he_ua['mean_crop_gap_vs_other_patient'])} "
        f"gap_blank={_format_ci(he_ua['mean_crop_gap_vs_blank'])}"
    )
    lines.append(
        f"  generator splice cell: true={_format_ci(sp_ua['true_source_cell_auroc'])} "
        f"other_pat={_format_ci(sp_ua['other_patient_source_cell_auroc'])} "
        f"blank={_format_ci(sp_ua['blank_source_cell_auroc'])} "
        f"gap_other={_format_ci(sp_ua['gap_vs_other_patient'])} "
        f"gap_blank={_format_ci(sp_ua['gap_vs_blank'])}"
    )
    lines.append(
        f"  generator splice crop: true={_format_ci(sp_ua['true_source_crop_auroc'])} "
        f"other_pat={_format_ci(sp_ua['other_patient_source_crop_auroc'])} "
        f"blank={_format_ci(sp_ua['blank_source_crop_auroc'])} "
        f"gap_other={_format_ci(sp_ua['crop_gap_vs_other_patient'])} "
        f"gap_blank={_format_ci(sp_ua['crop_gap_vs_blank'])}"
    )
    sf = report["source_free_baseline"]
    lines.append("")
    lines.append("Source-free baseline AUROC (cell/crop):")
    for name in EDIT_TYPES:
        lines.append(f"  {name:<22} {_fmt_sf_pair(sf['real_he_edits']['per_edit'][name])}")
    lines.append(f"  {'splice_localisation':<22} {_fmt_sf_pair(sf['generator_splice_localisation'])}")
    rot = report.get("rotation")
    if isinstance(rot, dict) and isinstance(rot.get("per_edit"), dict):
        lines.append("")
        lines.append("Rotation audit (D4, 8 orientations, headline H&E edits):")
        lines.append(f"  {'Edit':<22} {'Min AUROC':<12} {'Spread':<12} {'Mean Map r':<12}")
        for name in HEADLINE_EDIT_TYPES:
            r_row = rot["per_edit"].get(name) or {}
            mn = r_row.get("min_cell_auroc")
            sp = r_row.get("spread_cell_auroc")
            mc = r_row.get("mean_map_corr")
            mns = f"{mn:.4f}" if mn is not None else "n/a"
            sps = f"{sp:.4f}" if sp is not None else "n/a"
            mcs = f"{mc:.4f}" if mc is not None else "n/a"
            lines.append(f"  {name:<22} {mns:<12} {sps:<12} {mcs:<12}")
    return "\n".join(lines)


def _mean_sf_dict(entries):
    out = {}
    for k in SOURCE_FREE_FEATURES:
        c_vals = [e[k]["cell_auroc"] for e in entries if e[k]["cell_auroc"] is not None]
        r_vals = [e[k]["crop_auroc"] for e in entries if e[k]["crop_auroc"] is not None]
        out[k] = {
            "cell_auroc": _clean_float(float(np.mean(c_vals))) if c_vals else None,
            "crop_auroc": _clean_float(float(np.mean(r_vals))) if r_vals else None,
        }
    return out


def run_detector_audit(
    critic_path,
    generator_path,
    bank_dir,
    device,
    max_crops=400,
    seed=SEED,
    n_boot=500,
    batch_size=8,
    arch="proposed",
):
    if int(n_boot) < 1:
        raise EvalRefusedError("n_boot must be >= 1")
    if int(batch_size) < 1:
        raise EvalRefusedError("batch_size must be >= 1")
    if max_crops is not None and int(max_crops) < 1:
        raise EvalRefusedError("max_crops must be >= 1")
    arch_key = str(arch).lower()
    if arch_key not in GENERATOR_ARCHS:
        raise EvalRefusedError(f"unsupported generator architecture: {arch}")
    refuse_test_bank_path(bank_dir)
    bank = load_validation_bank(bank_dir, max_crops=max_crops, seed=seed)
    critic = load_match_critic(critic_path, device)
    generator = load_generator(arch_key, generator_path, device)

    he_imgs = bank.pop("he")
    he_pids = bank.pop("he_pids")
    he_recs = bank.pop("he_records")
    tho_imgs = bank.pop("tho")
    tho_pids = bank.pop("tho_pids")
    tho_recs = bank.pop("tho_records")
    crop_size = bank["crop_size"]
    grid_h = crop_size // CELL_STRIDE
    grid_w = crop_size // CELL_STRIDE
    n_he = len(he_imgs)
    n_tho = len(tho_imgs)

    rng = np.random.default_rng(int(seed) + 17)
    he_src_true = _compute_rendered_sources_batched(he_imgs, rng, device, bs=batch_size)
    for i in range(n_he):
        he_imgs[i] = matched_identity_resample(he_imgs[i])
    he_px_masks, he_cell_w, he_crop_w = _compute_tissue_masks_and_cell_weights(he_imgs, device, bs=batch_size)
    he_clean_sf_crops = _compute_clean_source_free_crops(he_imgs, he_cell_w)
    he_uniq_pids = sorted(set(he_pids))
    he_pid_map = {p: i for i, p in enumerate(he_uniq_pids)}
    he_pid_idx = np.asarray([he_pid_map[p] for p in he_pids], dtype=np.int32)
    he_cell_pid_idx = np.repeat(he_pid_idx[:, None, None], grid_h, axis=1)
    he_cell_pid_idx = np.repeat(he_cell_pid_idx, grid_w, axis=2)
    he_boot_m = _make_boot_multiplicity(len(he_uniq_pids), n_boot, np.random.default_rng(int(seed) + 101))
    he_other_idx, _ = _other_patient_indices(he_pids, he_recs, rng)

    clean_maps = _score_critic_maps(critic, he_src_true, he_imgs, device, bs=batch_size)
    clean_maps_other = _score_critic_maps(
        critic, he_src_true, he_imgs, device, bs=batch_size, src_indices=he_other_idx
    )
    clean_maps_blank = _score_critic_maps(critic, None, he_imgs, device, bs=batch_size, blank_source=True)
    clean_crop_scores = _crop_scores_from_maps(clean_maps, he_cell_w)
    clean_crop_scores_other = _crop_scores_from_maps(clean_maps_other, he_cell_w)
    clean_crop_scores_blank = _crop_scores_from_maps(clean_maps_blank, he_cell_w)
    del clean_maps, clean_maps_other, clean_maps_blank

    per_edit_report = {}
    unary_he_per_edit = {}
    sf_he_per_edit = {}
    rotation_per_edit = {}
    hl_cell_auroc_pts, hl_cell_auroc_bts = [], []
    hl_cell_ap_pts, hl_cell_ap_bts = [], []
    hl_crop_auroc_pts, hl_crop_auroc_bts = [], []
    hl_crop_ap_pts, hl_crop_ap_bts = [], []
    hl_other_cell_pts, hl_other_cell_bts = [], []
    hl_blank_cell_pts, hl_blank_cell_bts = [], []
    hl_other_crop_pts, hl_other_crop_bts = [], []
    hl_blank_crop_pts, hl_blank_crop_bts = [], []
    pooled_sham_scores = []
    pooled_sham_weights = []
    pooled_sham_pids = []
    crop_labels_both = np.concatenate([np.zeros(n_he, dtype=np.int32), np.ones(n_he, dtype=np.int32)])
    crop_weights_both = np.concatenate([he_crop_w, he_crop_w])
    crop_pids_both = np.concatenate([he_pid_idx, he_pid_idx])

    for edit_name in EDIT_TYPES:
        fn = EDIT_FUNCTIONS[edit_name]
        edited_imgs = []
        edited_labels = []
        edited_valid = []
        for i, im in enumerate(he_imgs):
            ed_im, _, _, ed_lbl, ed_val = fn(
                im, rng, tissue_mask=he_px_masks[i], sham=False, already_resampled=True
            )
            edited_imgs.append(ed_im)
            edited_labels.append(ed_lbl)
            edited_valid.append(ed_val)
        lbl_arr = np.stack(edited_labels, axis=0)
        val_arr = np.stack(edited_valid, axis=0)
        eff_cell_w = he_cell_w * val_arr.astype(np.float64)

        sf_he_per_edit[edit_name] = _eval_source_free_baseline(
            he_clean_sf_crops, edited_imgs, lbl_arr, val_arr, he_cell_w, he_crop_w
        )

        ed_maps = _score_critic_maps(critic, he_src_true, edited_imgs, device, bs=batch_size)
        ed_maps_other = _score_critic_maps(
            critic, he_src_true, edited_imgs, device, bs=batch_size, src_indices=he_other_idx
        )
        ed_maps_blank = _score_critic_maps(critic, None, edited_imgs, device, bs=batch_size, blank_source=True)
        if edit_name in HEADLINE_EDIT_TYPES:
            auroc_by_ori = {}
            corr_by_ori = {}
            for tid, ori_name in enumerate(D4_NAMES):
                rot_maps = (
                    ed_maps
                    if tid == 0
                    else _score_critic_maps_d4(critic, he_src_true, edited_imgs, device, tid, bs=batch_size)
                )
                auroc_by_ori[ori_name] = _clean_float(weighted_auroc(rot_maps, lbl_arr, eff_cell_w))
                crop_corrs = [
                    weighted_pearson_corr(rot_maps[ci], ed_maps[ci], he_cell_w[ci]) for ci in range(n_he)
                ]
                fin_corrs = [c for c in crop_corrs if math.isfinite(c)]
                corr_by_ori[ori_name] = _clean_float(float(np.mean(fin_corrs))) if fin_corrs else None
            fin_aucs = [v for v in auroc_by_ori.values() if v is not None]
            min_auc = min(fin_aucs) if fin_aucs else None
            max_auc = max(fin_aucs) if fin_aucs else None
            spread_auc = (max_auc - min_auc) if (min_auc is not None and max_auc is not None) else None
            non_id_corrs = [corr_by_ori[k] for k in D4_NAMES[1:] if corr_by_ori[k] is not None]
            mean_corr = float(np.mean(non_id_corrs)) if non_id_corrs else None
            rotation_per_edit[edit_name] = {
                "cell_auroc_per_orientation": auroc_by_ori,
                "min_cell_auroc": _clean_float(min_auc),
                "max_cell_auroc": _clean_float(max_auc),
                "spread_cell_auroc": _clean_float(spread_auc),
                "map_corr_per_orientation": corr_by_ori,
                "mean_map_corr": _clean_float(mean_corr),
            }
        del edited_imgs

        cell_auroc_pt, cell_auroc_bt = _bootstrap_auroc(
            ed_maps, lbl_arr, eff_cell_w, he_cell_pid_idx, len(he_uniq_pids), he_boot_m
        )
        cell_ap_pt, cell_ap_bt = _bootstrap_ap(ed_maps, lbl_arr, eff_cell_w, he_cell_pid_idx, he_boot_m)
        ed_crop_scores = _crop_scores_from_maps(ed_maps, he_cell_w)
        crop_scores_both = np.concatenate([clean_crop_scores, ed_crop_scores])
        crop_auroc_pt, crop_auroc_bt = _bootstrap_auroc(
            crop_scores_both, crop_labels_both, crop_weights_both, crop_pids_both, len(he_uniq_pids), he_boot_m
        )
        crop_ap_pt, crop_ap_bt = _bootstrap_ap(
            crop_scores_both, crop_labels_both, crop_weights_both, crop_pids_both, he_boot_m
        )

        other_pt, other_bt = _bootstrap_auroc(
            ed_maps_other, lbl_arr, eff_cell_w, he_cell_pid_idx, len(he_uniq_pids), he_boot_m
        )
        blank_pt, blank_bt = _bootstrap_auroc(
            ed_maps_blank, lbl_arr, eff_cell_w, he_cell_pid_idx, len(he_uniq_pids), he_boot_m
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
        del ed_maps, ed_maps_other, ed_maps_blank

        sham_imgs = []
        for i, im in enumerate(he_imgs):
            sh_im, _, _, _, _ = fn(im, rng, tissue_mask=he_px_masks[i], sham=True, already_resampled=True)
            sham_imgs.append(sh_im)
        sh_maps = _score_critic_maps(critic, he_src_true, sham_imgs, device, bs=batch_size)
        del sham_imgs
        sh_crop_scores = _crop_scores_from_maps(sh_maps, he_cell_w)
        del sh_maps

        _, _, sham_fpr_pt, sham_fpr_bt = _crossfit_sham_fpr(
            clean_crop_scores,
            he_crop_w,
            he_pid_idx,
            sh_crop_scores,
            he_crop_w,
            he_pid_idx,
            len(he_uniq_pids),
            he_boot_m,
            target_fpr=CLEAN_TARGET_FPR,
        )

        per_edit_report[edit_name] = {
            "cell_auroc": _summarize_boot(cell_auroc_pt, cell_auroc_bt),
            "cell_ap": _summarize_boot(cell_ap_pt, cell_ap_bt),
            "crop_auroc": _summarize_boot(crop_auroc_pt, crop_auroc_bt),
            "crop_ap": _summarize_boot(crop_ap_pt, crop_ap_bt),
            "sham_fpr_at_5pct_clean": _summarize_boot(sham_fpr_pt, sham_fpr_bt),
            "valid_pos_cells": int((lbl_arr == 1).sum()),
            "valid_total_cells": int(val_arr.sum()),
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

        if edit_name in HEADLINE_EDIT_TYPES:
            hl_cell_auroc_pts.append(cell_auroc_pt)
            hl_cell_auroc_bts.append(cell_auroc_bt)
            hl_cell_ap_pts.append(cell_ap_pt)
            hl_cell_ap_bts.append(cell_ap_bt)
            hl_crop_auroc_pts.append(crop_auroc_pt)
            hl_crop_auroc_bts.append(crop_auroc_bt)
            hl_crop_ap_pts.append(crop_ap_pt)
            hl_crop_ap_bts.append(crop_ap_bt)
            hl_other_cell_pts.append(other_pt)
            hl_other_cell_bts.append(other_bt)
            hl_blank_cell_pts.append(blank_pt)
            hl_blank_cell_bts.append(blank_bt)
            hl_other_crop_pts.append(crop_other_pt)
            hl_other_crop_bts.append(crop_other_bt)
            hl_blank_crop_pts.append(crop_blank_pt)
            hl_blank_crop_bts.append(crop_blank_bt)
            pooled_sham_scores.append(sh_crop_scores)
            pooled_sham_weights.append(he_crop_w)
            pooled_sham_pids.append(he_pid_idx)

    clean_tau_cf, clean_fpr_cf, sham_pool_pt, sham_pool_bt = _crossfit_sham_fpr(
        clean_crop_scores,
        he_crop_w,
        he_pid_idx,
        np.concatenate(pooled_sham_scores),
        np.concatenate(pooled_sham_weights),
        np.concatenate(pooled_sham_pids),
        len(he_uniq_pids),
        he_boot_m,
        target_fpr=CLEAN_TARGET_FPR,
    )

    mean_cell_auroc_pt = float(np.mean(hl_cell_auroc_pts))
    mean_cell_auroc_bt = np.mean(np.stack(hl_cell_auroc_bts, axis=0), axis=0)
    mean_cell_ap_pt = float(np.mean(hl_cell_ap_pts))
    mean_cell_ap_bt = np.mean(np.stack(hl_cell_ap_bts, axis=0), axis=0)
    mean_crop_auroc_pt = float(np.mean(hl_crop_auroc_pts))
    mean_crop_auroc_bt = np.mean(np.stack(hl_crop_auroc_bts, axis=0), axis=0)
    mean_crop_ap_pt = float(np.mean(hl_crop_ap_pts))
    mean_crop_ap_bt = np.mean(np.stack(hl_crop_ap_bts, axis=0), axis=0)
    mean_other_cell_pt = float(np.mean(hl_other_cell_pts))
    mean_other_cell_bt = np.mean(np.stack(hl_other_cell_bts, axis=0), axis=0)
    mean_blank_cell_pt = float(np.mean(hl_blank_cell_pts))
    mean_blank_cell_bt = np.mean(np.stack(hl_blank_cell_bts, axis=0), axis=0)
    mean_other_crop_pt = float(np.mean(hl_other_crop_pts))
    mean_other_crop_bt = np.mean(np.stack(hl_other_crop_bts, axis=0), axis=0)
    mean_blank_crop_pt = float(np.mean(hl_blank_crop_pts))
    mean_blank_crop_bt = np.mean(np.stack(hl_blank_crop_bts, axis=0), axis=0)
    sf_he_headline_mean = _mean_sf_dict([sf_he_per_edit[k] for k in HEADLINE_EDIT_TYPES])

    del he_imgs, he_px_masks, he_src_true, he_cell_w, he_crop_w, he_clean_sf_crops
    del he_cell_pid_idx, clean_crop_scores, clean_crop_scores_other, clean_crop_scores_blank

    tho_src_true = _compute_tho_sources(tho_imgs, device, bs=batch_size)
    tho_px_masks, tho_cell_w, tho_crop_w = _compute_tissue_masks_and_cell_weights(tho_imgs, device, bs=batch_size)
    pred_imgs = run_generator_on_crops(generator, tho_imgs, device, bs=batch_size)
    del tho_imgs
    for i in range(n_tho):
        pred_imgs[i] = matched_identity_resample(pred_imgs[i])
    tho_clean_sf_crops = _compute_clean_source_free_crops(pred_imgs, tho_cell_w)
    tho_uniq_pids = sorted(set(tho_pids))
    tho_pid_map = {p: i for i, p in enumerate(tho_uniq_pids)}
    tho_pid_idx = np.asarray([tho_pid_map[p] for p in tho_pids], dtype=np.int32)
    tho_cell_pid_idx = np.repeat(tho_pid_idx[:, None, None], grid_h, axis=1)
    tho_cell_pid_idx = np.repeat(tho_cell_pid_idx, grid_w, axis=2)
    tho_boot_m = _make_boot_multiplicity(len(tho_uniq_pids), n_boot, np.random.default_rng(int(seed) + 202))
    tho_other_idx, _ = _other_patient_indices(tho_pids, tho_recs, rng)

    gen_clean_maps = _score_critic_maps(critic, tho_src_true, pred_imgs, device, bs=batch_size)
    gen_clean_maps_other = _score_critic_maps(
        critic, tho_src_true, pred_imgs, device, bs=batch_size, src_indices=tho_other_idx
    )
    gen_clean_maps_blank = _score_critic_maps(critic, None, pred_imgs, device, bs=batch_size, blank_source=True)
    gen_clean_scores = _crop_scores_from_maps(gen_clean_maps, tho_cell_w)
    gen_clean_scores_other = _crop_scores_from_maps(gen_clean_maps_other, tho_cell_w)
    gen_clean_scores_blank = _crop_scores_from_maps(gen_clean_maps_blank, tho_cell_w)
    del gen_clean_maps_other, gen_clean_maps_blank

    same_pairs, same_pair_stats = _same_patient_wrong_indices(tho_pids, tho_recs, crop_size, rng)
    if same_pairs:
        sp_out_idx = [i for i, _ in same_pairs]
        sp_src_idx = [j for _, j in same_pairs]
        sp_preds = [pred_imgs[i] for i in sp_out_idx]
        sp_wrong_maps = _score_critic_maps(
            critic, tho_src_true, sp_preds, device, bs=batch_size, src_indices=sp_src_idx
        )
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
        del sp_wrong_maps, sp_right_maps, sp_cell_scores_all, sp_cell_labels_all, sp_cell_w_all, sp_cell_p_all
        same_patient_report = {
            "n_pairs": len(same_pairs),
            "n_patients": len(sp_uniq_pids),
            **same_pair_stats,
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
            **same_pair_stats,
            "crop_auroc": dict(empty_ci),
            "crop_ap": dict(empty_ci),
            "cell_auroc": dict(empty_ci),
            "cell_ap": dict(empty_ci),
        }
    del gen_clean_maps

    splice_pairs, splice_stats = _choose_splice_donors(tho_pids, tho_recs, crop_size, rng)
    if splice_pairs:
        loc_idx = [i for i, _ in splice_pairs]
        spliced_preds = []
        spliced_labels = []
        spliced_valid = []
        for target_i, donor_j in splice_pairs:
            sp_im, _, _, sp_lbl, sp_val = apply_splice_patch(
                pred_imgs[target_i],
                pred_imgs[donor_j],
                rng,
                tissue_mask=tho_px_masks[target_i],
                already_resampled=True,
            )
            spliced_preds.append(sp_im)
            spliced_labels.append(sp_lbl)
            spliced_valid.append(sp_val)
        sp_lbl_arr = np.stack(spliced_labels, axis=0)
        sp_val_arr = np.stack(spliced_valid, axis=0)
        loc_cell_w = tho_cell_w[loc_idx]
        loc_crop_w = tho_crop_w[loc_idx]
        loc_eff_cell_w = loc_cell_w * sp_val_arr.astype(np.float64)
        loc_pids = [tho_pids[i] for i in loc_idx]
        loc_uniq_pids = sorted(set(loc_pids))
        loc_pid_map = {p: i for i, p in enumerate(loc_uniq_pids)}
        loc_pid_idx = np.asarray([loc_pid_map[p] for p in loc_pids], dtype=np.int32)
        loc_cell_pid_idx = np.repeat(loc_pid_idx[:, None, None], grid_h, axis=1)
        loc_cell_pid_idx = np.repeat(loc_cell_pid_idx, grid_w, axis=2)
        loc_boot_m = _make_boot_multiplicity(len(loc_uniq_pids), n_boot, np.random.default_rng(int(seed) + 404))
        loc_other_src = [tho_other_idx[i] for i in loc_idx]

        loc_clean_sf = {k: tho_clean_sf_crops[k][loc_idx] for k in SOURCE_FREE_FEATURES}
        sf_splice = _eval_source_free_baseline(
            loc_clean_sf, spliced_preds, sp_lbl_arr, sp_val_arr, loc_cell_w, loc_crop_w
        )

        sp_maps_true = _score_critic_maps(
            critic, tho_src_true, spliced_preds, device, bs=batch_size, src_indices=loc_idx
        )
        sp_maps_other = _score_critic_maps(
            critic, tho_src_true, spliced_preds, device, bs=batch_size, src_indices=loc_other_src
        )
        sp_maps_blank = _score_critic_maps(critic, None, spliced_preds, device, bs=batch_size, blank_source=True)
        del spliced_preds

        loc_cell_auroc_pt, loc_cell_auroc_bt = _bootstrap_auroc(
            sp_maps_true, sp_lbl_arr, loc_eff_cell_w, loc_cell_pid_idx, len(loc_uniq_pids), loc_boot_m
        )
        loc_cell_ap_pt, loc_cell_ap_bt = _bootstrap_ap(
            sp_maps_true, sp_lbl_arr, loc_eff_cell_w, loc_cell_pid_idx, loc_boot_m
        )
        loc_other_pt, loc_other_bt = _bootstrap_auroc(
            sp_maps_other, sp_lbl_arr, loc_eff_cell_w, loc_cell_pid_idx, len(loc_uniq_pids), loc_boot_m
        )
        loc_blank_pt, loc_blank_bt = _bootstrap_auroc(
            sp_maps_blank, sp_lbl_arr, loc_eff_cell_w, loc_cell_pid_idx, len(loc_uniq_pids), loc_boot_m
        )

        sp_crop_scores = _crop_scores_from_maps(sp_maps_true, loc_cell_w)
        sp_crop_other = _crop_scores_from_maps(sp_maps_other, loc_cell_w)
        sp_crop_blank = _crop_scores_from_maps(sp_maps_blank, loc_cell_w)
        del sp_maps_true, sp_maps_other, sp_maps_blank

        loc_crop_labels_all = np.concatenate(
            [np.zeros(len(loc_idx), dtype=np.int32), np.ones(len(loc_idx), dtype=np.int32)]
        )
        loc_crop_w_all = np.concatenate([loc_crop_w, loc_crop_w])
        loc_crop_p_all = np.concatenate([loc_pid_idx, loc_pid_idx])
        loc_crop_auroc_pt, loc_crop_auroc_bt = _bootstrap_auroc(
            np.concatenate([gen_clean_scores[loc_idx], sp_crop_scores]),
            loc_crop_labels_all,
            loc_crop_w_all,
            loc_crop_p_all,
            len(loc_uniq_pids),
            loc_boot_m,
        )
        loc_crop_ap_pt, loc_crop_ap_bt = _bootstrap_ap(
            np.concatenate([gen_clean_scores[loc_idx], sp_crop_scores]),
            loc_crop_labels_all,
            loc_crop_w_all,
            loc_crop_p_all,
            loc_boot_m,
        )
        loc_crop_other_pt, loc_crop_other_bt = _bootstrap_auroc(
            np.concatenate([gen_clean_scores_other[loc_idx], sp_crop_other]),
            loc_crop_labels_all,
            loc_crop_w_all,
            loc_crop_p_all,
            len(loc_uniq_pids),
            loc_boot_m,
        )
        loc_crop_blank_pt, loc_crop_blank_bt = _bootstrap_auroc(
            np.concatenate([gen_clean_scores_blank[loc_idx], sp_crop_blank]),
            loc_crop_labels_all,
            loc_crop_w_all,
            loc_crop_p_all,
            len(loc_uniq_pids),
            loc_boot_m,
        )

        splice_report = {
            "n_crops": len(loc_idx),
            "n_patients": len(loc_uniq_pids),
            **splice_stats,
            "valid_pos_cells": int((sp_lbl_arr == 1).sum()),
            "valid_total_cells": int(sp_val_arr.sum()),
            "cell_auroc": _summarize_boot(loc_cell_auroc_pt, loc_cell_auroc_bt),
            "cell_ap": _summarize_boot(loc_cell_ap_pt, loc_cell_ap_bt),
            "crop_auroc": _summarize_boot(loc_crop_auroc_pt, loc_crop_auroc_bt),
            "crop_ap": _summarize_boot(loc_crop_ap_pt, loc_crop_ap_bt),
        }
        unary_splice_report = {
            "true_source_cell_auroc": _summarize_boot(loc_cell_auroc_pt, loc_cell_auroc_bt),
            "other_patient_source_cell_auroc": _summarize_boot(loc_other_pt, loc_other_bt),
            "blank_source_cell_auroc": _summarize_boot(loc_blank_pt, loc_blank_bt),
            "gap_vs_other_patient": _summarize_boot(
                loc_cell_auroc_pt - loc_other_pt, loc_cell_auroc_bt - loc_other_bt
            ),
            "gap_vs_blank": _summarize_boot(
                loc_cell_auroc_pt - loc_blank_pt, loc_cell_auroc_bt - loc_blank_bt
            ),
            "true_source_crop_auroc": _summarize_boot(loc_crop_auroc_pt, loc_crop_auroc_bt),
            "other_patient_source_crop_auroc": _summarize_boot(loc_crop_other_pt, loc_crop_other_bt),
            "blank_source_crop_auroc": _summarize_boot(loc_crop_blank_pt, loc_crop_blank_bt),
            "crop_gap_vs_other_patient": _summarize_boot(
                loc_crop_auroc_pt - loc_crop_other_pt, loc_crop_auroc_bt - loc_crop_other_bt
            ),
            "crop_gap_vs_blank": _summarize_boot(
                loc_crop_auroc_pt - loc_crop_blank_pt, loc_crop_auroc_bt - loc_crop_blank_bt
            ),
        }
    else:
        empty_ci = {"value": None, "ci_low": None, "ci_high": None}
        sf_splice = {k: {"cell_auroc": None, "crop_auroc": None} for k in SOURCE_FREE_FEATURES}
        splice_report = {
            "n_crops": 0,
            "n_patients": 0,
            **splice_stats,
            "valid_pos_cells": 0,
            "valid_total_cells": 0,
            "cell_auroc": dict(empty_ci),
            "cell_ap": dict(empty_ci),
            "crop_auroc": dict(empty_ci),
            "crop_ap": dict(empty_ci),
        }
        unary_splice_report = {
            "true_source_cell_auroc": dict(empty_ci),
            "other_patient_source_cell_auroc": dict(empty_ci),
            "blank_source_cell_auroc": dict(empty_ci),
            "gap_vs_other_patient": dict(empty_ci),
            "gap_vs_blank": dict(empty_ci),
            "true_source_crop_auroc": dict(empty_ci),
            "other_patient_source_crop_auroc": dict(empty_ci),
            "blank_source_crop_auroc": dict(empty_ci),
            "crop_gap_vs_other_patient": dict(empty_ci),
            "crop_gap_vs_blank": dict(empty_ci),
        }

    del pred_imgs, tho_px_masks, tho_src_true, critic, generator
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    rot_mins = [rotation_per_edit[k]["min_cell_auroc"] for k in HEADLINE_EDIT_TYPES if rotation_per_edit[k]["min_cell_auroc"] is not None]
    rot_spreads = [rotation_per_edit[k]["spread_cell_auroc"] for k in HEADLINE_EDIT_TYPES if rotation_per_edit[k]["spread_cell_auroc"] is not None]
    rot_corrs = [rotation_per_edit[k]["mean_map_corr"] for k in HEADLINE_EDIT_TYPES if rotation_per_edit[k]["mean_map_corr"] is not None]

    return {
        "schema": DETECTOR_AUDIT_SCHEMA,
        "scope_disclaimer": SCOPE_DISCLAIMER,
        "arch": arch_key,
        "bank_dir": Path(bank_dir).name,
        "critic_path": Path(critic_path).name,
        "critic_sha256": sha256_file(critic_path),
        "generator_path": Path(generator_path).name,
        "generator_sha256": sha256_file(generator_path),
        "device": device_label(device),
        "seed": int(seed),
        "n_boot": int(n_boot),
        "max_crops": int(max_crops),
        "n_val_he_crops": n_he,
        "n_val_he_patients": len(he_uniq_pids),
        "n_val_tho_crops": n_tho,
        "n_val_tho_patients": len(tho_uniq_pids),
        "renderer": "weighted_gray_random_weights_gamma_lowfreq_shading",
        "cell_grid": [grid_h, grid_w],
        "top_k_frac": TOP_K_FRAC,
        "clean_target_fpr": CLEAN_TARGET_FPR,
        "real_he_edits": {
            "headline_edits": list(HEADLINE_EDIT_TYPES),
            "per_edit": per_edit_report,
            "blur_sensitivity_probe": per_edit_report[BLUR_PROBE_EDIT],
            "mean_cell_auroc": _summarize_boot(mean_cell_auroc_pt, mean_cell_auroc_bt),
            "mean_cell_ap": _summarize_boot(mean_cell_ap_pt, mean_cell_ap_bt),
            "mean_crop_auroc": _summarize_boot(mean_crop_auroc_pt, mean_crop_auroc_bt),
            "mean_crop_ap": _summarize_boot(mean_crop_ap_pt, mean_crop_ap_bt),
            "clean_5pct_threshold": _clean_float(clean_tau_cf),
            "clean_fpr_at_threshold": _clean_float(clean_fpr_cf),
            "threshold_method": "patient_leave_one_out_crossfit",
            "sham_fpr_pooled_at_5pct_clean": _summarize_boot(sham_pool_pt, sham_pool_bt),
        },
        "real_tho_generator": {
            "same_patient_wrong_source": same_patient_report,
            "splice_localisation": splice_report,
        },
        "unary_shortcut_audit": {
            "real_he_edits": {
                "headline_edits": list(HEADLINE_EDIT_TYPES),
                "per_edit": unary_he_per_edit,
                "blur_sensitivity_probe": unary_he_per_edit[BLUR_PROBE_EDIT],
                "mean_true_source_cell_auroc": _summarize_boot(mean_cell_auroc_pt, mean_cell_auroc_bt),
                "mean_other_patient_source_cell_auroc": _summarize_boot(mean_other_cell_pt, mean_other_cell_bt),
                "mean_blank_source_cell_auroc": _summarize_boot(mean_blank_cell_pt, mean_blank_cell_bt),
                "mean_gap_vs_other_patient": _summarize_boot(
                    mean_cell_auroc_pt - mean_other_cell_pt, mean_cell_auroc_bt - mean_other_cell_bt
                ),
                "mean_gap_vs_blank": _summarize_boot(
                    mean_cell_auroc_pt - mean_blank_cell_pt, mean_cell_auroc_bt - mean_blank_cell_bt
                ),
                "mean_true_source_crop_auroc": _summarize_boot(mean_crop_auroc_pt, mean_crop_auroc_bt),
                "mean_other_patient_source_crop_auroc": _summarize_boot(mean_other_crop_pt, mean_other_crop_bt),
                "mean_blank_source_crop_auroc": _summarize_boot(mean_blank_crop_pt, mean_blank_crop_bt),
                "mean_crop_gap_vs_other_patient": _summarize_boot(
                    mean_crop_auroc_pt - mean_other_crop_pt, mean_crop_auroc_bt - mean_other_crop_bt
                ),
                "mean_crop_gap_vs_blank": _summarize_boot(
                    mean_crop_auroc_pt - mean_blank_crop_pt, mean_crop_auroc_bt - mean_blank_crop_bt
                ),
            },
            "generator_splice_localisation": unary_splice_report,
        },
        "source_free_baseline": {
            "real_he_edits": {
                "headline_edits": list(HEADLINE_EDIT_TYPES),
                "per_edit": sf_he_per_edit,
                "headline_mean": sf_he_headline_mean,
                "blur_sensitivity_probe": sf_he_per_edit[BLUR_PROBE_EDIT],
            },
            "generator_splice_localisation": sf_splice,
        },
        "rotation": {
            "orientations": list(D4_NAMES),
            "per_edit": rotation_per_edit,
            "min_cell_auroc": _clean_float(min(rot_mins)) if rot_mins else None,
            "max_spread_cell_auroc": _clean_float(max(rot_spreads)) if rot_spreads else None,
            "mean_map_corr": _clean_float(float(np.mean(rot_corrs))) if rot_corrs else None,
        },
        "created_utc": utc_now(),
    }


def audit_critic_main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--critic", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--arch", default="proposed", choices=GENERATOR_ARCHS)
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
        if args.n_boot < 1:
            raise EvalRefusedError("--n-boot must be >= 1")
        if args.batch_size < 1:
            raise EvalRefusedError("--batch-size must be >= 1")
        if args.max_crops < 1:
            raise EvalRefusedError("--max-crops must be >= 1")
        refuse_test_bank_path(args.bank)
        refuse_test_bank_path(args.out)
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
            arch=args.arch,
        )
        write_json(args.out, report)
        print(format_audit_table(report))
        return 0
    except (EvalRefusedError, OSError, RuntimeError, ValueError) as exc:
        print(f"REFUSED: {redact_text(exc)}", file=sys.stderr)
        return 2
