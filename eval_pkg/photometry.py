import numpy as np
import torch
import torch.nn.functional as F

from eval_pkg.constants import MACENKO_PROFILES


def as_rgb01(img):
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) RGB image, got shape {arr.shape}")
    if arr.shape[0] < 16 or arr.shape[1] < 16:
        raise ValueError(f"image too small for photometry: {arr.shape[:2]}")
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    out = arr.astype(np.float32)
    if out.size and float(np.nanmax(out)) > 2.0:
        out = out / 255.0
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def luma_np(rgb_01):
    return (
        0.299 * rgb_01[..., 0].astype(np.float32)
        + 0.587 * rgb_01[..., 1].astype(np.float32)
        + 0.114 * rgb_01[..., 2].astype(np.float32)
    )


def luma_u8_f64(img_u8):
    return (
        0.299 * img_u8[..., 0].astype(np.float64)
        + 0.587 * img_u8[..., 1].astype(np.float64)
        + 0.114 * img_u8[..., 2].astype(np.float64)
    )


def laplacian_3x3(gray255):
    g = np.asarray(gray255, dtype=np.float64)
    p = np.pad(g, 1, mode="reflect")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]


def box_mean_symmetric(arr, ksize):
    k = int(ksize)
    if k <= 1:
        return np.asarray(arr, dtype=np.float64)
    pad = k // 2
    p = np.pad(np.asarray(arr, dtype=np.float64), pad, mode="symmetric")
    ch = np.zeros((p.shape[0], p.shape[1] + 1), dtype=np.float64)
    ch[:, 1:] = np.cumsum(p, axis=1)
    sh = ch[:, k:] - ch[:, :-k]
    cv = np.zeros((sh.shape[0] + 1, sh.shape[1]), dtype=np.float64)
    cv[1:, :] = np.cumsum(sh, axis=0)
    return (cv[k:, :] - cv[:-k, :]) / float(k * k)


def morph_open_cross_3x3(mask):
    m = np.asarray(mask, dtype=bool)
    p = np.pad(m, 1, mode="constant", constant_values=True)
    eroded = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    q = np.pad(eroded, 1, mode="constant", constant_values=False)
    return q[1:-1, 1:-1] | q[:-2, 1:-1] | q[2:, 1:-1] | q[1:-1, :-2] | q[1:-1, 2:]


def erode_square_3x3(mask, border_val=True):
    m = np.asarray(mask, dtype=bool)
    p = np.pad(m, 1, mode="constant", constant_values=bool(border_val))
    h, w = m.shape
    out = p[1 : h + 1, 1 : w + 1].copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            out &= p[dy : dy + h, dx : dx + w]
    return out


def estimate_tissue_and_glass_masks(rgb_01, valid_mask=None):
    p01 = as_rgb01(rgb_01)
    h, w = p01.shape[:2]
    lum = luma_np(p01)
    chroma = (p01.max(axis=-1) - p01.min(axis=-1)).astype(np.float32)
    if valid_mask is not None:
        v_mask = np.asarray(valid_mask, dtype=bool)
        if v_mask.shape != (h, w):
            raise ValueError(f"valid_mask shape {v_mask.shape} != image shape {(h, w)}")
    else:
        v_mask = lum > 0.025
    k_std = min(31, (min(h, w) // 2) * 2 - 1)
    k_std = max(3, k_std if k_std % 2 == 1 else k_std - 1)
    mean_l = box_mean_symmetric(lum, k_std)
    mean_l2 = box_mean_symmetric(lum.astype(np.float64) * lum.astype(np.float64), k_std)
    local_std = np.sqrt(np.maximum(mean_l2 - mean_l * mean_l, 0.0)).astype(np.float32)
    valid_vals = lum[v_mask]
    if valid_vals.size < 32:
        return np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
    neutral = v_mask & (chroma < 0.095) & (lum > 0.42)
    if int(neutral.sum()) >= 64:
        g_ref = float(np.percentile(lum[neutral], 88.0))
    else:
        g_ref = float(np.percentile(valid_vals, 95.0))
    g_ref = max(0.48, min(0.98, g_ref))
    raw_glass = v_mask & (lum >= g_ref - 0.14) & (chroma < 0.095) & ((local_std < 0.036) | (lum >= 0.88))
    m_glass = morph_open_cross_3x3(raw_glass) & v_mask
    m_tissue = v_mask & (~m_glass) & ((chroma >= 0.055) | (lum < g_ref - 0.075) | (local_std >= 0.030))
    return m_glass, m_tissue


def estimate_incident_i0(rgb_01, m_glass=None, mag="10X"):
    p01 = as_rgb01(rgb_01)
    mag_key = "4X" if str(mag).upper() == "4X" else "10X"
    ref_i0 = np.asarray(MACENKO_PROFILES[mag_key]["i0_ref"], dtype=np.float64)
    lum = luma_np(p01)
    chroma = p01.max(axis=-1) - p01.min(axis=-1)
    min_px = max(32, int(0.015 * p01.shape[0] * p01.shape[1]))
    if m_glass is not None and int(np.asarray(m_glass, dtype=bool).sum()) >= min_px:
        sel = np.asarray(m_glass, dtype=bool)
        i0 = np.median(p01[sel], axis=0).astype(np.float64)
        return np.clip(i0, 0.45, 1.0)
    q92, q995 = np.percentile(lum, [92.0, 99.5])
    sel = (lum >= q92) & (lum <= q995 + 1e-5) & (chroma < 0.11) & (lum > 0.45)
    if int(sel.sum()) >= 32:
        i0 = np.median(p01[sel], axis=0).astype(np.float64)
        return np.clip(i0, 0.45, 1.0)
    return ref_i0.copy()


def deconvolve_beer_lambert_od(rgb_01, mag="10X", m_glass=None, m_tissue=None):
    p01 = as_rgb01(rgb_01)
    if m_glass is None or m_tissue is None:
        auto_g, auto_t = estimate_tissue_and_glass_masks(p01)
        if m_glass is None:
            m_glass = auto_g
        if m_tissue is None:
            m_tissue = auto_t
    else:
        m_glass = np.asarray(m_glass, dtype=bool)
        m_tissue = np.asarray(m_tissue, dtype=bool)
    mag_key = "4X" if str(mag).upper() == "4X" else "10X"
    spec = MACENKO_PROFILES[mag_key]
    vh = np.asarray(spec["v_h"], dtype=np.float64)
    vh = vh / np.linalg.norm(vh)
    ve = np.asarray(spec["v_e"], dtype=np.float64)
    ve = ve / np.linalg.norm(ve)
    m_mat = np.stack([vh, ve], axis=1)
    m_pinv = np.linalg.pinv(m_mat)
    i0 = estimate_incident_i0(p01, m_glass=m_glass, mag=mag_key)
    trans = np.clip(p01.astype(np.float64) / i0[None, None, :], 1.0 / 255.0, 1.25)
    od10 = np.maximum(-np.log10(np.clip(trans, 1.0 / 255.0, 1.0)), 0.0)
    conc = np.maximum(np.einsum("sc,hwc->hws", m_pinv, od10), 0.0)
    return {
        "c_h": conc[..., 0].astype(np.float32),
        "c_e": conc[..., 1].astype(np.float32),
        "od10": od10.astype(np.float32),
        "i0_rgb": i0,
        "m_glass": m_glass,
        "m_tissue": m_tissue,
    }


def extract_he_ratio(img, mag="10X"):
    p01 = as_rgb01(img)
    od = deconvolve_beer_lambert_od(p01, mag=mag)
    mt_in = erode_square_3x3(od["m_tissue"], border_val=True)
    if int(mt_in.sum()) < 64:
        mt_in = od["m_tissue"].copy()
    if int(mt_in.sum()) < 128:
        return 0.0
    ch_sum = float(od["c_h"][mt_in].sum())
    ce_sum = float(od["c_e"][mt_in].sum())
    return ch_sum / max(ce_sum, 1e-6)


def _replicate_box_pool(x, kernel_size):
    if kernel_size <= 1:
        return x
    pad = kernel_size // 2
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    horiz = F.avg_pool2d(padded, kernel_size=(1, kernel_size), stride=1)
    return F.avg_pool2d(horiz, kernel_size=(kernel_size, 1), stride=1)


def _morph_open_tensor(mask, kernel_size=5):
    if kernel_size <= 1:
        return mask
    pad = kernel_size // 2
    p1 = F.pad(-mask, (pad, pad, pad, pad), mode="replicate")
    eroded = -F.max_pool2d(
        F.max_pool2d(p1, kernel_size=(1, kernel_size), stride=1),
        kernel_size=(kernel_size, 1),
        stride=1,
    )
    p2 = F.pad(eroded, (pad, pad, pad, pad), mode="replicate")
    return F.max_pool2d(
        F.max_pool2d(p2, kernel_size=(1, kernel_size), stride=1),
        kernel_size=(kernel_size, 1),
        stride=1,
    )


def compute_adaptive_tissue_glass_masks(img_01):
    was_3d = img_01.ndim == 3
    x = img_01.unsqueeze(0) if was_3d else img_01
    x = x.float().clamp(0.0, 1.0)
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    chroma = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values
    lum_pad3 = F.pad(lum, (1, 1, 1, 1), mode="replicate")
    lum_3x3 = F.avg_pool2d(lum_pad3, kernel_size=3, stride=1)
    lum_max3 = F.max_pool2d(lum_pad3, kernel_size=3, stride=1)
    lum_min3 = -F.max_pool2d(F.pad(-lum, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    local_range3 = lum_max3 - lum_min3
    lum_mean31 = _replicate_box_pool(lum, kernel_size=31)
    lum_sq31 = _replicate_box_pool(lum * lum, kernel_size=31)
    local_std31 = torch.sqrt(torch.clamp(lum_sq31 - lum_mean31 * lum_mean31, min=0.0) + 1e-8)
    bright_glass = (lum_3x3 > 0.86) & (chroma < 0.075) & (local_range3 < 0.10)
    flat_vignetted = (
        (lum_3x3 > 0.42)
        & (lum_mean31 > 0.44)
        & (local_range3 < 0.065)
        & (local_std31 < 0.032)
        & (chroma < 0.075)
    )
    raw_glass = (bright_glass | flat_vignetted).float()
    opened_tissue = _morph_open_tensor(1.0 - raw_glass, kernel_size=5)
    clean_glass = (1.0 - opened_tissue).clamp(0.0, 1.0)
    m_glass = F.avg_pool2d(clean_glass, kernel_size=5, stride=1, padding=2, count_include_pad=False).clamp(0.0, 1.0)
    m_tissue = (1.0 - m_glass).clamp(0.0, 1.0)
    if was_3d:
        return m_glass.squeeze(0), m_tissue.squeeze(0)
    return m_glass, m_tissue


def _mask_device(device):
    if device is not None and getattr(device, "type", "cpu") == "cuda":
        return device
    return torch.device("cpu")


def precompute_eroded_glass_masks(tho_u8, erode_px=4, device=None, bs=16):
    dev = _mask_device(device)
    masks = []
    with torch.no_grad():
        for i in range(0, len(tho_u8), bs):
            batch = np.stack([im.astype(np.float32) / 255.0 for im in tho_u8[i : i + bs]], axis=0)
            t01 = torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).to(dev)
            mg, _ = compute_adaptive_tissue_glass_masks(t01)
            mg_bin = (mg > 0.5).float()
            if erode_px > 0:
                comp = 1.0 - mg_bin
                mg_bin = 1.0 - F.max_pool2d(comp, kernel_size=2 * erode_px + 1, stride=1, padding=erode_px)
            arr = (mg_bin[:, 0] > 0.5).cpu().numpy()
            for j in range(arr.shape[0]):
                masks.append(arr[j])
    return masks


def per_crop_photometry_and_he(imgs_u8, device=None, bs=16):
    dev = _mask_device(device)
    records = []
    with torch.no_grad():
        for i in range(0, len(imgs_u8), bs):
            batch = imgs_u8[i : i + bs]
            chunk01 = np.stack([im.astype(np.float32) / 255.0 for im in batch], axis=0)
            t01 = torch.from_numpy(np.ascontiguousarray(chunk01.transpose(0, 3, 1, 2))).to(dev)
            mg, mt = compute_adaptive_tissue_glass_masks(t01)
            mg_b = (mg[:, 0] > 0.5).cpu().numpy()
            mt_b = (mt[:, 0] > 0.5).cpu().numpy()
            for j, im in enumerate(batch):
                gray255 = luma_u8_f64(im)
                lv = float(laplacian_3x3(gray255).var())
                tissue_px = int(mt_b[j].sum())
                glass_px = int(mg_b[j].sum())
                glass_luma = None
                if glass_px >= 1000:
                    im01 = chunk01[j]
                    luma01 = luma_np(im01)
                    glass_luma = float(np.median(luma01[mg_b[j]]))
                he_ratio = float(extract_he_ratio(im, mag="10X"))
                records.append(
                    {
                        "lap_tis": lv if tissue_px >= 1000 else None,
                        "tissue_px": tissue_px,
                        "glass_luma": glass_luma,
                        "glass_px": glass_px,
                        "he_ratio": he_ratio,
                    }
                )
    return records


def compute_photometry_summary(imgs_u8, device=None, bs=16, tho_glass_masks=None):
    dev = _mask_device(device)
    lap_all = []
    lap_tis = []
    glass_vals = []
    art_tot = 0
    art_bad = 0
    idx = 0
    with torch.no_grad():
        for i in range(0, len(imgs_u8), bs):
            batch = imgs_u8[i : i + bs]
            chunk01 = np.stack([im.astype(np.float32) / 255.0 for im in batch], axis=0)
            t01 = torch.from_numpy(np.ascontiguousarray(chunk01.transpose(0, 3, 1, 2))).to(dev)
            mg, mt = compute_adaptive_tissue_glass_masks(t01)
            mg_b = (mg[:, 0] > 0.5).cpu().numpy()
            mt_b = (mt[:, 0] > 0.5).cpu().numpy()
            for j, im in enumerate(batch):
                lap = laplacian_3x3(luma_u8_f64(im))
                lap_all.append(float(lap.var()))
                mt_j = mt_b[j]
                mg_j = mg_b[j]
                if float(mt_j.mean()) >= 0.05 and int(mt_j.sum()) >= 16:
                    lap_tis.append(float(lap[mt_j].var()))
                if int(mg_j.sum()) >= 1000:
                    glass_vals.append(float(np.median(luma_np(chunk01[j])[mg_j])))
                if tho_glass_masks is not None:
                    gm = tho_glass_masks[idx]
                    cnt = int(gm.sum())
                    art_tot += cnt
                    if cnt > 0:
                        pix = chunk01[j][gm]
                        chroma = pix.max(axis=1) - pix.min(axis=1)
                        lum = 0.299 * pix[:, 0] + 0.587 * pix[:, 1] + 0.114 * pix[:, 2]
                        art_bad += int(((chroma > 0.35) | (lum < 0.08)).sum())
                idx += 1
    out = {
        "n_crops": len(imgs_u8),
        "lap_var_median": float(np.median(lap_all)) if lap_all else None,
        "tissue_lap_var_median": float(np.median(lap_tis)) if lap_tis else None,
        "tissue_crop_count": len(lap_tis),
        "glass_luma_median": float(np.median(glass_vals)) if glass_vals else None,
        "glass_crop_count": len(glass_vals),
    }
    if tho_glass_masks is not None:
        out["glass_artifact_pixels"] = art_tot
        out["glass_artifact_frac"] = float(art_bad / art_tot) if art_tot > 0 else None
    return out
