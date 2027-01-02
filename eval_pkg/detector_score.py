import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

from eval_pkg.constants import SEED, EvalRefusedError
from eval_pkg.detector_audit import (
    CELL_STRIDE,
    GENERATOR_ARCHS,
    SCOPE_DISCLAIMER,
    TOP_K_FRAC,
    _bootstrap_auroc,
    _clean_float,
    _compute_tissue_masks_and_cell_weights,
    _crop_scores_from_maps,
    _extract_safe_record,
    _format_ci,
    _imgs_to_m11_tensor,
    _make_boot_multiplicity,
    _same_patient_wrong_indices,
    _select_crop_indices,
    _summarize_boot,
    refuse_test_bank_path,
    weighted_auroc,
    weighted_pearson_corr,
)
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
    tho_source_repr,
)

DETECTOR_SCORE_SCHEMA = "detector_score_v1"
WORST_CROPS_LIMIT = 20
WORST_CELLS_PER_CROP = 5


def load_validation_tho_bank(bank_dir, max_crops=400, seed=SEED):
    refuse_test_bank_path(bank_dir)
    root = Path(bank_dir)
    if not root.is_dir():
        raise EvalRefusedError(f"validation bank directory not found: {root}")
    tho_npy = root / "val_tho.npy"
    tho_rec = root / "val_tho_records.json"
    for fp in (tho_npy, tho_rec):
        refuse_test_bank_path(fp)
        if not fp.is_file():
            raise EvalRefusedError(f"missing validation bank file: {fp.name}")
    tho_arr = np.load(str(tho_npy), mmap_mode="r")
    tho_recs = read_json(tho_rec)
    if tho_arr.dtype != np.uint8 or tho_arr.ndim != 4 or tho_arr.shape[3] != 3:
        raise EvalRefusedError(f"val_tho: invalid array dtype or shape {tho_arr.shape}")
    if tho_arr.shape[1] != tho_arr.shape[2] or tho_arr.shape[1] < 32 or tho_arr.shape[1] % CELL_STRIDE != 0:
        raise EvalRefusedError(f"val_tho: crop size must be square >= 32 and divisible by {CELL_STRIDE}")
    if not isinstance(tho_recs, list) or len(tho_recs) != len(tho_arr):
        raise EvalRefusedError("val_tho: record count does not match array length")
    for r in tho_recs:
        if not isinstance(r, dict) or type(r.get("patient_id")) is not int:
            raise EvalRefusedError("val_tho: invalid patient_id entry in records")
    pids_all = [int(r["patient_id"]) for r in tho_recs]
    rng = np.random.default_rng(int(seed))
    sel = _select_crop_indices(pids_all, max_crops, rng)
    imgs = [np.array(tho_arr[i], copy=True) for i in sel]
    safe_recs = [_extract_safe_record(tho_recs[idx], img) for idx, img in zip(sel, imgs)]
    pids = [r["patient_id"] for r in safe_recs]
    if len(set(pids)) < 2:
        raise EvalRefusedError("validation bank requires at least 2 distinct patients")
    return {
        "tho": imgs,
        "tho_indices": [int(i) for i in sel],
        "tho_pids": pids,
        "tho_records": safe_recs,
        "crop_size": int(tho_arr.shape[1]),
    }


def _patient_mean_logit_and_boot(maps, cell_w, pid_idx, n_patients, boot_m=None):
    p_num = np.zeros(n_patients, dtype=np.float64)
    p_den = np.zeros(n_patients, dtype=np.float64)
    for p in range(n_patients):
        m = pid_idx == p
        if np.any(m):
            w = cell_w[m]
            p_num[p] = float(np.sum(maps[m] * w))
            p_den[p] = float(np.sum(w))
    valid = p_den > 0.0
    if not np.any(valid):
        if boot_m is None:
            return float("nan")
        return float("nan"), np.full(len(boot_m), np.nan, dtype=np.float64)
    p_means = np.where(valid, p_num / np.where(valid, p_den, 1.0), 0.0)
    point = float(p_means[valid].mean())
    if boot_m is None:
        return point
    eff_m = boot_m * valid.astype(np.float64)[None, :]
    denom = eff_m.sum(axis=1)
    num = eff_m @ p_means
    vals = np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), np.nan)
    return point, vals


def _score_orientation(critic, generator, tho_imgs, tid, wrong_partner_of, device, bs=8):
    n = len(tho_imgs)
    true_maps = []
    wrong_maps_by_idx = {}
    with torch.no_grad():
        for i in range(0, n, bs):
            chunk = tho_imgs[i : i + bs]
            x_t = d4_apply(_imgs_to_m11_tensor(chunk, device), tid)
            out_t = generator(x_t).float().clamp(-1.0, 1.0).contiguous()
            if not bool(torch.isfinite(out_t).all()):
                raise EvalRefusedError("generator produced non-finite output")
            src_pos = tho_source_repr(x_t, sign=1.0)
            src_neg = (-src_pos).contiguous()
            l_pos = critic(src_pos, out_t)[:, 0].float()
            l_neg = critic(src_neg, out_t)[:, 0].float()
            if not bool(torch.isfinite(l_pos).all()) or not bool(torch.isfinite(l_neg).all()):
                raise EvalRefusedError("MatchCritic produced non-finite logits")
            l_avg = 0.5 * (l_pos + l_neg)
            true_maps.append(d4_inverse(l_avg, tid).cpu().numpy().astype(np.float64))

            pair_pos = []
            pair_i = []
            pair_j = []
            for local_idx in range(len(chunk)):
                gi = i + local_idx
                if gi in wrong_partner_of:
                    pair_pos.append(local_idx)
                    pair_i.append(gi)
                    pair_j.append(wrong_partner_of[gi])
            if pair_pos:
                wrong_chunk = [tho_imgs[j] for j in pair_j]
                xw_t = d4_apply(_imgs_to_m11_tensor(wrong_chunk, device), tid)
                sw_pos = tho_source_repr(xw_t, sign=1.0)
                sw_neg = (-sw_pos).contiguous()
                out_sel = out_t[pair_pos].contiguous()
                lw_pos = critic(sw_pos, out_sel)[:, 0].float()
                lw_neg = critic(sw_neg, out_sel)[:, 0].float()
                if not bool(torch.isfinite(lw_pos).all()) or not bool(torch.isfinite(lw_neg).all()):
                    raise EvalRefusedError("MatchCritic produced non-finite logits")
                lw_avg = d4_inverse(0.5 * (lw_pos + lw_neg), tid).cpu().numpy().astype(np.float64)
                for k_idx, gi in enumerate(pair_i):
                    wrong_maps_by_idx[gi] = lw_avg[k_idx]
    return np.concatenate(true_maps, axis=0), wrong_maps_by_idx


def _extract_worst_cells(unrotated_maps, cell_w, crop_indices, pids, max_crops_out=WORST_CROPS_LIMIT, top_n_cells=WORST_CELLS_PER_CROP):
    scores = _crop_scores_from_maps(unrotated_maps, cell_w, frac=TOP_K_FRAC)
    valid = [
        i
        for i in range(len(scores))
        if math.isfinite(float(scores[i])) and float(cell_w[i].sum()) > 0.0
    ]
    valid.sort(key=lambda i: (-float(scores[i]), int(crop_indices[i])))
    out = []
    for i in valid[: int(max_crops_out)]:
        cw = cell_w[i]
        mp = unrotated_maps[i]
        coords = np.argwhere(cw >= 0.5)
        if len(coords) < int(top_n_cells):
            coords = np.argwhere(cw > 0.0)
        ranked = sorted(
            ((int(r), int(c)) for r, c in coords),
            key=lambda rc: (-float(mp[rc[0], rc[1]]), rc[0], rc[1]),
        )
        out.append(
            {
                "crop_index": int(crop_indices[i]),
                "patient_id": int(pids[i]),
                "score": _clean_float(scores[i]),
                "top_cells": [[r, c] for r, c in ranked[: int(top_n_cells)]],
            }
        )
    return out


def format_score_table(report):
    unrot = report["unrotated"]
    rot = report["rotation"]
    lines = [
        f"MatchCritic Generator Score ({report['arch']}, validation bank only)",
        report["scope_disclaimer"],
        f"Crops: {report['n_val_tho_crops']} | Patients: {report['n_val_tho_patients']} | Device: {report['device']}",
        "",
        "Unrotated (rot0) with patient bootstrap 95% CI:",
        f"  patient-mean mismatch logit:          {_format_ci(unrot['patient_mean_logit'])}",
        f"  same-patient wrong-source crop AUROC: {_format_ci(unrot['wrong_source_crop_auroc'])}",
        "",
        "D4 orientation sweep (8 orientations, sign-averaged +1/-1):",
        f"  {'Orientation':<14} {'Mean Logit':<14} {'Wrong-Src AUROC':<18} {'Map r':<10}",
    ]
    for ori in rot["orientations"]:
        row = rot["per_orientation"][ori]
        lg = row["patient_mean_logit"]
        au = row["wrong_source_crop_auroc"]
        cr = row["map_corr"]
        lgs = f"{lg:.4f}" if lg is not None else "n/a"
        aus = f"{au:.4f}" if au is not None else "n/a"
        crs = f"{cr:.4f}" if cr is not None else "n/a"
        lines.append(f"  {ori:<14} {lgs:<14} {aus:<18} {crs:<10}")
    lg_sp = rot["patient_mean_logit_spread"]
    au_sp = rot["wrong_source_crop_auroc_spread"]
    m_cr = rot["mean_map_corr"]
    lines.append("")
    lines.append(
        "Rotation summary: "
        f"logit_spread={f'{lg_sp:.4f}' if lg_sp is not None else 'n/a'} | "
        f"wrong_src_auroc_spread={f'{au_sp:.4f}' if au_sp is not None else 'n/a'} | "
        f"mean_map_r={f'{m_cr:.4f}' if m_cr is not None else 'n/a'}"
    )
    lines.append(f"Worst crops recorded: {len(report.get('worst_cells') or [])}")
    return "\n".join(lines)


def run_detector_score(
    critic_path,
    generator_path,
    arch,
    bank_dir,
    device,
    max_crops=400,
    batch_size=8,
    seed=SEED,
    n_boot=200,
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

    bank = load_validation_tho_bank(bank_dir, max_crops=max_crops, seed=seed)
    critic = load_match_critic(critic_path, device)
    generator = load_generator(arch_key, generator_path, device)

    tho_imgs = bank.pop("tho")
    tho_indices = bank.pop("tho_indices")
    tho_pids = bank.pop("tho_pids")
    tho_recs = bank.pop("tho_records")
    crop_size = bank["crop_size"]
    grid_h = crop_size // CELL_STRIDE
    grid_w = crop_size // CELL_STRIDE
    n_tho = len(tho_imgs)

    _, tho_cell_w, tho_crop_w = _compute_tissue_masks_and_cell_weights(tho_imgs, device, bs=batch_size)

    tho_uniq_pids = sorted(set(tho_pids))
    tho_pid_map = {p: i for i, p in enumerate(tho_uniq_pids)}
    tho_pid_idx = np.asarray([tho_pid_map[p] for p in tho_pids], dtype=np.int32)
    tho_boot_m = _make_boot_multiplicity(len(tho_uniq_pids), n_boot, np.random.default_rng(int(seed) + 202))

    rng = np.random.default_rng(int(seed) + 17)
    same_pairs, same_pair_stats = _same_patient_wrong_indices(tho_pids, tho_recs, crop_size, rng)
    wrong_partner_of = {i: j for i, j in same_pairs}
    sp_out_idx = [i for i, _ in same_pairs]
    if sp_out_idx:
        sp_cell_w = tho_cell_w[sp_out_idx]
        sp_crop_w = tho_crop_w[sp_out_idx]
        sp_pids = [tho_pids[i] for i in sp_out_idx]
        sp_uniq_pids = sorted(set(sp_pids))
        sp_pid_map = {p: i for i, p in enumerate(sp_uniq_pids)}
        sp_pid_idx = np.asarray([sp_pid_map[p] for p in sp_pids], dtype=np.int32)
        sp_boot_m = _make_boot_multiplicity(len(sp_uniq_pids), n_boot, np.random.default_rng(int(seed) + 303))
        sp_labels = np.concatenate(
            [np.zeros(len(sp_out_idx), dtype=np.int32), np.ones(len(sp_out_idx), dtype=np.int32)]
        )
        sp_w_all = np.concatenate([sp_crop_w, sp_crop_w])
        sp_p_all = np.concatenate([sp_pid_idx, sp_pid_idx])
    else:
        sp_cell_w = None
        sp_uniq_pids = []
        sp_boot_m = None
        sp_labels = None
        sp_w_all = None
        sp_p_all = None

    unrotated_maps = None
    unrot_logit_ci = {"value": None, "ci_low": None, "ci_high": None}
    unrot_auroc_ci = {"value": None, "ci_low": None, "ci_high": None}
    per_orientation = {}

    for tid, ori_name in enumerate(D4_NAMES):
        maps_t, wrong_by_idx = _score_orientation(
            critic, generator, tho_imgs, tid, wrong_partner_of, device, bs=batch_size
        )
        if tid == 0:
            unrotated_maps = maps_t
            pt_logit, bt_logit = _patient_mean_logit_and_boot(
                maps_t, tho_cell_w, tho_pid_idx, len(tho_uniq_pids), tho_boot_m
            )
            unrot_logit_ci = _summarize_boot(pt_logit, bt_logit)
            ori_logit = pt_logit
        else:
            ori_logit = _patient_mean_logit_and_boot(
                maps_t, tho_cell_w, tho_pid_idx, len(tho_uniq_pids), boot_m=None
            )

        if sp_out_idx:
            sp_right_scores = _crop_scores_from_maps(maps_t[sp_out_idx], sp_cell_w, frac=TOP_K_FRAC)
            sp_wrong_maps = np.stack([wrong_by_idx[i] for i in sp_out_idx], axis=0)
            sp_wrong_scores = _crop_scores_from_maps(sp_wrong_maps, sp_cell_w, frac=TOP_K_FRAC)
            sp_scores_all = np.concatenate([sp_right_scores, sp_wrong_scores])
            if tid == 0:
                pt_auc, bt_auc = _bootstrap_auroc(
                    sp_scores_all, sp_labels, sp_w_all, sp_p_all, len(sp_uniq_pids), sp_boot_m
                )
                unrot_auroc_ci = _summarize_boot(pt_auc, bt_auc)
                ori_auc = pt_auc
            else:
                ori_auc = weighted_auroc(sp_scores_all, sp_labels, sp_w_all)
        else:
            ori_auc = float("nan")

        crop_corrs = [
            weighted_pearson_corr(maps_t[ci], unrotated_maps[ci], tho_cell_w[ci]) for ci in range(n_tho)
        ]
        fin_corrs = [c for c in crop_corrs if math.isfinite(c)]
        ori_corr = float(np.mean(fin_corrs)) if fin_corrs else float("nan")

        per_orientation[ori_name] = {
            "patient_mean_logit": _clean_float(ori_logit),
            "wrong_source_crop_auroc": _clean_float(ori_auc),
            "map_corr": _clean_float(ori_corr),
        }

    worst_cells = _extract_worst_cells(unrotated_maps, tho_cell_w, tho_indices, tho_pids)

    fin_logits = [per_orientation[k]["patient_mean_logit"] for k in D4_NAMES if per_orientation[k]["patient_mean_logit"] is not None]
    fin_aurocs = [per_orientation[k]["wrong_source_crop_auroc"] for k in D4_NAMES if per_orientation[k]["wrong_source_crop_auroc"] is not None]
    non_id_corrs = [per_orientation[k]["map_corr"] for k in D4_NAMES[1:] if per_orientation[k]["map_corr"] is not None]

    logit_min = min(fin_logits) if fin_logits else None
    logit_max = max(fin_logits) if fin_logits else None
    logit_spread = (logit_max - logit_min) if (logit_min is not None and logit_max is not None) else None
    auroc_min = min(fin_aurocs) if fin_aurocs else None
    auroc_max = max(fin_aurocs) if fin_aurocs else None
    auroc_spread = (auroc_max - auroc_min) if (auroc_min is not None and auroc_max is not None) else None
    mean_map_corr = float(np.mean(non_id_corrs)) if non_id_corrs else None

    del tho_imgs, unrotated_maps, critic, generator
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    return {
        "schema": DETECTOR_SCORE_SCHEMA,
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
        "n_val_tho_crops": n_tho,
        "n_val_tho_patients": len(tho_uniq_pids),
        "cell_grid": [grid_h, grid_w],
        "top_k_frac": TOP_K_FRAC,
        "sign_average": [-1.0, 1.0],
        "unrotated": {
            "patient_mean_logit": unrot_logit_ci,
            "wrong_source_crop_auroc": unrot_auroc_ci,
            "same_patient_wrong_source": {
                "n_pairs": len(same_pairs),
                "n_patients": len(sp_uniq_pids),
                **same_pair_stats,
            },
        },
        "rotation": {
            "orientations": list(D4_NAMES),
            "per_orientation": per_orientation,
            "patient_mean_logit_min": _clean_float(logit_min),
            "patient_mean_logit_max": _clean_float(logit_max),
            "patient_mean_logit_spread": _clean_float(logit_spread),
            "wrong_source_crop_auroc_min": _clean_float(auroc_min),
            "wrong_source_crop_auroc_max": _clean_float(auroc_max),
            "wrong_source_crop_auroc_spread": _clean_float(auroc_spread),
            "mean_map_corr": _clean_float(mean_map_corr),
        },
        "worst_cells": worst_cells,
        "created_utc": utc_now(),
    }


def score_detector_main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--critic", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--arch", required=True, choices=GENERATOR_ARCHS)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--max-crops", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-boot", type=int, default=200)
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
        report = run_detector_score(
            critic_path=args.critic,
            generator_path=args.generator,
            arch=args.arch,
            bank_dir=args.bank,
            device=dev,
            max_crops=args.max_crops,
            batch_size=args.batch_size,
            seed=args.seed,
            n_boot=args.n_boot,
        )
        write_json(args.out, report)
        print(format_score_table(report))
        return 0
    except (EvalRefusedError, OSError, RuntimeError, ValueError) as exc:
        print(f"REFUSED: {redact_text(exc)}", file=sys.stderr)
        return 2
