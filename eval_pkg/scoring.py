from pathlib import Path
import time

import numpy as np

from eval_pkg.constants import (
    BASELINE_KEY,
    MODEL_FAMILIES,
    REAL_FOLD_SCHEMA,
    SEED,
    TEST_DONE_SCHEMA,
    TEST_SCORE_SCHEMA,
    EvalRefusedError,
)
from eval_pkg.extractors import load_feature_extractor
from eval_pkg.generators import load_generator
from eval_pkg.io_utils import (
    device_label,
    is_finite_number,
    mark_test_done,
    read_json,
    reserve_test_slot,
    sha256_file,
    sha256_json,
    utc_now,
    write_json,
    write_npz_atomic,
)
from eval_pkg.metrics import (
    compute_stability,
    extract_all_features,
    kid_bootstrap_ci,
    run_generator_on_crops,
)
from eval_pkg.photometry import (
    compute_photometry_summary,
    per_crop_photometry_and_he,
    precompute_eroded_glass_masks,
)
from eval_pkg import stats as S


def _first_finite(*vals):
    for v in vals:
        if is_finite_number(v):
            return float(v)
    return None


def _kid_pair_metrics(blocks, p_pred, p_real):
    s_pred = {int(x) for x in p_pred}
    s_real = {int(x) for x in p_real}
    s_all = s_pred | s_real
    s_both = s_pred & s_real
    return {
        "bal_all": S.jackknife(lambda s: S.kid_balanced(blocks, s), s_all) if len(s_all) >= 2 else None,
        "bal_both": S.jackknife(lambda s: S.kid_balanced(blocks, s), s_both) if len(s_both) >= 2 else None,
        "pooled_jack": S.jackknife(lambda s: S.kid_pooled(blocks, s), s_all) if len(s_all) >= 2 else None,
        "real_he_floor_all": S.real_he_floor(blocks, s_real) if len(s_real) >= 4 else None,
        "real_he_floor_both": S.real_he_floor(blocks, s_both) if len(s_both) >= 4 else None,
    }


def _sharpness_block(photo, real_photo):
    real_tis = _first_finite((real_photo or {}).get("tissue_lap_var_median"))
    real_all = _first_finite((real_photo or {}).get("lap_var_median"))
    pred_tis = _first_finite((photo or {}).get("tissue_lap_var_median"))
    pred_all = _first_finite((photo or {}).get("lap_var_median"))
    return {
        "sharpness_tissue": float(pred_tis / real_tis) if (pred_tis is not None and real_tis and real_tis > 0) else None,
        "sharpness_all": float(pred_all / real_all) if (pred_all is not None and real_all and real_all > 0) else None,
        "tissue_lap_var_median": pred_tis,
        "lap_var_median": pred_all,
        "real_tissue_lap_var_median": real_tis,
        "real_lap_var_median": real_all,
        "tissue_crop_count": int((photo or {}).get("tissue_crop_count", 0)),
    }


def _save_or_verify_real(out_dir, fold, fp_np, fi_np, p_real_np, real_records, real_photo, he_native_info, bank_sha, metrics_sha):
    npz_name = f"real_fold{int(fold)}.npz"
    json_name = f"real_fold{int(fold)}.json"
    npz_path = Path(out_dir) / npz_name
    json_path = Path(out_dir) / json_name
    if npz_path.is_file() and json_path.is_file():
        prev = read_json(json_path)
        if (
            prev.get("real_npz_sha256") != sha256_file(npz_path)
            or prev.get("bank_sha256") != bank_sha
            or prev.get("metrics_sha256") != metrics_sha
            or prev.get("p_real") != [int(x) for x in p_real_np]
        ):
            raise EvalRefusedError(f"existing real_fold{fold} artifacts do not match this run")
        return json_name, json_path, npz_name, npz_path
    write_npz_atomic(
        npz_path,
        real_phikon=fp_np.astype(np.float32),
        real_inception=fi_np.astype(np.float32),
        p_real=p_real_np.astype(np.int32),
    )
    meta = {
        "schema": REAL_FOLD_SCHEMA,
        "fold": int(fold),
        "n_he": int(len(p_real_np)),
        "p_real": [int(x) for x in p_real_np],
        "records": real_records,
        "photometry": real_photo,
        "he_is_native": he_native_info,
        "real_npz": npz_name,
        "real_npz_sha256": sha256_file(npz_path),
        "bank_sha256": bank_sha,
        "metrics_sha256": metrics_sha,
        "created_utc": utc_now(),
    }
    write_json(json_path, meta)
    return json_name, json_path, npz_name, npz_path


def _save_or_verify_baseline(
    out_dir,
    fold,
    up_np,
    ui_np,
    fp_np,
    fi_np,
    p_pred_np,
    p_real_np,
    tho_records,
    tho_photo,
    real_photo,
    real_json_name,
    real_json_sha,
    real_npz_name,
    real_npz_sha,
    bank_sha,
    metrics_sha,
    leak_cert_sha,
    kid_fn,
    score_device,
    n_boot,
    seed,
):
    npz_name = f"pred_{BASELINE_KEY}_fold{int(fold)}.npz"
    json_name = f"test_scores_{BASELINE_KEY}_fold{int(fold)}.json"
    npz_path = Path(out_dir) / npz_name
    json_path = Path(out_dir) / json_name
    if npz_path.is_file() and json_path.is_file():
        prev = read_json(json_path)
        if prev.get("bank_sha256") != bank_sha or prev.get("real_npz_sha256") != real_npz_sha:
            raise EvalRefusedError(f"existing {BASELINE_KEY} fold {fold} artifacts mismatch")
        return {npz_name: npz_path, json_name: json_path}
    write_npz_atomic(
        npz_path,
        pred_phikon=up_np.astype(np.float32),
        pred_inception=ui_np.astype(np.float32),
        p_pred=p_pred_np.astype(np.int32),
    )
    p_pred = [int(x) for x in p_pred_np]
    p_real = [int(x) for x in p_real_np]
    kp = kid_fn(up_np, fp_np, n_boot, seed)
    ki = kid_fn(ui_np, fi_np, n_boot, seed)
    kp_pair = _kid_pair_metrics(S.compute_blocks(up_np, fp_np, p_pred, p_real), p_pred, p_real)
    ki_pair = _kid_pair_metrics(S.compute_blocks(ui_np, fi_np, p_pred, p_real), p_pred, p_real)
    rt = _first_finite((real_photo or {}).get("tissue_lap_var_median"))
    pt = _first_finite((tho_photo or {}).get("tissue_lap_var_median"))
    rg = _first_finite((real_photo or {}).get("glass_luma_median"))
    pg = _first_finite((tho_photo or {}).get("glass_luma_median"))
    row = {
        "schema": TEST_SCORE_SCHEMA,
        "fold": int(fold),
        "family": BASELINE_KEY,
        "arch": None,
        "checkpoint_sha256": None,
        "step": None,
        "kind": None,
        "selection_rule": None,
        "selection_sha256": None,
        "n_tho": len(p_pred),
        "n_he": len(p_real),
        "p_pred": p_pred,
        "p_real": p_real,
        "pred_npz": npz_name,
        "pred_npz_sha256": sha256_file(npz_path),
        "real_npz": real_npz_name,
        "real_npz_sha256": real_npz_sha,
        "real_json": real_json_name,
        "real_json_sha256": real_json_sha,
        "bank_sha256": bank_sha,
        "metrics_sha256": metrics_sha,
        "leak_cert_sha256": leak_cert_sha,
        "train_env": None,
        "score_device": score_device,
        "seed": int(seed),
        "n_boot": int(n_boot),
        "kid_phikon": kp,
        "kid_inception": ki,
        "kid_bal_phikon_all": kp_pair["bal_all"],
        "kid_bal_phikon_both": kp_pair["bal_both"],
        "kid_pooled_phikon_jack": kp_pair["pooled_jack"],
        "kid_bal_inception_all": ki_pair["bal_all"],
        "kid_bal_inception_both": ki_pair["bal_both"],
        "kid_pooled_inception_jack": ki_pair["pooled_jack"],
        "real_he_floor_phikon_all": kp_pair["real_he_floor_all"],
        "real_he_floor_phikon_both": kp_pair["real_he_floor_both"],
        "real_he_floor_inception_all": ki_pair["real_he_floor_all"],
        "real_he_floor_inception_both": ki_pair["real_he_floor_both"],
        "sharpness_tissue": float(pt / rt) if (pt is not None and rt and rt > 0) else None,
        "glass_err": float(abs(pg - rg)) if (pg is not None and rg is not None) else None,
        "he_ratio_pred": None,
        "he_ratio_real": None,
        "he_ratio_rel_err": None,
        "photometry": tho_photo,
        "sharpness": _sharpness_block(tho_photo, real_photo),
        "stability": None,
        "pred_records": tho_records,
        "stab_per_crop": None,
        "elapsed_sec": 0.0,
        "created_utc": utc_now(),
    }
    write_json(json_path, row)
    return {npz_name: npz_path, json_name: json_path}


def score_test_once(
    fold,
    family,
    arch,
    checkpoint_sha256,
    step,
    kind,
    selection_rule,
    selection_sha256,
    tho,
    he,
    p_pred,
    p_real,
    out_dir,
    lock_path,
    bank_sha256,
    metrics_sha256,
    infer_fn,
    phikon_fn,
    inception_fn,
    photo_fn,
    records_fn,
    stab_fn,
    kid_fn,
    train_env=None,
    data_sha256=None,
    score_device="cpu",
    leak_cert_sha256=None,
    he_native_info=None,
    n_boot=1000,
    seed=SEED,
    stab_border=24,
    stab_bs=8,
    write_baseline=True,
):
    if family not in MODEL_FAMILIES:
        raise EvalRefusedError(f"invalid model family: {family}")
    p_pred = [int(x) for x in p_pred]
    p_real = [int(x) for x in p_real]
    if len(tho) != len(p_pred) or len(he) != len(p_real):
        raise EvalRefusedError("test image count does not match patient ID list")
    if len(tho) < 2 or len(he) < 2 or len(set(p_pred)) < 2 or len(set(p_real)) < 2:
        raise EvalRefusedError("insufficient crops or patients for test scoring")
    for label, pids in (("tho", p_pred), ("he", p_real)):
        _, counts = np.unique(np.asarray(pids), return_counts=True)
        if int(counts.min()) < 2:
            raise EvalRefusedError(f"domain {label} has a patient with fewer than 2 crops")

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    bank_digest = sha256_json(bank_sha256)
    ticket = reserve_test_slot(lock_path, fold, family, checkpoint_sha256, bank_digest, metrics_sha256)

    t0 = time.time()
    fp_np = np.asarray(phikon_fn(he), dtype=np.float32)
    fi_np = np.asarray(inception_fn(he), dtype=np.float32)
    real_photo = photo_fn(he, False)
    real_records = records_fn(he)
    p_pred_np = np.asarray(p_pred, dtype=np.int32)
    p_real_np = np.asarray(p_real, dtype=np.int32)
    real_json_name, real_json_path, real_npz_name, real_npz_path = _save_or_verify_real(
        out_p, fold, fp_np, fi_np, p_real_np, real_records, real_photo, he_native_info, bank_sha256, metrics_sha256
    )
    real_json_sha = sha256_file(real_json_path)
    real_npz_sha = sha256_file(real_npz_path)

    written = {real_npz_name: real_npz_path, real_json_name: real_json_path}
    if write_baseline:
        up_np = np.asarray(phikon_fn(tho), dtype=np.float32)
        ui_np = np.asarray(inception_fn(tho), dtype=np.float32)
        tho_photo = photo_fn(tho, True)
        tho_records = records_fn(tho)
        written.update(
            _save_or_verify_baseline(
                out_p,
                fold,
                up_np,
                ui_np,
                fp_np,
                fi_np,
                p_pred_np,
                p_real_np,
                tho_records,
                tho_photo,
                real_photo,
                real_json_name,
                real_json_sha,
                real_npz_name,
                real_npz_sha,
                bank_sha256,
                metrics_sha256,
                leak_cert_sha256,
                kid_fn,
                score_device,
                n_boot,
                seed,
            )
        )

    pred = infer_fn(tho)
    gp_np = np.asarray(phikon_fn(pred), dtype=np.float32)
    gi_np = np.asarray(inception_fn(pred), dtype=np.float32)
    photo = photo_fn(pred, True)
    pred_records = records_fn(pred)
    kp = kid_fn(gp_np, fp_np, n_boot, seed)
    ki = kid_fn(gi_np, fi_np, n_boot, seed)
    kp_pair = _kid_pair_metrics(S.compute_blocks(gp_np, fp_np, p_pred, p_real), p_pred, p_real)
    ki_pair = _kid_pair_metrics(S.compute_blocks(gi_np, fi_np, p_pred, p_real), p_pred, p_real)
    stab, stab_per_crop = stab_fn(tho, stab_bs, stab_border)

    pred_med = S.patient_medians(S.image_tables(pred_records, p_pred))
    real_med = S.patient_medians(S.image_tables(real_records, p_real))
    both = set(p_pred) & set(p_real)
    he_pred_bal, he_real_bal, he_rel_bal = None, None, None
    if any(p in pred_med["he"] for p in both) and any(p in real_med["he"] for p in both):
        he_pred_bal, he_real_bal = S.paired_means(pred_med["he"], real_med["he"], both, True)
        he_rel_bal = float(abs(he_pred_bal - he_real_bal) / max(he_real_bal, 1e-6))
    rt = _first_finite((real_photo or {}).get("tissue_lap_var_median"))
    pt_l = _first_finite((photo or {}).get("tissue_lap_var_median"))
    rg = _first_finite((real_photo or {}).get("glass_luma_median"))
    pg = _first_finite((photo or {}).get("glass_luma_median"))

    pred_npz_name = f"pred_{family}_fold{int(fold)}.npz"
    pred_npz_path = out_p / pred_npz_name
    write_npz_atomic(pred_npz_path, pred_phikon=gp_np, pred_inception=gi_np, p_pred=p_pred_np)
    json_name = f"test_scores_{family}_fold{int(fold)}.json"
    json_path = out_p / json_name
    row = {
        "schema": TEST_SCORE_SCHEMA,
        "fold": int(fold),
        "family": family,
        "arch": arch,
        "checkpoint_sha256": str(checkpoint_sha256).lower(),
        "step": step,
        "kind": kind,
        "selection_rule": selection_rule,
        "selection_sha256": selection_sha256,
        "n_tho": len(p_pred),
        "n_he": len(p_real),
        "p_pred": p_pred,
        "p_real": p_real,
        "pred_npz": pred_npz_name,
        "pred_npz_sha256": sha256_file(pred_npz_path),
        "real_npz": real_npz_name,
        "real_npz_sha256": real_npz_sha,
        "real_json": real_json_name,
        "real_json_sha256": real_json_sha,
        "bank_sha256": bank_sha256,
        "data_sha256": data_sha256,
        "metrics_sha256": metrics_sha256,
        "leak_cert_sha256": leak_cert_sha256,
        "train_env": train_env,
        "score_device": score_device,
        "seed": int(seed),
        "n_boot": int(n_boot),
        "stability_border": int(stab_border),
        "stability_batch_size": int(stab_bs),
        "noise_sigma_u8": 4.0,
        "noise_seed": 0,
        "kid_phikon": kp,
        "kid_inception": ki,
        "kid_bal_phikon_all": kp_pair["bal_all"],
        "kid_bal_phikon_both": kp_pair["bal_both"],
        "kid_pooled_phikon_jack": kp_pair["pooled_jack"],
        "kid_bal_inception_all": ki_pair["bal_all"],
        "kid_bal_inception_both": ki_pair["bal_both"],
        "kid_pooled_inception_jack": ki_pair["pooled_jack"],
        "real_he_floor_phikon_all": kp_pair["real_he_floor_all"],
        "real_he_floor_phikon_both": kp_pair["real_he_floor_both"],
        "real_he_floor_inception_all": ki_pair["real_he_floor_all"],
        "real_he_floor_inception_both": ki_pair["real_he_floor_both"],
        "sharpness_tissue": float(pt_l / rt) if (pt_l is not None and rt and rt > 0) else None,
        "glass_err": float(abs(pg - rg)) if (pg is not None and rg is not None) else None,
        "he_ratio_pred": he_pred_bal,
        "he_ratio_real": he_real_bal,
        "he_ratio_rel_err": he_rel_bal,
        "photometry": photo,
        "sharpness": _sharpness_block(photo, real_photo),
        "stability": stab,
        "pred_records": pred_records,
        "stab_per_crop": stab_per_crop,
        "elapsed_sec": round(time.time() - t0, 2),
        "created_utc": utc_now(),
    }
    write_json(json_path, row)
    result_sha = sha256_file(json_path)
    mark_test_done(lock_path, fold, family, ticket, result_sha)
    written[pred_npz_name] = pred_npz_path
    written[json_name] = json_path
    done_path = out_p / f"TEST_DONE_{family}_fold{int(fold)}.json"
    write_json(
        done_path,
        {
            "schema": TEST_DONE_SCHEMA,
            "status": "done",
            "valid": True,
            "fold": int(fold),
            "family": family,
            "ticket": ticket,
            "result_json": json_name,
            "result_sha256": result_sha,
            "files": {k: {"sha256": sha256_file(v), "bytes": v.stat().st_size} for k, v in sorted(written.items())},
            "created_utc": utc_now(),
        },
    )
    return row, done_path


def score_test_fold(
    fold,
    family,
    selection,
    selection_path,
    data_dir,
    leak_cert,
    leak_cert_sha256,
    out_dir,
    lock_path,
    metrics_sha256,
    device,
    weights_dir="./weights",
    n_boot=1000,
    seed=SEED,
    stab_border=24,
    stab_bs=8,
    allow_download=True,
    phikon_ext=None,
    inception_ext=None,
):
    import torch

    ckpt_path = Path(selection["checkpoint_path"])
    if not ckpt_path.is_file() or sha256_file(ckpt_path) != selection["checkpoint_sha256"]:
        raise EvalRefusedError(f"selected checkpoint sha256 mismatch for {family} fold {fold}")
    test_dir = Path(data_dir) / f"fold_{int(fold)}" / "10X_test"
    tho_arr = np.load(str(test_dir / "test_tho.npy"), mmap_mode="r")
    he_arr = np.load(str(test_dir / "test_he.npy"), mmap_mode="r")
    pid_data = read_json(test_dir / "test_patient_ids.json")
    p_pred = [int(x) for x in pid_data["tho"]]
    p_real = [int(x) for x in pid_data["he"]]
    nat = np.load(str(test_dir / "test_he_is_native.npy"))
    he_native_info = {
        "n_total": int(len(nat)),
        "n_native": int((nat == 1).sum()),
        "n_rescaled_2688": int((nat == 0).sum()),
    }
    tho = [np.array(tho_arr[i]) for i in range(len(tho_arr))]
    he = [np.array(he_arr[i]) for i in range(len(he_arr))]

    ph = phikon_ext if phikon_ext is not None else load_feature_extractor(
        "phikon_v2", device=device, weights_dir=weights_dir, allow_download=allow_download
    )
    inc = inception_ext if inception_ext is not None else load_feature_extractor(
        "inception_v3", device=device, weights_dir=weights_dir, allow_download=allow_download
    )
    glass = precompute_eroded_glass_masks(tho, erode_px=4, device=device)
    g = load_generator(selection["arch"], ckpt_path, device)

    try:
        return score_test_once(
            fold=fold,
            family=family,
            arch=selection["arch"],
            checkpoint_sha256=selection["checkpoint_sha256"],
            step=selection.get("step"),
            kind=selection.get("kind"),
            selection_rule=selection.get("rule"),
            selection_sha256=sha256_file(selection_path),
            tho=tho,
            he=he,
            p_pred=p_pred,
            p_real=p_real,
            out_dir=Path(out_dir) / f"fold_{int(fold)}",
            lock_path=lock_path,
            bank_sha256=dict(leak_cert["test_bank_sha256"]),
            metrics_sha256=metrics_sha256,
            infer_fn=lambda imgs: run_generator_on_crops(g, imgs, device, bs=stab_bs),
            phikon_fn=lambda imgs: extract_all_features(imgs, ph, device).numpy(),
            inception_fn=lambda imgs: extract_all_features(imgs, inc, device).numpy(),
            photo_fn=lambda imgs, use_glass: compute_photometry_summary(
                imgs, device=device, tho_glass_masks=glass if use_glass else None
            ),
            records_fn=lambda imgs: per_crop_photometry_and_he(imgs, device=device),
            stab_fn=lambda imgs, bs, border: compute_stability(g, imgs, device, bs=bs, border=border),
            kid_fn=lambda a, b, nb, sd: kid_bootstrap_ci(a, b, n_boot=nb, sub_size=None, seed=sd, device=device),
            train_env=selection.get("train_env"),
            data_sha256=selection.get("data_sha256"),
            score_device=device_label(device),
            leak_cert_sha256=leak_cert_sha256,
            he_native_info=he_native_info,
            n_boot=n_boot,
            seed=seed,
            stab_border=stab_border,
            stab_bs=stab_bs,
            write_baseline=True,
        )
    finally:
        del g
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
