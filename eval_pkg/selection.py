from pathlib import Path
import re
import time

import numpy as np

from eval_pkg.constants import (
    BASELINE_KEY,
    CKPT_KINDS,
    FIXED_FAMILIES,
    FIXED_RULES,
    MATCHED_STEPS,
    MODEL_FAMILIES,
    SELECTABLE_FAMILIES,
    SELECTION_RULE,
    SELECTION_SCHEMA,
    VAL_SCORES_SCHEMA,
    EvalRefusedError,
)
from eval_pkg.extractors import load_feature_extractor
from eval_pkg.generators import load_generator
from eval_pkg.io_utils import (
    device_label,
    is_finite_number,
    read_json,
    sha256_file,
    utc_now,
    write_json,
    write_json_once,
)
from eval_pkg.metrics import extract_all_features, kid_bootstrap_ci, run_generator_on_crops


def _parse_step_kind(name):
    m = re.search(r"(\d{5,6})[_@-]?(ema|raw)", str(name), re.I)
    if not m:
        return None
    step = int(m.group(1))
    kind = m.group(2).lower()
    if step in MATCHED_STEPS and kind in CKPT_KINDS:
        return step, kind
    return None


def _extract_kid_phikon(entry):
    if not isinstance(entry, dict):
        return None
    for key in ("kid_phikon_v2", "kid_phikon"):
        block = entry.get(key)
        if isinstance(block, dict) and is_finite_number(block.get("kid")):
            return float(block["kid"])
    if is_finite_number(entry.get("kid")):
        return float(entry["kid"])
    return None


def select_from_candidates(candidates, family):
    if family not in SELECTABLE_FAMILIES:
        raise EvalRefusedError(f"family {family} does not use validation selection")
    expected = {(step, kind) for step in MATCHED_STEPS for kind in CKPT_KINDS}
    prefix = MODEL_FAMILIES[family]["prefix"]
    found = {}
    for item in candidates:
        if not isinstance(item, dict):
            raise EvalRefusedError("invalid validation candidate entry")
        step = item.get("step")
        kind = str(item.get("kind", "")).lower()
        kid = item.get("kid_val_phikon")
        if type(step) is not int or kind not in CKPT_KINDS or (step, kind) not in expected:
            raise EvalRefusedError(f"candidate outside the 8 matched milestones: {step}_{kind}")
        if not is_finite_number(kid):
            raise EvalRefusedError(f"non-finite validation KID for {step}_{kind}")
        if (step, kind) in found:
            raise EvalRefusedError(f"duplicate candidate {step}_{kind}")
        found[(step, kind)] = {
            "tag": str(item.get("tag") or f"{prefix}_{step:06d}_{kind}"),
            "name": str(item.get("name") or f"gen_{step:06d}_{kind}.pt"),
            "step": step,
            "kind": kind,
            "kid_val_phikon": float(kid),
            "checkpoint_sha256": str(item.get("checkpoint_sha256") or "").lower(),
        }
    if set(found.keys()) != expected:
        raise EvalRefusedError(f"expected 8/8 val candidates for {family}, found {len(found)}")
    ranked = sorted(found.values(), key=lambda x: (x["kid_val_phikon"], -x["step"], x["kind"]))
    return ranked[0], ranked


def load_candidates_from_val_scores(val_json_path, family, ckpt_entries=None):
    data = read_json(val_json_path)
    models = data.get("models")
    if not isinstance(models, dict):
        raise EvalRefusedError("val_scores.json missing models dict")
    expected_shas = {}
    if ckpt_entries is not None:
        if len(ckpt_entries) != 8:
            raise EvalRefusedError(f"expected 8 checkpoints for {family}")
        for entry in ckpt_entries:
            expected_shas[(int(entry["step"]), str(entry["kind"]).lower())] = str(entry["sha256"]).lower()
    candidates = []
    for key, row in models.items():
        if key in (BASELINE_KEY, "real"):
            continue
        parsed = _parse_step_kind(key)
        if parsed is None:
            continue
        step, kind = parsed
        kid = _extract_kid_phikon(row)
        if kid is None:
            raise EvalRefusedError(f"{family} {key}: missing or non-finite validation Phikon-v2 KID")
        sha = str((row or {}).get("checkpoint_sha256") or "").strip().lower()
        if expected_shas:
            want = expected_shas.get((step, kind))
            if not want or sha != want:
                raise EvalRefusedError(f"{family} {key}: checkpoint sha256 mismatch in val_scores.json")
        candidates.append(
            {
                "tag": key,
                "name": f"gen_{step:06d}_{kind}.pt",
                "step": step,
                "kind": kind,
                "kid_val_phikon": kid,
                "checkpoint_sha256": sha,
            }
        )
    selected, ranked = select_from_candidates(candidates, family)
    return data, selected, ranked


def _verify_val_bank_hashes(val_data, leak_cert):
    val_bank = val_data.get("val_bank_sha256")
    if not isinstance(val_bank, dict):
        return
    for name in ("val_tho.npy", "val_he.npy"):
        want = leak_cert["val_bank_sha256"].get(name)
        got = val_bank.get(name)
        if want and got != want:
            raise EvalRefusedError(f"val_scores.json used mismatched {name} for fold {leak_cert['fold']}")


def record_val_selection(fold, family, val_scores_path, provenance, leak_cert, out_dir):
    if family not in SELECTABLE_FAMILIES:
        raise EvalRefusedError(f"family {family} does not use validation selection")
    data, selected, ranked = load_candidates_from_val_scores(
        val_scores_path, family, ckpt_entries=provenance["checkpoints"]
    )
    _verify_val_bank_hashes(data, leak_cert)
    by_name = {c["name"]: c for c in provenance["checkpoints"]}
    if selected["name"] not in by_name:
        raise EvalRefusedError(f"selected checkpoint {selected['name']} not found")
    chosen = by_name[selected["name"]]
    record = {
        "schema": SELECTION_SCHEMA,
        "fold": int(fold),
        "family": family,
        "package_name": provenance["package_name"],
        "arch": provenance["arch"],
        "rule": SELECTION_RULE,
        "checkpoint_path": chosen["path"],
        "checkpoint_name": chosen["name"],
        "step": selected["step"],
        "kind": selected["kind"],
        "checkpoint_sha256": chosen["sha256"],
        "kid_val_phikon": selected["kid_val_phikon"],
        "all_8": ranked,
        "val_scores_sha256": sha256_file(val_scores_path),
        "val_bank_sha256": dict(leak_cert["val_bank_sha256"]),
        "train_env": dict(provenance["train_env"]),
        "data_sha256": provenance["data_sha256"],
        "code_sha256": provenance["code_sha256"],
        "created_utc": utc_now(),
    }
    dest = Path(out_dir) / f"selected_fold{int(fold)}_{family}.json"
    return write_json_once(dest, record), dest


def record_fixed_selection(fold, family, provenance, leak_cert, out_dir):
    if family not in FIXED_FAMILIES:
        raise EvalRefusedError(f"family {family} does not use a fixed milestone")
    if len(provenance["checkpoints"]) != 1:
        raise EvalRefusedError(f"expected single fixed checkpoint for {family}")
    chosen = provenance["checkpoints"][0]
    record = {
        "schema": SELECTION_SCHEMA,
        "fold": int(fold),
        "family": family,
        "package_name": provenance["package_name"],
        "arch": provenance["arch"],
        "rule": FIXED_RULES[family],
        "checkpoint_path": chosen["path"],
        "checkpoint_name": chosen["name"],
        "step": chosen["step"],
        "kind": "fixed",
        "checkpoint_sha256": chosen["sha256"],
        "kid_val_phikon": None,
        "all_8": None,
        "val_scores_sha256": None,
        "val_bank_sha256": dict(leak_cert["val_bank_sha256"]),
        "train_env": dict(provenance["train_env"]),
        "data_sha256": provenance["data_sha256"],
        "code_sha256": provenance["code_sha256"],
        "created_utc": utc_now(),
    }
    dest = Path(out_dir) / f"selected_fold{int(fold)}_{family}.json"
    return write_json_once(dest, record), dest


def score_val_fold(
    fold,
    family,
    data_dir,
    provenance,
    leak_cert,
    out_dir,
    device,
    weights_dir="./weights",
    n_boot=1000,
    seed=2026,
    allow_download=True,
    extractor=None,
    gen_bs=8,
    feat_bs=32,
):
    import torch

    if family not in SELECTABLE_FAMILIES:
        return record_fixed_selection(fold, family, provenance, leak_cert, out_dir)
    bank_dir = Path(data_dir) / f"fold_{int(fold)}" / "10X_full"
    val_tho_arr = np.load(str(bank_dir / "val_tho.npy"), mmap_mode="r")
    val_he_arr = np.load(str(bank_dir / "val_he.npy"), mmap_mode="r")
    tho = [np.array(val_tho_arr[i]) for i in range(len(val_tho_arr))]
    he = [np.array(val_he_arr[i]) for i in range(len(val_he_arr))]

    ph = extractor if extractor is not None else load_feature_extractor(
        "phikon_v2", device=device, weights_dir=weights_dir, allow_download=allow_download
    )
    fp = extract_all_features(he, ph, device, bs=feat_bs)
    up = extract_all_features(tho, ph, device, bs=feat_bs)
    unst_kid = kid_bootstrap_ci(up, fp, n_boot=n_boot, sub_size=None, seed=seed, device=device)

    prefix = MODEL_FAMILIES[family]["prefix"]
    models_out = {}
    candidates = []
    t0 = time.time()
    for entry in sorted(provenance["checkpoints"], key=lambda x: (int(x["step"]), str(x["kind"]))):
        step = int(entry["step"])
        kind = str(entry["kind"]).lower()
        tag = f"{prefix}_{step:06d}_{kind}"
        g = load_generator(provenance["arch"], entry["path"], device)
        preds = run_generator_on_crops(g, tho, device, bs=gen_bs)
        gp = extract_all_features(preds, ph, device, bs=feat_bs)
        kp = kid_bootstrap_ci(gp, fp, n_boot=n_boot, sub_size=None, seed=seed, device=device)
        del g
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
        if not is_finite_number(kp.get("kid")):
            raise EvalRefusedError(f"non-finite validation KID for {tag}")
        models_out[tag] = {
            "arch": provenance["arch"],
            "step": step,
            "kind": kind,
            "checkpoint": entry["name"],
            "checkpoint_sha256": entry["sha256"],
            "kid_phikon_v2": kp,
        }
        candidates.append(
            {
                "tag": tag,
                "name": entry["name"],
                "step": step,
                "kind": kind,
                "kid_val_phikon": float(kp["kid"]),
                "checkpoint_sha256": entry["sha256"],
            }
        )

    selected, ranked = select_from_candidates(candidates, family)
    val_dir = Path(out_dir) / "val_scores" / f"fold_{int(fold)}_{family}"
    val_dir.mkdir(parents=True, exist_ok=True)
    vs_path = val_dir / "val_scores.json"
    val_doc = {
        "schema": VAL_SCORES_SCHEMA,
        "fold": int(fold),
        "family": family,
        "arch": provenance["arch"],
        "rule": SELECTION_RULE,
        "n_tho": len(tho),
        "n_he": len(he),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "val_bank_sha256": dict(leak_cert["val_bank_sha256"]),
        "train_env": dict(provenance["train_env"]),
        "score_device": device_label(device),
        "unstained_kid_phikon_v2": unst_kid,
        "models": models_out,
        "selected": selected,
        "all_8": ranked,
        "elapsed_sec": round(time.time() - t0, 2),
        "created_utc": utc_now(),
    }
    write_json(vs_path, val_doc)
    write_json(
        val_dir / "VAL_DONE.json",
        {
            "schema": "val_done_eval_v1",
            "status": "done",
            "valid": True,
            "fold": int(fold),
            "family": family,
            "val_scores_sha256": sha256_file(vs_path),
            "created_utc": utc_now(),
        },
    )
    return record_val_selection(fold, family, vs_path, provenance, leak_cert, out_dir)
