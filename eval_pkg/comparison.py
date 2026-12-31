from pathlib import Path
import tarfile

import numpy as np

from eval_pkg.constants import (
    BASELINE_KEY,
    COMPARISON_SCHEMA,
    FAMILY_ORDER,
    IMAGE_EXTENSIONS,
    MODEL_FAMILIES,
    NUM_FOLDS,
    PRIORITY_PAIRS,
    STABILITY_DIFF_KEYS,
    STABILITY_KEYS,
    TEST_SCORE_SCHEMA,
    WEIGHT_EXTENSIONS,
    EvalRefusedError,
)
from eval_pkg.integrity import require_same_environment
from eval_pkg.io_utils import (
    is_finite_number,
    read_json,
    sha256_file,
    utc_now,
    write_bytes_atomic,
    write_json,
    write_sha256_sidecar,
)
from eval_pkg import stats as S


def _t_for(n, t_table):
    if t_table and n in t_table:
        return float(t_table[n])
    return None


def _jk_safe(fn, patients, t_table):
    items = sorted(patients)
    if len(items) < 2:
        return None
    return S.jackknife(fn, items, t=_t_for(len(items), t_table))


def _stability_tables(stab_per_crop, p_pred):
    if not isinstance(stab_per_crop, dict):
        return None, None
    tables = {}
    means = {}
    for k in STABILITY_KEYS:
        if k not in stab_per_crop:
            tables[k] = {}
            means[k] = {}
            continue
        grp = S.group_by_patient(stab_per_crop[k], p_pred)
        tables[k] = grp
        means[k] = {p: float(np.mean(v)) for p, v in grp.items()}
    return tables, means


def _pooled_stab_key(tables, key, patients):
    vals = []
    for p in sorted(tables[key]):
        if p in patients:
            vals.extend(tables[key][p])
    return float(np.mean(vals)) if vals else None


def _kid_on_subset(blocks, subset_all, subset_both, t_table):
    p_present = subset_all & set(blocks["p_pred"])
    h_present = subset_all & set(blocks["p_real"])
    ok_all = len(p_present) >= 1 and len(h_present) >= 1 and len(subset_all) >= 2
    ok_both = len(subset_both) >= 2
    return {
        "bal_all": _jk_safe(lambda s: S.kid_balanced(blocks, s), subset_all, t_table) if ok_all else None,
        "bal_both": _jk_safe(lambda s: S.kid_balanced(blocks, s), subset_both, t_table) if ok_both else None,
        "pooled": _jk_safe(lambda s: S.kid_pooled(blocks, s), subset_all, t_table) if ok_all else None,
        "real_he_floor_all": S.real_he_floor(blocks, h_present) if len(h_present) >= 4 else None,
        "real_he_floor_both": S.real_he_floor(blocks, subset_both) if len(subset_both) >= 4 else None,
    }


def _pair_image_metric(pred_tbl, real_tbl, pred_med, real_med, key, fn_bal, fn_pool, subset_all, subset_both, t_table):
    pt_all = subset_all & set(pred_med[key])
    ph_all = subset_all & set(real_med[key])
    both_k = pt_all & ph_all
    return {
        "bal_all": (
            _jk_safe(lambda s: fn_bal(pred_med[key], real_med[key], s, False), pt_all | ph_all, t_table)
            if (len(pt_all) >= 2 and len(ph_all) >= 2)
            else None
        ),
        "bal_both": (
            _jk_safe(lambda s: fn_bal(pred_med[key], real_med[key], s, True), both_k, t_table)
            if len(both_k) >= 2
            else None
        ),
        "pooled": fn_pool(pred_tbl, real_tbl, subset_all),
    }


def _he_metrics(pred_tbl, real_tbl, pred_med, real_med, subset_all, t_table):
    pt = subset_all & set(pred_med["he"])
    ph = subset_all & set(real_med["he"])
    both_k = pt & ph
    pooled = S.pooled_he_ratio(pred_tbl, real_tbl, subset_all)
    return {
        "he_ratio_pred": {
            "bal_all": _jk_safe(lambda s: S.patient_mean(pred_med["he"], s), pt, t_table) if len(pt) >= 2 else None,
            "bal_both": _jk_safe(lambda s: S.patient_mean(pred_med["he"], s), both_k, t_table) if len(both_k) >= 2 else None,
            "pooled": pooled[0] if pooled else None,
        },
        "he_ratio_real": {
            "bal_all": _jk_safe(lambda s: S.patient_mean(real_med["he"], s), ph, t_table) if len(ph) >= 2 else None,
            "bal_both": _jk_safe(lambda s: S.patient_mean(real_med["he"], s), both_k, t_table) if len(both_k) >= 2 else None,
            "pooled": pooled[1] if pooled else None,
        },
        "he_ratio_rel_err": {
            "bal_all": (
                _jk_safe(lambda s: S.rel_diff(pred_med["he"], real_med["he"], s, False), pt | ph, t_table)
                if (len(pt) >= 2 and len(ph) >= 2)
                else None
            ),
            "bal_both": (
                _jk_safe(lambda s: S.rel_diff(pred_med["he"], real_med["he"], s, True), both_k, t_table)
                if len(both_k) >= 2
                else None
            ),
            "pooled": pooled[2] if pooled else None,
        },
    }


def _metrics_on_subset(entry, target_set, t_table):
    bp, bi = entry["blocks_phikon"], entry["blocks_inception"]
    has_tho = set(bp["p_pred"])
    has_he = set(bp["p_real"])
    subset_all = target_set & (has_tho | has_he)
    subset_both = target_set & (has_tho & has_he)
    he_block = _he_metrics(entry["pred_tbl"], entry["real_tbl"], entry["pred_med"], entry["real_med"], subset_all, t_table)
    stab = None
    if entry["stab_tbl"] is not None:
        stab = {}
        for k in STABILITY_KEYS:
            pk = subset_all & set(entry["stab_mean"][k])
            stab[k] = {
                "bal": _jk_safe(lambda s, k=k: S.patient_mean(entry["stab_mean"][k], s), pk, t_table) if len(pk) >= 2 else None,
                "pooled": _pooled_stab_key(entry["stab_tbl"], k, subset_all),
            }
    return {
        "n_patients": len(subset_all),
        "n_patients_tho": len(subset_all & has_tho),
        "n_patients_he": len(subset_all & has_he),
        "n_patients_both": len(subset_both),
        "kid_phikon": _kid_on_subset(bp, subset_all, subset_both, t_table),
        "kid_inception": _kid_on_subset(bi, subset_all, subset_both, t_table),
        "sharpness_tissue": _pair_image_metric(
            entry["pred_tbl"], entry["real_tbl"], entry["pred_med"], entry["real_med"],
            "lap", S.sharpness_ratio, S.pooled_sharpness, subset_all, subset_both, t_table,
        ),
        "glass_err": _pair_image_metric(
            entry["pred_tbl"], entry["real_tbl"], entry["pred_med"], entry["real_med"],
            "glass", S.abs_diff, S.pooled_glass_err, subset_all, subset_both, t_table,
        ),
        **he_block,
        "stability": stab,
    }


def _scalar(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        v = obj.get("value")
        return float(v) if is_finite_number(v) else None
    return float(obj) if is_finite_number(obj) else None


def _fold_mean_sd(by_fold):
    getters = {
        "kid_phikon.bal_all": lambda x: _scalar(x["kid_phikon"]["bal_all"]),
        "kid_phikon.bal_both": lambda x: _scalar(x["kid_phikon"]["bal_both"]),
        "kid_phikon.pooled": lambda x: _scalar(x["kid_phikon"]["pooled"]),
        "kid_inception.bal_all": lambda x: _scalar(x["kid_inception"]["bal_all"]),
        "kid_inception.bal_both": lambda x: _scalar(x["kid_inception"]["bal_both"]),
        "kid_inception.pooled": lambda x: _scalar(x["kid_inception"]["pooled"]),
        "sharpness_tissue.bal_all": lambda x: _scalar(x["sharpness_tissue"]["bal_all"]),
        "sharpness_tissue.bal_both": lambda x: _scalar(x["sharpness_tissue"]["bal_both"]),
        "sharpness_tissue.pooled": lambda x: _scalar(x["sharpness_tissue"]["pooled"]),
        "glass_err.bal_all": lambda x: _scalar(x["glass_err"]["bal_all"]),
        "glass_err.bal_both": lambda x: _scalar(x["glass_err"]["bal_both"]),
        "glass_err.pooled": lambda x: _scalar(x["glass_err"]["pooled"]),
        "he_ratio_pred.bal_all": lambda x: _scalar(x["he_ratio_pred"]["bal_all"]),
        "he_ratio_pred.bal_both": lambda x: _scalar(x["he_ratio_pred"]["bal_both"]),
        "he_ratio_pred.pooled": lambda x: _scalar(x["he_ratio_pred"]["pooled"]),
        "he_ratio_real.bal_all": lambda x: _scalar(x["he_ratio_real"]["bal_all"]),
        "he_ratio_real.bal_both": lambda x: _scalar(x["he_ratio_real"]["bal_both"]),
        "he_ratio_real.pooled": lambda x: _scalar(x["he_ratio_real"]["pooled"]),
        "he_ratio_rel_err.bal_all": lambda x: _scalar(x["he_ratio_rel_err"]["bal_all"]),
        "he_ratio_rel_err.bal_both": lambda x: _scalar(x["he_ratio_rel_err"]["bal_both"]),
        "he_ratio_rel_err.pooled": lambda x: _scalar(x["he_ratio_rel_err"]["pooled"]),
    }
    for k in STABILITY_KEYS:
        getters[f"stability.{k}.bal"] = lambda x, k=k: _scalar(x["stability"][k]["bal"]) if x["stability"] else None
        getters[f"stability.{k}.pooled"] = lambda x, k=k: _scalar(x["stability"][k]["pooled"]) if x["stability"] else None
    rows = [by_fold[f] for f in sorted(by_fold, key=int)]
    return {name: S.mean_sd([fn(r) for r in rows]) for name, fn in getters.items()}


def _paired_diff_on_subset(ma, mb, target_set, t_table):
    bpa, bia = ma["blocks_phikon"], ma["blocks_inception"]
    bpb, bib = mb["blocks_phikon"], mb["blocks_inception"]
    if bpa["p_pred"] != bpb["p_pred"] or bpa["p_real"] != bpb["p_real"]:
        raise EvalRefusedError("patient sets do not match between models for paired diff")
    has_tho = set(bpa["p_pred"])
    has_he = set(bpa["p_real"])
    subset_all = target_set & (has_tho | has_he)
    subset_both = target_set & (has_tho & has_he)
    ok_all = len(subset_all & has_tho) >= 1 and len(subset_all & has_he) >= 1 and len(subset_all) >= 2
    out = {
        "kid_phikon": {
            "bal_all": _jk_safe(lambda s: S.kid_balanced(bpa, s) - S.kid_balanced(bpb, s), subset_all, t_table) if ok_all else None,
            "bal_both": _jk_safe(lambda s: S.kid_balanced(bpa, s) - S.kid_balanced(bpb, s), subset_both, t_table) if len(subset_both) >= 2 else None,
            "pooled": _jk_safe(lambda s: S.kid_pooled(bpa, s) - S.kid_pooled(bpb, s), subset_all, t_table) if ok_all else None,
        },
        "kid_inception": {
            "bal_all": _jk_safe(lambda s: S.kid_balanced(bia, s) - S.kid_balanced(bib, s), subset_all, t_table) if ok_all else None,
            "bal_both": _jk_safe(lambda s: S.kid_balanced(bia, s) - S.kid_balanced(bib, s), subset_both, t_table) if len(subset_both) >= 2 else None,
            "pooled": _jk_safe(lambda s: S.kid_pooled(bia, s) - S.kid_pooled(bib, s), subset_all, t_table) if ok_all else None,
        },
    }
    for name, key, fn in (
        ("sharpness_tissue", "lap", S.sharpness_ratio),
        ("glass_err", "glass", S.abs_diff),
        ("he_ratio_rel_err", "he", S.rel_diff),
    ):
        pt = subset_all & set(ma["pred_med"][key]) & set(mb["pred_med"][key])
        ph = subset_all & set(ma["real_med"][key])
        both_k = pt & ph
        out[name] = {
            "bal_all": (
                _jk_safe(
                    lambda s, key=key, fn=fn: fn(ma["pred_med"][key], ma["real_med"][key], s, False)
                    - fn(mb["pred_med"][key], mb["real_med"][key], s, False),
                    pt | ph,
                    t_table,
                )
                if (len(pt) >= 2 and len(ph) >= 2)
                else None
            ),
            "bal_both": (
                _jk_safe(
                    lambda s, key=key, fn=fn: fn(ma["pred_med"][key], ma["real_med"][key], s, True)
                    - fn(mb["pred_med"][key], mb["real_med"][key], s, True),
                    both_k,
                    t_table,
                )
                if len(both_k) >= 2
                else None
            ),
        }
    if ma["stab_mean"] is not None and mb["stab_mean"] is not None:
        out["stability"] = {
            k: (
                _jk_safe(lambda s, k=k: S.patient_mean(ma["stab_mean"][k], s) - S.patient_mean(mb["stab_mean"][k], s), pk, t_table)
                if len(pk) >= 2
                else None
            )
            for k in STABILITY_DIFF_KEYS
            for pk in (subset_all & set(ma["stab_mean"][k]) & set(mb["stab_mean"][k]),)
        }
    else:
        out["stability"] = None
    return out


def _diff_mean_sd(by_fold):
    getters = {
        "kid_phikon.bal_all": lambda x: _scalar(x["kid_phikon"]["bal_all"]),
        "kid_phikon.bal_both": lambda x: _scalar(x["kid_phikon"]["bal_both"]),
        "kid_phikon.pooled": lambda x: _scalar(x["kid_phikon"]["pooled"]),
        "kid_inception.bal_all": lambda x: _scalar(x["kid_inception"]["bal_all"]),
        "kid_inception.bal_both": lambda x: _scalar(x["kid_inception"]["bal_both"]),
        "kid_inception.pooled": lambda x: _scalar(x["kid_inception"]["pooled"]),
        "sharpness_tissue.bal_all": lambda x: _scalar(x["sharpness_tissue"]["bal_all"]),
        "sharpness_tissue.bal_both": lambda x: _scalar(x["sharpness_tissue"]["bal_both"]),
        "glass_err.bal_all": lambda x: _scalar(x["glass_err"]["bal_all"]),
        "glass_err.bal_both": lambda x: _scalar(x["glass_err"]["bal_both"]),
        "he_ratio_rel_err.bal_all": lambda x: _scalar(x["he_ratio_rel_err"]["bal_all"]),
        "he_ratio_rel_err.bal_both": lambda x: _scalar(x["he_ratio_rel_err"]["bal_both"]),
    }
    for k in STABILITY_DIFF_KEYS:
        getters[f"stability.{k}"] = lambda x, k=k: _scalar(x["stability"][k]) if x["stability"] else None
    rows = [by_fold[f] for f in sorted(by_fold, key=int)]
    return {name: S.mean_sd([fn(r) for r in rows]) for name, fn in getters.items()}


def _build_entry(fold_rows):
    pred_p = np.concatenate([x["pred_phikon"] for x in fold_rows], axis=0)
    pred_i = np.concatenate([x["pred_inception"] for x in fold_rows], axis=0)
    real_p = np.concatenate([x["real_phikon"] for x in fold_rows], axis=0)
    real_i = np.concatenate([x["real_inception"] for x in fold_rows], axis=0)
    p_pred = [int(p) for x in fold_rows for p in x["p_pred"]]
    p_real = [int(p) for x in fold_rows for p in x["p_real"]]
    pred_recs = [r for x in fold_rows for r in x["pred_records"]]
    real_recs = [r for x in fold_rows for r in x["real_records"]]
    pred_tbl = S.image_tables(pred_recs, p_pred)
    real_tbl = S.image_tables(real_recs, p_real)
    stab_tbl, stab_mean = None, None
    if all(x["stab_per_crop"] is not None for x in fold_rows):
        joined = {k: [v for x in fold_rows for v in x["stab_per_crop"][k]] for k in STABILITY_KEYS}
        stab_tbl, stab_mean = _stability_tables(joined, p_pred)
    return {
        "blocks_phikon": S.compute_blocks(pred_p, real_p, p_pred, p_real),
        "blocks_inception": S.compute_blocks(pred_i, real_i, p_pred, p_real),
        "pred_tbl": pred_tbl,
        "real_tbl": real_tbl,
        "pred_med": S.patient_medians(pred_tbl),
        "real_med": S.patient_medians(real_tbl),
        "stab_tbl": stab_tbl,
        "stab_mean": stab_mean,
    }


def _verify_fold_partition(family, by_fold, fold_info):
    seen = set()
    for f_str in sorted(by_fold, key=int):
        f = int(f_str)
        entry = by_fold[f_str]
        pids = set(int(p) for p in entry["p_pred"]) | set(int(p) for p in entry["p_real"])
        for p in pids:
            if fold_info["fold_of"].get(p) != f:
                raise EvalRefusedError(f"{family} fold {f}: patient {p} does not belong to test fold {f}")
        if seen & pids:
            raise EvalRefusedError(f"{family}: duplicate patient across folds")
        seen |= pids


def aggregate_results(family_data, fold_info, t_table=None):
    if not family_data:
        raise EvalRefusedError("no test results available to compare")
    env_records = []
    for fam in sorted(family_data):
        if fam == BASELINE_KEY:
            continue
        for f_str in sorted(family_data[fam], key=int):
            row = family_data[fam][f_str]
            env_records.append(
                {
                    "fold": int(f_str),
                    "data_sha256": row.get("data_sha256"),
                    "train_env": row["train_env"],
                }
            )
    if len(env_records) >= 2:
        require_same_environment(env_records)

    all_43 = set(fold_info["all_patients"])
    outside_32 = set(fold_info["outside_legacy"])
    ordered = [f for f in FAMILY_ORDER if f in family_data] + sorted(f for f in family_data if f not in FAMILY_ORDER)

    pooled_entries = {}
    fold_entries = {}
    families_out = {}
    for fam in ordered:
        by_fold = family_data[fam]
        _verify_fold_partition(fam, by_fold, fold_info)
        folds = sorted(int(k) for k in by_fold)
        entry_all = _build_entry([by_fold[str(f)] for f in folds])
        pooled_entries[fam] = entry_all
        fold_entries[fam] = {str(f): _build_entry([by_fold[str(f)]]) for f in folds}
        item = {
            "folds_present": folds,
            "folds_missing": [f for f in range(NUM_FOLDS) if f not in folds],
            "complete_5_folds": len(folds) == NUM_FOLDS,
            "all_43": {},
            "outside_legacy_32": {},
        }
        for cohort_name, cohort in (("all_43", all_43), ("outside_legacy_32", outside_32)):
            per_fold = {str(f): _metrics_on_subset(fold_entries[fam][str(f)], cohort, t_table) for f in folds}
            item[cohort_name] = {
                "pooled": _metrics_on_subset(entry_all, cohort, t_table),
                "per_fold": per_fold,
                "mean_sd_fold": _fold_mean_sd(per_fold),
            }
        families_out[fam] = item

    model_fams = [f for f in ordered if f != BASELINE_KEY]
    pairs = []
    for a, b in PRIORITY_PAIRS:
        if a in model_fams and b in model_fams:
            pairs.append((a, b))
    seen_pairs = set(pairs) | {(b, a) for a, b in pairs}
    for i, a in enumerate(model_fams):
        for b in model_fams[i + 1 :]:
            if (a, b) not in seen_pairs:
                pairs.append((a, b))
                seen_pairs.add((a, b))

    diffs_out = {}
    for a, b in pairs:
        common = sorted(set(int(k) for k in family_data[a]) & set(int(k) for k in family_data[b]))
        if not common:
            continue
        if set(int(k) for k in family_data[a]) != set(int(k) for k in family_data[b]):
            ea = _build_entry([family_data[a][str(f)] for f in common])
            eb = _build_entry([family_data[b][str(f)] for f in common])
        else:
            ea, eb = pooled_entries[a], pooled_entries[b]
        diff_item = {"common_folds": common, "complete_5_folds": len(common) == NUM_FOLDS}
        for cohort_name, cohort in (("all_43", all_43), ("outside_legacy_32", outside_32)):
            per_fold = {
                str(f): _paired_diff_on_subset(fold_entries[a][str(f)], fold_entries[b][str(f)], cohort, t_table)
                for f in common
            }
            diff_item[cohort_name] = {
                "pooled": _paired_diff_on_subset(ea, eb, cohort, t_table),
                "per_fold": per_fold,
                "mean_sd_fold": _diff_mean_sd(per_fold),
            }
        diffs_out[f"{a}_minus_{b}"] = diff_item

    return {
        "schema": COMPARISON_SCHEMA,
        "all_families_complete": all(f in family_data and len(family_data[f]) == NUM_FOLDS for f in MODEL_FAMILIES),
        "families_present": ordered,
        "folds_sha256": fold_info["folds_sha256"],
        "families": families_out,
        "pairwise_diffs": diffs_out,
        "created_utc": utc_now(),
    }


def load_test_results(results_dir, fold_info):
    root = Path(results_dir)
    if not root.is_dir():
        raise EvalRefusedError(f"results directory not found: {root}")
    json_files = sorted(set(root.glob("test_scores_*_fold*.json")) | set(root.rglob("test_scores_*_fold*.json")))
    if not json_files:
        raise EvalRefusedError(f"no test_scores_*_fold*.json files found in {root}")
    family_data = {}
    fold_refs = {}
    for jp in json_files:
        doc = read_json(jp)
        if doc.get("schema") != TEST_SCORE_SCHEMA:
            raise EvalRefusedError(f"unexpected schema in {jp.name}")
        fam = str(doc["family"])
        fold = int(doc["fold"])
        parent = jp.parent
        p_npz = parent / doc["pred_npz"]
        r_npz = parent / doc["real_npz"]
        r_json = parent / doc["real_json"]
        for fp, key in ((p_npz, "pred_npz_sha256"), (r_npz, "real_npz_sha256"), (r_json, "real_json_sha256")):
            if not fp.is_file() or sha256_file(fp) != doc[key]:
                raise EvalRefusedError(f"missing or mismatched checksum for {fp.name}")
        r_meta = read_json(r_json)
        if r_meta.get("real_npz_sha256") != doc["real_npz_sha256"]:
            raise EvalRefusedError(f"real_fold{fold}.json checksum mismatch in {jp.name}")
        ref = {
            "real_npz_sha256": doc["real_npz_sha256"],
            "bank_sha256": doc["bank_sha256"],
            "metrics_sha256": doc["metrics_sha256"],
            "p_pred": doc["p_pred"],
            "p_real": doc["p_real"],
        }
        if fold in fold_refs:
            if fold_refs[fold] != ref:
                raise EvalRefusedError(f"fold {fold} {fam}: inconsistent real/bank/metrics reference across families")
        else:
            fold_refs[fold] = ref
        if fam in family_data and str(fold) in family_data[fam]:
            raise EvalRefusedError(f"duplicate result for {fam} fold {fold}")
        with np.load(str(p_npz)) as z:
            pred_p = np.asarray(z["pred_phikon"], dtype=np.float32)
            pred_i = np.asarray(z["pred_inception"], dtype=np.float32)
            p_pred_arr = [int(x) for x in z["p_pred"]]
        with np.load(str(r_npz)) as z:
            real_p = np.asarray(z["real_phikon"], dtype=np.float32)
            real_i = np.asarray(z["real_inception"], dtype=np.float32)
            p_real_arr = [int(x) for x in z["p_real"]]
        if p_pred_arr != doc["p_pred"] or p_real_arr != doc["p_real"]:
            raise EvalRefusedError(f"patient IDs in npz do not match json in {jp.name}")
        if (
            len(pred_p) != len(p_pred_arr)
            or len(pred_i) != len(p_pred_arr)
            or len(real_p) != len(p_real_arr)
            or len(real_i) != len(p_real_arr)
        ):
            raise EvalRefusedError(f"feature row counts do not match patient IDs in {jp.name}")
        if fam != BASELINE_KEY and doc.get("train_env") is None:
            raise EvalRefusedError(f"{fam} fold {fold}: missing train_env metadata")
        family_data.setdefault(fam, {})[str(fold)] = {
            "pred_phikon": pred_p,
            "pred_inception": pred_i,
            "real_phikon": real_p,
            "real_inception": real_i,
            "p_pred": p_pred_arr,
            "p_real": p_real_arr,
            "pred_records": doc["pred_records"],
            "real_records": r_meta["records"],
            "stab_per_crop": doc.get("stab_per_crop"),
            "train_env": doc.get("train_env"),
            "data_sha256": doc.get("data_sha256"),
        }
    return family_data


def _fmt_jk(obj, digits=5):
    if not isinstance(obj, dict) or not is_finite_number(obj.get("value")):
        return "-"
    if is_finite_number(obj.get("ci_low")) and is_finite_number(obj.get("ci_high")):
        return f"{obj['value']:.{digits}f} [{obj['ci_low']:.{digits}f}, {obj['ci_high']:.{digits}f}]"
    return f"{obj['value']:.{digits}f}"


def _fmt_ms(obj, digits=5):
    if not isinstance(obj, dict) or not is_finite_number(obj.get("mean")):
        return "-"
    if is_finite_number(obj.get("sd")):
        return f"{obj['mean']:.{digits}f} +/- {obj['sd']:.{digits}f}"
    return f"{obj['mean']:.{digits}f}"


def _fmt_num(obj, digits=5):
    v = _scalar(obj)
    return f"{v:.{digits}f}" if v is not None else "-"


def render_markdown(report):
    lines = ["# 5-Fold Cross-Validation Evaluation Summary", ""]
    lines.append("Pooled out-of-fold features originate from 5 fold-specific generators; always read pooled values alongside per-fold values and fold mean +/- SD.")
    lines.append("")
    for cohort_key, label in (("all_43", "All 43 Patients"), ("outside_legacy_32", "32 Patients Outside Legacy Val/Test")):
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| Family | Folds | Metric | Pooled [95% CI] | Mean +/- SD (fold) | F0 | F1 | F2 | F3 | F4 |")
        lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for fam in report["families_present"]:
            h = report["families"][fam]
            t = h[cohort_key]
            f_txt = ",".join(str(x) for x in h["folds_present"])
            metrics = (
                ("KID_bal Phikon (all)", lambda x: x["kid_phikon"]["bal_all"], "kid_phikon.bal_all", 5),
                ("KID_bal Phikon (both)", lambda x: x["kid_phikon"]["bal_both"], "kid_phikon.bal_both", 5),
                ("KID pooled Phikon", lambda x: x["kid_phikon"]["pooled"], "kid_phikon.pooled", 5),
                ("KID_bal Inception (all)", lambda x: x["kid_inception"]["bal_all"], "kid_inception.bal_all", 5),
                ("KID_bal Inception (both)", lambda x: x["kid_inception"]["bal_both"], "kid_inception.bal_both", 5),
                ("KID pooled Inception", lambda x: x["kid_inception"]["pooled"], "kid_inception.pooled", 5),
                ("Sharpness (all)", lambda x: x["sharpness_tissue"]["bal_all"], "sharpness_tissue.bal_all", 3),
                ("Sharpness (both)", lambda x: x["sharpness_tissue"]["bal_both"], "sharpness_tissue.bal_both", 3),
                ("Sharpness (pooled)", lambda x: x["sharpness_tissue"]["pooled"], "sharpness_tissue.pooled", 3),
                ("Glass err (all)", lambda x: x["glass_err"]["bal_all"], "glass_err.bal_all", 4),
                ("Glass err (both)", lambda x: x["glass_err"]["bal_both"], "glass_err.bal_both", 4),
                ("Glass err (pooled)", lambda x: x["glass_err"]["pooled"], "glass_err.pooled", 4),
                ("H/E rel err (all)", lambda x: x["he_ratio_rel_err"]["bal_all"], "he_ratio_rel_err.bal_all", 4),
                ("H/E rel err (both)", lambda x: x["he_ratio_rel_err"]["bal_both"], "he_ratio_rel_err.bal_both", 4),
                ("H/E rel err (pooled)", lambda x: x["he_ratio_rel_err"]["pooled"], "he_ratio_rel_err.pooled", 4),
            )
            for m_label, getter, ms_key, digits in metrics:
                fs = [_fmt_num(getter(t["per_fold"][str(f)]), digits) if str(f) in t["per_fold"] else "-" for f in range(NUM_FOLDS)]
                val_obj = getter(t["pooled"])
                pooled_txt = _fmt_jk(val_obj, digits) if isinstance(val_obj, dict) else _fmt_num(val_obj, digits)
                lines.append(
                    f"| {fam} | {f_txt} | {m_label} | {pooled_txt} | {_fmt_ms(t['mean_sd_fold'][ms_key], digits)} | "
                    + " | ".join(fs) + " |"
                )
            if t["pooled"]["stability"] is not None:
                for k in STABILITY_KEYS:
                    fs = [
                        _fmt_num(t["per_fold"][str(f)]["stability"][k]["bal"], 4) if str(f) in t["per_fold"] else "-"
                        for f in range(NUM_FOLDS)
                    ]
                    lines.append(
                        f"| {fam} | {f_txt} | {k} (bal) | {_fmt_jk(t['pooled']['stability'][k]['bal'], 4)} "
                        f"| {_fmt_ms(t['mean_sd_fold'][f'stability.{k}.bal'], 4)} | " + " | ".join(fs) + " |"
                    )
        lines.append("")
        if report["pairwise_diffs"]:
            lines.append(f"### Pairwise Jackknife Differences ({label})")
            lines.append("")
            lines.append("| Comparison | Metric | Pooled [95% CI] | Mean +/- SD (fold) | F0 | F1 | F2 | F3 | F4 |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for pair_name, pair_doc in report["pairwise_diffs"].items():
                t = pair_doc[cohort_key]
                for m_label, getter, ms_key in (
                    ("KID_bal Phikon (all)", lambda x: x["kid_phikon"]["bal_all"], "kid_phikon.bal_all"),
                    ("KID_bal Phikon (both)", lambda x: x["kid_phikon"]["bal_both"], "kid_phikon.bal_both"),
                    ("KID pooled Phikon", lambda x: x["kid_phikon"]["pooled"], "kid_phikon.pooled"),
                    ("KID_bal Inception (all)", lambda x: x["kid_inception"]["bal_all"], "kid_inception.bal_all"),
                    ("KID_bal Inception (both)", lambda x: x["kid_inception"]["bal_both"], "kid_inception.bal_both"),
                    ("KID pooled Inception", lambda x: x["kid_inception"]["pooled"], "kid_inception.pooled"),
                ):
                    fs = [_fmt_num(getter(t["per_fold"][str(f)]), 5) if str(f) in t["per_fold"] else "-" for f in range(NUM_FOLDS)]
                    lines.append(
                        f"| {pair_name} | {m_label} | {_fmt_jk(getter(t['pooled']), 5)} | {_fmt_ms(t['mean_sd_fold'][ms_key], 5)} | "
                        + " | ".join(fs) + " |"
                    )
            lines.append("")
    return "\n".join(lines) + "\n"


def write_comparison(results_dir, folds_path, out_dir):
    from eval_pkg.io_utils import load_fold_info

    fold_info = load_fold_info(folds_path)
    family_data = load_test_results(results_dir, fold_info)
    report = aggregate_results(family_data, fold_info)
    out_p = Path(out_dir)
    write_json(out_p / "comparison.json", report)
    write_bytes_atomic(out_p / "comparison.md", render_markdown(report).encode("utf-8"))
    return report, out_p / "comparison.json", out_p / "comparison.md"


def package_eval_results(source_dir, archive_path):
    src = Path(source_dir).resolve()
    if not src.is_dir():
        raise EvalRefusedError(f"results directory not found for bundling: {src}")
    allowed_suffixes = {".json", ".md", ".npz"}
    candidates = []
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        suf = p.suffix.lower()
        if suf in IMAGE_EXTENSIONS or suf in WEIGHT_EXTENSIONS:
            continue
        if suf not in allowed_suffixes:
            continue
        if p.name.endswith(".lock"):
            continue
        rel = p.relative_to(src).as_posix()
        candidates.append((p, rel))
    if not candidates:
        raise EvalRefusedError(f"no evaluation metric files found to bundle in {src}")
    arc = Path(archive_path)
    arc.parent.mkdir(parents=True, exist_ok=True)
    tmp = arc.with_name(f"{arc.name}.part")
    try:
        with tarfile.open(tmp, "w:gz") as tf:
            for p, rel in candidates:
                tf.add(str(p), arcname=rel, recursive=False)
        tmp.replace(arc)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    sidecar = write_sha256_sidecar(arc)
    return arc, sidecar, len(candidates)
