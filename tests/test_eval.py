import ast
import contextlib
import functools
import io
import json
import math
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import tokenize
import unittest
from unittest import mock

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_pkg import comparison as CP
from eval_pkg import constants as K
from eval_pkg import detector_audit as DA
from eval_pkg import detector_score as DS
from eval_pkg import detector_train as DT
from eval_pkg import generators as GEN
from eval_pkg import integrity as INT
from eval_pkg import io_utils as IO
from eval_pkg import match_critic as MC
from eval_pkg import metrics as MT
from eval_pkg import photometry as PH
from eval_pkg import scoring as SC
from eval_pkg import selection as SL
from eval_pkg import stats as S

SCORE3_DIR = REPO_ROOT.parent.parent / "score3" / "out3"
SIBLING_ROOT = REPO_ROOT.parent
VN_RE = re.compile(r"[\u00C0-\u024F\u1EA0-\u1EF9]")
FORBIDDEN_IMPORTS = {"cv2", "scipy", "transformers"}
FORBIDDEN_TOKENS = tuple(
    bytes.fromhex(h).decode("ascii")
    for h in ("616d6932303237", "696364616d32303237", "696364616d2d32303237", "2f686f6d652f", "2f75736572732f")
)


def _naive_poly(a, b):
    d = float(len(a))
    s = 0.0
    for i in range(len(a)):
        s += float(a[i]) * float(b[i])
    return (s / d + 1.0) ** 3


def _naive_kid_bal(ft, fh, bt, bh, subset):
    pt = sorted({p for p in bt if p in subset})
    ph = sorted({p for p in bh if p in subset})
    by_t = {p: [ft[i] for i, x in enumerate(bt) if x == p] for p in pt}
    by_h = {p: [fh[i] for i, x in enumerate(bh) if x == p] for p in ph}
    sa = 0.0
    for p in pt:
        for q in pt:
            xs, ys = by_t[p], by_t[q]
            if p == q:
                tot = sum(_naive_poly(xs[i], ys[j]) for i in range(len(xs)) for j in range(len(ys)) if i != j)
                sa += tot / float(len(xs) * (len(xs) - 1))
            else:
                tot = sum(_naive_poly(xs[i], ys[j]) for i in range(len(xs)) for j in range(len(ys)))
                sa += tot / float(len(xs) * len(ys))
    sb = 0.0
    for p in ph:
        for q in ph:
            xs, ys = by_h[p], by_h[q]
            if p == q:
                tot = sum(_naive_poly(xs[i], ys[j]) for i in range(len(xs)) for j in range(len(ys)) if i != j)
                sb += tot / float(len(xs) * (len(xs) - 1))
            else:
                tot = sum(_naive_poly(xs[i], ys[j]) for i in range(len(xs)) for j in range(len(ys)))
                sb += tot / float(len(xs) * len(ys))
    sc = 0.0
    for p in pt:
        for q in ph:
            xs, ys = by_t[p], by_h[q]
            tot = sum(_naive_poly(xs[i], ys[j]) for i in range(len(xs)) for j in range(len(ys)))
            sc += tot / float(len(xs) * len(ys))
    return sa / float(len(pt) ** 2) + sb / float(len(ph) ** 2) - 2.0 * sc / float(len(pt) * len(ph))


def _naive_kid_pooled(ft, fh, bt, bh, subset):
    xs = [ft[i] for i, p in enumerate(bt) if p in subset]
    ys = [fh[i] for i, p in enumerate(bh) if p in subset]
    tx = sum(_naive_poly(xs[i], xs[j]) for i in range(len(xs)) for j in range(len(xs)) if i != j)
    ty = sum(_naive_poly(ys[i], ys[j]) for i in range(len(ys)) for j in range(len(ys)) if i != j)
    txy = sum(_naive_poly(xs[i], ys[j]) for i in range(len(xs)) for j in range(len(ys)))
    return tx / float(len(xs) * (len(xs) - 1)) + ty / float(len(ys) * (len(ys) - 1)) - 2.0 * txy / float(len(xs) * len(ys))


def _fake_records(rng, pids):
    out = []
    for _ in pids:
        out.append(
            {
                "lap_tis": float(rng.uniform(20.0, 200.0)),
                "tissue_px": 5000,
                "glass_luma": float(rng.uniform(0.8, 0.95)),
                "glass_px": int(rng.choice([500, 2000])),
                "he_ratio": float(rng.uniform(0.15, 0.4)),
            }
        )
    return out


def _fake_stab(rng, n):
    return {k: [float(rng.uniform(0.6, 0.99)) for _ in range(n)] for k in K.STABILITY_KEYS}


def _env_dict(dev="mps", name="M3 Ultra", prec="float32", torch_v="2.14.1"):
    return {"device_type": dev, "device_name": name, "precision": prec, "torch_version": torch_v}


def _make_manifest(pkg, fam, fold, data_sha, code_sha, proto, train_env):
    return {
        "package_name": pkg,
        "model_family": fam,
        "fold": int(fold),
        "seed": K.SEED + int(fold),
        "precision": train_env["precision"],
        "protocol_settings": proto,
        "data_sha256": data_sha,
        "code_sha256": code_sha,
        "environment": {
            "device": train_env["device_type"],
            "gpu_name": train_env["device_name"],
            "chip": "x86_64" if train_env["device_type"] == "cuda" else train_env["device_name"],
            "packages": {"torch": train_env["torch_version"]},
        },
    }


def _write_synthetic_fold_bank(data_dir, fold, folds_data, crop=32):
    fdir = Path(data_dir) / f"fold_{fold}"
    full_dir = fdir / "10X_full"
    test_dir = fdir / "10X_test"
    full_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(100 + fold)
    f_entry = folds_data["folds"][fold]

    trainval_files = {}
    for split in ("train", "val"):
        pids = list(f_entry[split][:2])
        for dom in ("tho", "he"):
            imgs = rng.integers(0, 256, size=(len(pids) * 2, crop, crop, 3), dtype=np.uint8)
            np.save(str(full_dir / f"{split}_{dom}.npy"), imgs)
            recs = [
                {
                    "patient_id": int(pids[i // 2]),
                    "image_md5": f"{fold}{split[0]}{dom[0]}{i:029d}"[:32],
                    "crop_sha256": f"{fold}{split[0]}{dom[0]}{i:061d}"[:64],
                    "y0": 0,
                    "x0": 0,
                    "was_2688": 0,
                }
                for i in range(len(imgs))
            ]
            IO.write_json(full_dir / f"{split}_{dom}_records.json", recs)
            trainval_files[f"10X_full/{split}_{dom}.npy"] = IO.sha256_file(full_dir / f"{split}_{dom}.npy")
            trainval_files[f"10X_full/{split}_{dom}_records.json"] = IO.sha256_file(full_dir / f"{split}_{dom}_records.json")
        IO.write_json(full_dir / f"{split}_meta.json", {"fold": fold, "split": split})
        trainval_files[f"10X_full/{split}_meta.json"] = IO.sha256_file(full_dir / f"{split}_meta.json")
    IO.write_json(fdir / f"fold_{fold}_ready.json", {"fold": fold, "files": trainval_files})

    test_files = {}
    test_pids = list(f_entry["test"][:2])
    dom_ids = {}
    for dom in ("tho", "he"):
        imgs = rng.integers(0, 256, size=(len(test_pids) * 2, crop, crop, 3), dtype=np.uint8)
        np.save(str(test_dir / f"test_{dom}.npy"), imgs)
        recs = [
            {
                "patient_id": int(test_pids[i // 2]),
                "image_md5": f"{fold}x{dom[0]}{i:029d}"[:32],
                "crop_sha256": f"{fold}x{dom[0]}{i:061d}"[:64],
                "y0": 0,
                "x0": 0,
                "was_2688": 0,
            }
            for i in range(len(imgs))
        ]
        IO.write_json(test_dir / f"test_{dom}_records.json", recs)
        dom_ids[dom] = [r["patient_id"] for r in recs]
        test_files[f"10X_test/test_{dom}.npy"] = IO.sha256_file(test_dir / f"test_{dom}.npy")
        test_files[f"10X_test/test_{dom}_records.json"] = IO.sha256_file(test_dir / f"test_{dom}_records.json")
    IO.write_json(test_dir / "test_meta.json", {"fold": fold, "split": "test"})
    IO.write_json(test_dir / "test_patient_ids.json", dom_ids)
    np.save(str(test_dir / "test_he_is_native.npy"), np.ones((len(dom_ids["he"]),), dtype=np.uint8))
    for rel in ("10X_test/test_meta.json", "10X_test/test_patient_ids.json", "10X_test/test_he_is_native.npy"):
        test_files[rel] = IO.sha256_file(fdir / rel)
    IO.write_json(fdir / f"fold_{fold}_test_ready.json", {"fold": fold, "files": test_files})
    return fdir


def _build_bundle_archive(arc_path, pkg, fam, fold, data_sha, code_sha, train_env):
    files_data = {}
    proto = {"fold": fold, "seed": K.SEED + fold, "crop": 384, "total_steps": 10}
    manifest = _make_manifest(pkg, fam, fold, data_sha, code_sha, proto, train_env)
    done = {
        "package_name": pkg,
        "model_family": fam,
        "fold": fold,
        "seed": K.SEED + fold,
        "data_sha256": data_sha,
        "code_sha256": code_sha,
        "final_step": 10,
        "total_steps": 10,
    }
    files_data[f"fold_{fold}/run_manifest.json"] = (json.dumps(manifest) + "\n").encode("utf-8")
    files_data[f"fold_{fold}/TRAIN_DONE.json"] = (json.dumps(done) + "\n").encode("utf-8")
    if pkg == "vhe-proposed":
        files_data[f"fold_{fold}/step2_start/gen_005000.pt"] = b"ckpt_stage1_unique"
        files_data[f"fold_{fold}/step3_cons/gen_002000.pt"] = b"ckpt_full_unique"
    else:
        for step in K.MATCHED_STEPS:
            for kind in K.CKPT_KINDS:
                files_data[f"fold_{fold}/gen_{step:06d}_{kind}.pt"] = f"{pkg}_{step}_{kind}".encode("utf-8")

    import hashlib

    records = []
    sha_lines = []
    for rel, raw in sorted(files_data.items()):
        dig = hashlib.sha256(raw).hexdigest()
        records.append({"path": rel, "size_bytes": len(raw), "sha256": dig})
        sha_lines.append(f"{dig}  {rel}")
    bundle_manifest = {
        "package_name": pkg,
        "model_family": fam,
        "fold": fold,
        "file_count": len(records),
        "files": records,
    }
    arc = Path(arc_path)
    arc.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arc, "w:gz") as tf:
        for rel, raw in sorted(files_data.items()):
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(raw))
        for name, raw in (
            ("SHA256SUMS.txt", ("\n".join(sha_lines) + "\n").encode("utf-8")),
            ("bundle_manifest.json", (json.dumps(bundle_manifest) + "\n").encode("utf-8")),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(raw))
    IO.write_sha256_sidecar(arc)
    return arc


class TestEvalSuite(unittest.TestCase):
    def test_outside_legacy_valtest_ids_counts(self):
        info = IO.load_fold_info(REPO_ROOT / "folds_public.json")
        ids = set(K.OUTSIDE_LEGACY_VALTEST_IDS)
        self.assertEqual(len(ids), 32)
        self.assertEqual(len(info["all_patients"]), 43)
        self.assertEqual(len(info["has_tho"]), 41)
        self.assertEqual(len(info["has_he"]), 39)
        self.assertEqual(len(info["has_tho"] & info["has_he"]), 37)
        self.assertEqual(len(ids & info["has_tho"]), 30)
        self.assertEqual(len(ids & info["has_he"]), 28)
        self.assertEqual(len(ids & info["has_tho"] & info["has_he"]), 26)
        self.assertEqual(ids, info["outside_legacy"])

    def test_t_crit_table_and_fallback(self):
        self.assertEqual(set(K.T_CRIT_975_BY_N.keys()), set(range(2, 51)))
        self.assertAlmostEqual(S.t_crit_975(6), 2.5705818356363146, places=12)
        self.assertAlmostEqual(S.t_crit_975(32), 2.039513446396408, places=12)
        self.assertAlmostEqual(S.t_crit_975(43), 2.0180817028184443, places=12)
        self.assertAlmostEqual(S.t_crit_975(50), 2.0095752371292392, places=12)
        prev = S.t_crit_975(50)
        for c in (51, 60, 100, 500):
            cur = S.t_crit_975(c)
            self.assertLess(cur, prev)
            self.assertGreater(cur, 1.959963984540054)
            prev = cur

    def test_unbalanced_kid_and_jackknife_vs_naive(self):
        rng = np.random.default_rng(123)
        bt = [1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 4, 5, 5]
        bh = [2, 2, 2, 3, 3, 4, 4, 6, 6, 6]
        ft = rng.normal(size=(len(bt), 7))
        fh = rng.normal(size=(len(bh), 7))
        ft2 = rng.normal(size=(len(bt), 7))
        k1 = S.compute_blocks(ft, fh, bt, bh, row_chunk=3)
        k1_big = S.compute_blocks(ft, fh, bt, bh, row_chunk=100)
        k2 = S.compute_blocks(ft2, fh, bt, bh, row_chunk=4)
        self.assertLess(np.max(np.abs(k1["SA"] - k1_big["SA"])), 1e-12)
        self.assertLess(np.max(np.abs(k1["SB"] - k1_big["SB"])), 1e-12)
        self.assertLess(np.max(np.abs(k1["SC"] - k1_big["SC"])), 1e-12)
        tap_all = frozenset({1, 2, 3, 4, 5, 6})
        tap_both = frozenset({2, 3, 4})
        self.assertLess(abs(S.kid_balanced(k1, tap_all) - _naive_kid_bal(ft, fh, bt, bh, tap_all)), 1e-12)
        self.assertLess(abs(S.kid_balanced(k1, tap_both) - _naive_kid_bal(ft, fh, bt, bh, tap_both)), 1e-12)
        self.assertLess(abs(S.kid_pooled(k1, tap_all) - _naive_kid_pooled(ft, fh, bt, bh, tap_all)), 1e-12)
        j_all = S.jackknife(lambda s: S.kid_balanced(k1, s), tap_all)
        lopo = np.asarray([_naive_kid_bal(ft, fh, bt, bh, tap_all - {u}) for u in sorted(tap_all)], dtype=np.float64)
        naive_se = math.sqrt((5.0 / 6.0) * float(((lopo - lopo.mean()) ** 2).sum()))
        self.assertLess(abs(j_all["se_jack"] - naive_se), 1e-12)
        jd = S.jackknife(lambda s: S.kid_balanced(k1, s) - S.kid_balanced(k2, s), tap_all)
        naive_diff = _naive_kid_bal(ft, fh, bt, bh, tap_all) - _naive_kid_bal(ft2, fh, bt, bh, tap_all)
        self.assertLess(abs(jd["value"] - naive_diff), 1e-12)
        floor = S.real_he_floor(k1, frozenset({2, 3, 4, 6}))
        self.assertEqual(floor["method"], "exact")
        self.assertEqual(floor["n_splits"], 3)

    def test_historical_6patient_regression(self):
        sc_path = SCORE3_DIR / "scores_cham3.json"
        th_path = SCORE3_DIR / "tong_hop.json"
        if not (sc_path.is_file() and th_path.is_file()):
            self.skipTest("historical 6-patient benchmark JSONs not present")
        sc = IO.read_json(sc_path)
        th = IO.read_json(th_path)
        tap6 = frozenset(range(1, 7))
        t6 = 2.571
        rows = {("unstained", 2026): sc["unstained"]}
        for row in sc["models"].values():
            rows[(row["family"], int(row["seed"]))] = row

        for net in ("phikon", "inception"):
            kb = S.blocks_from_means(sc["unstained"][f"blocks_{net}"])
            floor = S.real_he_floor(kb, tap6)
            ref = th["real_he_floor"][net]
            self.assertEqual(floor["n_splits"], ref["n_splits"])
            for mk in ("median", "mean", "min", "max"):
                self.assertLess(abs(float(floor[mk]) - float(ref[mk])), 1e-12)

        for fam, fdata in th["families"].items():
            per_seed = {}
            for s in fdata["present_seeds"]:
                row = rows[(fam, int(s))]
                iv = fdata["patient_intervals"][str(s)]
                pm = fdata["per_seed"][str(s)]
                for net in ("phikon", "inception"):
                    kb = S.blocks_from_means(row[f"blocks_{net}"])
                    jb = S.jackknife(lambda tap, kb=kb: S.kid_balanced(kb, tap), tap6, t=t6)
                    rb = iv[f"{net}_bal"]
                    self.assertLess(abs(jb["value"] - rb["kid_bal"]), 1e-12)
                    self.assertLess(abs(jb["se_jack"] - rb["se_jack"]), 1e-12)
                    self.assertLess(abs(jb["ci_low"] - rb["ci_low"]), 1e-12)
                    self.assertLess(abs(jb["ci_high"] - rb["ci_high"]), 1e-12)
                    pooled = S.kid_pooled(kb, tap6)
                    self.assertLess(abs(pooled - pm[f"kid_{net}_pooled"]), 1e-12)
                    per_seed.setdefault(f"kid_{net}_bal", []).append(jb["value"])
                    per_seed.setdefault(f"kid_{net}_pooled", []).append(pooled)
                pp = row["metrics_balanced"]["per_patient"]
                bal_ref = row["metrics_balanced"]["balanced"]
                sm_p = {int(k.removeprefix("BN")): float(v) for k, v in pp["sharpness_tissue"]["pred_median"].items()}
                sm_r = {int(k.removeprefix("BN")): float(v) for k, v in pp["sharpness_tissue"]["real_median"].items()}
                gm_p = {int(k.removeprefix("BN")): float(v) for k, v in pp["glass_luma"]["pred_median"].items()}
                gm_r = {int(k.removeprefix("BN")): float(v) for k, v in pp["glass_luma"]["real_median"].items()}
                hm_p = {int(k.removeprefix("BN")): float(v) for k, v in pp["he_ratio"]["pred_median"].items()}
                hm_r = {int(k.removeprefix("BN")): float(v) for k, v in pp["he_ratio"]["real_median"].items()}
                sh_b = S.sharpness_ratio(sm_p, sm_r, tap6, True)
                gl_b = S.abs_diff(gm_p, gm_r, tap6, True)
                hp_b, hr_b = S.paired_means(hm_p, hm_r, tap6, True)
                hl_b = S.rel_diff(hm_p, hm_r, tap6, True)
                self.assertLess(abs(sh_b - pm["sharpness_bal"]), 1e-12)
                self.assertLess(abs(gl_b - pm["glass_err_bal"]), 1e-12)
                self.assertLess(abs(hp_b - bal_ref["he_ratio_pred"]), 1e-12)
                self.assertLess(abs(hr_b - bal_ref["he_ratio_real"]), 1e-12)
                self.assertLess(abs(hl_b - pm["he_rel_err_bal"]), 1e-12)
                per_seed.setdefault("sharpness_bal", []).append(sh_b)
                per_seed.setdefault("glass_err_bal", []).append(gl_b)
                per_seed.setdefault("he_rel_err_bal", []).append(hl_b)
                st_pp = pp.get("stability") or {}
                for sk in K.STABILITY_DIFF_KEYS:
                    sv = st_pp.get(sk) or {}
                    if sv:
                        sm = {int(k.removeprefix("BN")): float(v) for k, v in sv.items()}
                        got_st = S.patient_mean(sm, tap6)
                        self.assertLess(abs(got_st - pm[f"{sk}_bal"]), 1e-12)
                        per_seed.setdefault(f"{sk}_bal", []).append(got_st)
            for mk, vals in per_seed.items():
                ts = S.mean_sd(vals)
                rm = fdata["metrics"][mk]
                self.assertLess(abs(ts["mean"] - rm["mean"]), 1e-12)
                if rm["sd"] is not None:
                    self.assertLess(abs(ts["sd"] - rm["sd"]), 1e-12)

        for pair_key, by_seed in th["paired_diff_jackknife"].items():
            fa, fb = pair_key.split("_minus_")
            for s_str, item in by_seed.items():
                s = int(s_str)
                for net in ("phikon", "inception"):
                    ka = S.blocks_from_means(rows[(fa, s)][f"blocks_{net}"])
                    kb = S.blocks_from_means(rows[(fb, s)][f"blocks_{net}"])
                    jd = S.jackknife(lambda tap, ka=ka, kb=kb: S.kid_balanced(ka, tap) - S.kid_balanced(kb, tap), tap6, t=t6)
                    rd = item[net]
                    self.assertLess(abs(jd["value"] - rd["diff"]), 1e-12)
                    self.assertLess(abs(jd["se_jack"] - rd["se_jack"]), 1e-12)
                    self.assertLess(abs(jd["ci_low"] - rd["ci_low"]), 1e-12)
                    self.assertLess(abs(jd["ci_high"] - rd["ci_high"]), 1e-12)

    def test_generator_parity_against_siblings(self):
        required = [SIBLING_ROOT / pkg / "model_pkg" for pkg in K.PACKAGES]
        if not all(p.is_dir() for p in required):
            self.skipTest("sibling training repos not present")

        def _clear_model_pkg():
            for mod in list(sys.modules.keys()):
                if mod == "model_pkg" or mod.startswith("model_pkg."):
                    del sys.modules[mod]

        torch.manual_seed(7)
        x = torch.randn(1, 3, 128, 128, dtype=torch.float32)

        cases = (
            ("proposed", SIBLING_ROOT / "vhe-proposed", lambda: __import__("model_pkg.networks", fromlist=["ResnetGenerator"]).ResnetGenerator(ngf=64, n_blocks=9), True),
            ("cut", SIBLING_ROOT / "vhe-cut", lambda: __import__("model_pkg.third_party.cut.networks", fromlist=["ResnetGenerator"]).ResnetGenerator(3, 3, 64, 9), False),
            ("gcgan", SIBLING_ROOT / "vhe-gcgan", lambda: __import__("model_pkg.third_party.cut.networks", fromlist=["ResnetGenerator"]).ResnetGenerator(3, 3, 64, norm_layer=functools.partial(torch.nn.InstanceNorm2d, affine=False, track_running_stats=False), use_dropout=False, n_blocks=9, no_antialias=False, no_antialias_up=False), False),
            ("cyclegan", SIBLING_ROOT / "vhe-cyclegan", lambda: __import__("model_pkg.third_party.cyclegan.networks", fromlist=["define_G"]).define_G(3, 3, 64, "resnet_9blocks", norm="instance", use_dropout=False), False),
        )
        with tempfile.TemporaryDirectory() as td:
            for arch, repo_path, factory, wrap_ema in cases:
                _clear_model_pkg()
                sys.path.insert(0, str(repo_path))
                try:
                    ref = factory().eval()
                finally:
                    sys.path.remove(str(repo_path))
                ckpt_p = Path(td) / f"{arch}.pt"
                payload = {"G_ema": ref.state_dict()} if wrap_ema else ref.state_dict()
                torch.save(payload, str(ckpt_p))
                ours = GEN.load_generator(arch, ckpt_p, torch.device("cpu"))
                with torch.no_grad():
                    diff = float((ref(x) - ours(x)).abs().max().item())
                self.assertEqual(diff, 0.0, f"parity mismatch for {arch}: {diff}")
            nan_state = GEN.build_generator("cut").state_dict()
            first_key = next(k for k, v in nan_state.items() if v.is_floating_point())
            nan_state[first_key] = nan_state[first_key].clone()
            nan_state[first_key].fill_(float("nan"))
            bad_p = Path(td) / "nan.pt"
            torch.save(nan_state, str(bad_p))
            with self.assertRaises(K.EvalRefusedError):
                GEN.load_generator("cut", bad_p, torch.device("cpu"))

    def test_sibling_manifest_families_and_defaults(self):
        required = [SIBLING_ROOT / pkg / "model_pkg" / "adapter.py" for pkg in K.PACKAGES]
        if not all(p.is_file() for p in required):
            self.skipTest("sibling training repos not present")
        for fam, info in K.MODEL_FAMILIES.items():
            repo_path = SIBLING_ROOT / info["package"]
            for mod in list(sys.modules.keys()):
                if mod == "model_pkg" or mod.startswith("model_pkg.") or mod == "shared" or mod.startswith("shared."):
                    del sys.modules[mod]
            sys.path.insert(0, str(repo_path))
            try:
                adapter = __import__("model_pkg.adapter", fromlist=["get_model_spec"])
                spec = adapter.get_model_spec()
            finally:
                sys.path.remove(str(repo_path))
            self.assertEqual(info["manifest_family"], spec["model_family"], f"manifest_family mismatch for {fam}")
            self.assertEqual(info["package"], spec["package_name"], f"package_name mismatch for {fam}")
        try:
            resolved = INT.resolve_run_dir("vhe-cut", 0, repos_dir=None, bundles_dir=None)
            self.assertEqual(resolved.parts[-3:], ("vhe-cut", "runs", "fold_0"))
        except K.EvalRefusedError as exc:
            self.assertIn("missing run directory", str(exc))
            self.assertNotIn("either --repos-dir", str(exc))

    def test_photometry_and_stability_pure_numpy(self):
        rng = np.random.default_rng(11)
        imgs = [rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8) for _ in range(4)]
        imgs[0][:40, :40] = 240
        imgs[0][40:, 40:] = np.array([120, 60, 140], dtype=np.uint8)
        recs = PH.per_crop_photometry_and_he(imgs, device=torch.device("cpu"), bs=2)
        self.assertEqual(len(recs), 4)
        for r in recs:
            self.assertIn("lap_tis", r)
            self.assertIn("glass_luma", r)
            self.assertIn("he_ratio", r)
            self.assertTrue(math.isfinite(float(r["he_ratio"])))
        summary = PH.compute_photometry_summary(imgs, device=torch.device("cpu"), bs=2)
        self.assertEqual(summary["n_crops"], 4)
        g = GEN.build_generator("cut").eval()
        stab, per_crop = MT.compute_stability(g, imgs, device=torch.device("cpu"), bs=2, border=4)
        self.assertEqual(set(stab["summary"].keys()), set(K.STABILITY_KEYS))
        self.assertEqual(set(per_crop.keys()), set(K.STABILITY_KEYS))
        for k in K.STABILITY_KEYS:
            self.assertEqual(len(per_crop[k]), 4)
        stab2, _ = MT.compute_stability(g, imgs, device=torch.device("cpu"), bs=2, border=4)
        self.assertEqual(stab["summary"], stab2["summary"])

    def test_val_selection_tie_breaks(self):
        cands = []
        for step in K.MATCHED_STEPS:
            for kind in K.CKPT_KINDS:
                cands.append({"step": step, "kind": kind, "kid_val_phikon": 0.05, "checkpoint_sha256": f"{step}{kind}"})
        best, ranked = SL.select_from_candidates(cands, "cut_matched")
        self.assertEqual((best["step"], best["kind"]), (41000, "ema"))
        self.assertEqual(len(ranked), 8)
        for item in cands:
            if (item["step"], item["kind"]) == (20500, "raw"):
                item["kid_val_phikon"] = 0.01
        best2, _ = SL.select_from_candidates(cands, "cut_matched")
        self.assertEqual((best2["step"], best2["kind"]), (20500, "raw"))
        with self.assertRaises(K.EvalRefusedError):
            SL.select_from_candidates(cands[:-1], "cut_matched")

    def test_integrity_leak_and_bundle_staging(self):
        folds_path = REPO_ROOT / "folds_public.json"
        folds_data = IO.read_json(folds_path)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "vhe-data"
            fdir = _write_synthetic_fold_bank(data_dir, 0, folds_data, crop=32)
            cert = INT.verify_fold_data(data_dir, 0, folds_path, expected_crop=32)
            self.assertTrue(cert["valid"])

            rec_path = fdir / "10X_test/test_tho_records.json"
            orig_recs = IO.read_json(rec_path)
            tr_recs = IO.read_json(fdir / "10X_full/train_tho_records.json")
            bad_recs = [dict(r) for r in orig_recs]
            bad_recs[0]["image_md5"] = tr_recs[0]["image_md5"]
            IO.write_json(rec_path, bad_recs)
            with self.assertRaises(K.EvalRefusedError):
                INT.verify_fold_data(data_dir, 0, folds_path, expected_crop=32)
            IO.write_json(rec_path, orig_recs)

            bad_recs = [dict(r) for r in orig_recs]
            bad_recs[0]["patient_hash"] = "abcdef012345"
            IO.write_json(rec_path, bad_recs)
            with self.assertRaises(K.EvalRefusedError):
                INT.verify_fold_data(data_dir, 0, folds_path, expected_crop=32)
            IO.write_json(rec_path, orig_recs)

            env = _env_dict(dev="cuda", name="NVIDIA A100", prec="float32", torch_v="2.14.1")
            arc = _build_bundle_archive(root / "bundles/vhe-cut_fold0_results.tar.gz", "vhe-cut", K.MODEL_FAMILIES["cut_matched"]["manifest_family"], 0, cert["data_sha256"], "c" * 64, env)
            run_dir = INT.stage_bundle_archive(arc, root / "staged", expected_package="vhe-cut", expected_fold=0)
            prov = INT.verify_run_provenance(run_dir, "cut_matched", 0, expected_data_sha256=cert["data_sha256"])
            self.assertEqual(len(prov["checkpoints"]), 8)
            self.assertEqual(prov["train_env"]["device_type"], "cuda")

            tampered = dict(IO.read_json(run_dir / "run_manifest.json"))
            tampered["protocol_settings"] = dict(tampered["protocol_settings"], test_only=True)
            IO.write_json(run_dir / "run_manifest.json", tampered)
            with self.assertRaises(K.EvalRefusedError):
                INT.verify_run_provenance(run_dir, "cut_matched", 0)

    def test_end_to_end_4model_5fold_pipeline(self):
        folds_path = REPO_ROOT / "folds_public.json"
        info = IO.load_fold_info(folds_path)
        folds_data = info["raw"]
        rng = np.random.default_rng(2026)
        env = _env_dict(dev="mps", name="M3 Ultra", prec="float32", torch_v="2.14.1")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "vhe-data"
            bundles_dir = root / "bundles"
            out_dir = root / "eval_results"
            lock_path = out_dir / "test_scores" / "scored_once_eval.json"

            fold_certs = {}
            for f in range(K.NUM_FOLDS):
                _write_synthetic_fold_bank(data_dir, f, folds_data, crop=32)
                cert, cert_p = INT.write_or_load_leak_cert(data_dir, f, folds_path, out_dir / "leak_checks", expected_crop=32)
                fold_certs[f] = (cert, IO.sha256_file(cert_p))

            metrics_sha = IO.metrics_code_digest()
            sel_dir = out_dir / "selections"
            for f in range(K.NUM_FOLDS):
                cert, cert_sha = fold_certs[f]
                f_entry = folds_data["folds"][f]
                test_all = [int(x) for x in f_entry["test"]]
                p_pred = [pid for pid in test_all if pid in info["has_tho"] for _ in range(3)]
                p_real = [pid for pid in test_all if pid in info["has_he"] for _ in range(3)]
                tho = [rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8) for _ in p_pred]
                he = [rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8) for _ in p_real]
                real_p = rng.normal(size=(len(p_real), 8)).astype(np.float32)
                real_i = rng.normal(size=(len(p_real), 6)).astype(np.float32)
                real_recs = _fake_records(rng, p_real)
                real_photo = {"n_crops": len(he), "lap_var_median": 50.0, "tissue_lap_var_median": 60.0, "tissue_crop_count": len(he), "glass_luma_median": 0.9, "glass_crop_count": len(he)}

                for pkg in K.PACKAGES:
                    pkg_fam = next(v["manifest_family"] for v in K.MODEL_FAMILIES.values() if v["package"] == pkg)
                    _build_bundle_archive(bundles_dir / f"{pkg}_fold{f}_results.tar.gz", pkg, pkg_fam, f, cert["data_sha256"], "d" * 64, env)

                for fam in K.MODEL_FAMILIES:
                    run_dir = INT.resolve_run_dir(K.MODEL_FAMILIES[fam]["package"], f, bundles_dir=bundles_dir, stage_dir=out_dir / "staged")
                    prov = INT.verify_run_provenance(run_dir, fam, f, expected_data_sha256=cert["data_sha256"])
                    if fam in K.FIXED_FAMILIES:
                        sel, sel_p = SL.record_fixed_selection(f, fam, prov, cert, sel_dir)
                    else:
                        models_map = {}
                        for idx, c in enumerate(prov["checkpoints"]):
                            tag = f"{K.MODEL_FAMILIES[fam]['prefix']}_{c['step']:06d}_{c['kind']}"
                            models_map[tag] = {"checkpoint_sha256": c["sha256"], "kid_phikon_v2": {"kid": 0.05 - 0.002 * idx}}
                        vs_path = root / f"val_{f}_{fam}.json"
                        IO.write_json(vs_path, {"models": models_map, "val_bank_sha256": cert["val_bank_sha256"]})
                        sel, sel_p = SL.record_val_selection(f, fam, vs_path, prov, cert, sel_dir)

                    pred_p = rng.normal(size=(len(p_pred), 8)).astype(np.float32)
                    pred_i = rng.normal(size=(len(p_pred), 6)).astype(np.float32)
                    pred_recs = _fake_records(rng, p_pred)
                    pred_photo = {"n_crops": len(tho), "lap_var_median": 55.0, "tissue_lap_var_median": 62.0, "tissue_crop_count": len(tho), "glass_luma_median": 0.89, "glass_crop_count": len(tho)}
                    stab_per = _fake_stab(rng, len(tho))
                    stab_sum = {"n_crops": len(tho), "border": 4, "noise_sigma_u8": 4.0, "noise_seed": 0, "summary": {k: float(np.mean(v)) for k, v in stab_per.items()}, "stats": {}}

                    SC.score_test_once(
                        fold=f,
                        family=fam,
                        arch=sel["arch"],
                        checkpoint_sha256=sel["checkpoint_sha256"],
                        step=sel["step"],
                        kind=sel["kind"],
                        selection_rule=sel["rule"],
                        selection_sha256=IO.sha256_file(sel_p),
                        tho=tho,
                        he=he,
                        p_pred=p_pred,
                        p_real=p_real,
                        out_dir=out_dir / "test_scores" / f"fold_{f}",
                        lock_path=lock_path,
                        bank_sha256=cert["test_bank_sha256"],
                        metrics_sha256=metrics_sha,
                        infer_fn=lambda imgs: imgs,
                        phikon_fn=lambda imgs, rp=real_p, pp=pred_p: rp if imgs is he else pp,
                        inception_fn=lambda imgs, ri=real_i, pi=pred_i: ri if imgs is he else pi,
                        photo_fn=lambda imgs, use_glass, rph=real_photo, pph=pred_photo: rph if imgs is he else pph,
                        records_fn=lambda imgs, rr=real_recs, pr=pred_recs: rr if imgs is he else pr,
                        stab_fn=lambda imgs, bs, border, ss=stab_sum, sp=stab_per: (ss, sp),
                        kid_fn=lambda a, b, nb, sd: MT.kid_bootstrap_ci(a, b, n_boot=10, seed=sd),
                        train_env=sel["train_env"],
                        data_sha256=sel["data_sha256"],
                        score_device="cpu",
                        leak_cert_sha256=cert_sha,
                        n_boot=10,
                        seed=K.SEED,
                        stab_border=4,
                        stab_bs=2,
                        write_baseline=True,
                    )

                    if f == 0 and fam == "cut_matched":
                        with self.assertRaises(K.EvalRefusedError):
                            SC.score_test_once(
                                fold=f,
                                family=fam,
                                arch=sel["arch"],
                                checkpoint_sha256=sel["checkpoint_sha256"],
                                step=sel["step"],
                                kind=sel["kind"],
                                selection_rule=sel["rule"],
                                selection_sha256=IO.sha256_file(sel_p),
                                tho=tho,
                                he=he,
                                p_pred=p_pred,
                                p_real=p_real,
                                out_dir=out_dir / "test_scores" / f"fold_{f}",
                                lock_path=lock_path,
                                bank_sha256=cert["test_bank_sha256"],
                                metrics_sha256=metrics_sha,
                                infer_fn=lambda imgs: imgs,
                                phikon_fn=lambda imgs: real_p if imgs is he else pred_p,
                                inception_fn=lambda imgs: real_i if imgs is he else pred_i,
                                photo_fn=lambda imgs, use_glass: real_photo if imgs is he else pred_photo,
                                records_fn=lambda imgs: real_recs if imgs is he else pred_recs,
                                stab_fn=lambda imgs, bs, border: (stab_sum, stab_per),
                                kid_fn=lambda a, b, nb, sd: MT.kid_bootstrap_ci(a, b, n_boot=10, seed=sd),
                                train_env=sel["train_env"],
                                data_sha256=sel["data_sha256"],
                                score_device="cpu",
                                leak_cert_sha256=cert_sha,
                                n_boot=10,
                                seed=K.SEED,
                                stab_border=4,
                                stab_bs=2,
                                write_baseline=True,
                            )

            report, json_p, md_p = CP.write_comparison(out_dir / "test_scores", folds_path, out_dir / "comparison")
            self.assertTrue(report["all_families_complete"])
            self.assertTrue(json_p.is_file() and md_p.is_file())
            self.assertEqual(report["families"]["proposed_full"]["all_43"]["pooled"]["n_patients"], 43)
            self.assertEqual(report["families"]["proposed_full"]["all_43"]["pooled"]["n_patients_tho"], 41)
            self.assertEqual(report["families"]["proposed_full"]["all_43"]["pooled"]["n_patients_he"], 39)
            self.assertEqual(report["families"]["proposed_full"]["all_43"]["pooled"]["n_patients_both"], 37)
            self.assertEqual(report["families"]["proposed_full"]["outside_legacy_32"]["pooled"]["n_patients"], 32)
            self.assertEqual(report["families"]["proposed_full"]["outside_legacy_32"]["pooled"]["n_patients_tho"], 30)
            self.assertEqual(report["families"]["proposed_full"]["outside_legacy_32"]["pooled"]["n_patients_he"], 28)
            self.assertEqual(report["families"]["proposed_full"]["outside_legacy_32"]["pooled"]["n_patients_both"], 26)
            self.assertIn("proposed_full_minus_cut_matched", report["pairwise_diffs"])

            fdata = CP.load_test_results(out_dir / "test_scores", info)
            for key, bad_val in (
                ("device_name", "Other GPU"),
                ("precision", "float16"),
                ("torch_version", "2.13.0"),
            ):
                mut = {k: {fk: dict(fv, train_env=dict(fv["train_env"]) if fv["train_env"] else None) for fk, fv in fd.items()} for k, fd in fdata.items()}
                mut["cut_matched"]["0"]["train_env"][key] = bad_val
                with self.assertRaises(K.EvalRefusedError):
                    CP.aggregate_results(mut, info)
            mut_data = {k: {fk: dict(fv) for fk, fv in fd.items()} for k, fd in fdata.items()}
            mut_data["cut_matched"]["0"]["data_sha256"] = "0" * 64
            with self.assertRaises(K.EvalRefusedError):
                CP.aggregate_results(mut_data, info)

            (out_dir / "decoy.png").write_bytes(b"fake_image")
            (out_dir / "decoy.pt").write_bytes(b"fake_weight")
            arc, sidecar, count = CP.package_eval_results(out_dir, out_dir / "vhe_eval_results.tar.gz")
            self.assertGreater(count, 0)
            self.assertTrue(arc.is_file() and sidecar.is_file())
            with tarfile.open(arc, "r:gz") as tf:
                names = tf.getnames()
            self.assertFalse(any(n.endswith((".png", ".pt", ".npy", ".webp", ".webps")) for n in names))
            self.assertIn("comparison/comparison.json", names)

    def test_metrics_digest_excludes_audit_and_critic_modules(self):
        pkg_dir = REPO_ROOT / "eval_pkg"
        hashed = []
        orig_sha = IO.sha256_file

        def _spy_sha(path, *args, **kwargs):
            hashed.append(Path(path).name)
            return orig_sha(path, *args, **kwargs)

        with mock.patch.object(IO, "sha256_file", side_effect=_spy_sha):
            got = IO.metrics_code_digest()
        self.assertNotIn("detector_audit.py", hashed)
        self.assertNotIn("detector_train.py", hashed)
        self.assertNotIn("detector_score.py", hashed)
        self.assertNotIn("match_critic.py", hashed)
        self.assertEqual(
            set(hashed),
            {"constants.py", "generators.py", "extractors.py", "photometry.py", "stats.py", "metrics.py"},
        )
        expected = IO.sha256_json({name: orig_sha(pkg_dir / name) for name in hashed})
        self.assertEqual(got, expected)
        self.assertEqual(got, "9103c71c43786c41b31e1fa541156dc152ed6c9c406281e5965c516a1b2d5fa5")

    def test_match_critic_architecture_and_source_repr(self):
        critic = MC.MatchCritic().eval()
        self.assertEqual(MC.count_parameters(critic), 987841)
        src = torch.randn(1, 2, 384, 384, dtype=torch.float32)
        out = torch.randn(1, 3, 384, 384, dtype=torch.float32)
        with torch.no_grad():
            logits = critic(src, out)
        self.assertEqual(tuple(logits.shape), (1, 1, 48, 48))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(logits).all()))

        tho = torch.linspace(-1.0, 1.0, steps=2 * 3 * 64 * 64, dtype=torch.float32).view(2, 3, 64, 64)
        s_pos = MC.tho_source_repr(tho, sign=1.0)
        s_neg = MC.tho_source_repr(tho, sign=-1.0)
        s_vec = MC.tho_source_repr(tho, sign=torch.tensor([1.0, -1.0], dtype=torch.float32))
        self.assertEqual(tuple(s_pos.shape), (2, 2, 64, 64))
        self.assertEqual(s_pos.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(s_pos).all()))
        self.assertLess(float((s_pos + s_neg).abs().max().item()), 1e-6)
        self.assertLess(float((s_vec[0] - s_pos[0]).abs().max().item()), 1e-6)
        self.assertLess(float((s_vec[1] - s_neg[1]).abs().max().item()), 1e-6)
        blank_zero = MC.source_repr(torch.zeros((1, 1, 64, 64), dtype=torch.float32))
        self.assertEqual(float(blank_zero.abs().max().item()), 0.0)
        blank_mid = MC.source_repr(torch.full((1, 1, 64, 64), 0.5, dtype=torch.float32))
        self.assertLess(float(blank_mid.abs().max().item()), 1e-4)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "detector_fold0.pt"
            torch.save(
                {
                    "critic": {k: v.detach().cpu() for k, v in critic.state_dict().items()},
                    "step": 2000,
                    "stage": "detector",
                    "args": {"seed": K.SEED, "fold": 0},
                },
                str(ckpt),
            )
            loaded = MC.load_match_critic(ckpt, torch.device("cpu"))
            s_small = torch.randn(1, 2, 64, 64, dtype=torch.float32)
            o_small = torch.randn(1, 3, 64, 64, dtype=torch.float32)
            with torch.no_grad():
                diff = float((critic(s_small, o_small) - loaded(s_small, o_small)).abs().max().item())
            self.assertEqual(diff, 0.0)

            raw_ckpt = Path(td) / "raw_critic.pt"
            torch.save({k: v.detach().cpu() for k, v in critic.state_dict().items()}, str(raw_ckpt))
            loaded_raw = MC.load_match_critic(raw_ckpt, torch.device("cpu"))
            with torch.no_grad():
                diff_raw = float((critic(s_small, o_small) - loaded_raw(s_small, o_small)).abs().max().item())
            self.assertEqual(diff_raw, 0.0)

            for bad_stage in ("step2_start", "step3_cons", "step3_match", "unknown"):
                wrong_stage_p = Path(td) / f"wrong_{bad_stage}.pt"
                torch.save(
                    {"critic": {k: v.detach().cpu() for k, v in critic.state_dict().items()}, "stage": bad_stage},
                    str(wrong_stage_p),
                )
                with self.assertRaises(K.EvalRefusedError):
                    MC.load_match_critic(wrong_stage_p, torch.device("cpu"))

            bad_state = {k: v.clone() for k, v in critic.state_dict().items()}
            first_k = next(k for k, v in bad_state.items() if v.is_floating_point())
            bad_state[first_k].fill_(float("nan"))
            bad_p = Path(td) / "bad_critic.pt"
            torch.save({"critic": bad_state}, str(bad_p))
            with self.assertRaises(K.EvalRefusedError):
                MC.load_match_critic(bad_p, torch.device("cpu"))

    def test_auroc_and_ap_hand_computed_with_ties(self):
        self.assertAlmostEqual(DA.weighted_auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]), 0.75, places=12)
        self.assertAlmostEqual(DA.weighted_average_precision([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]), 5.0 / 6.0, places=12)

        scores_tie = [0.1, 0.5, 0.5, 0.5, 0.9]
        labels_tie = [0, 1, 0, 1, 1]
        self.assertAlmostEqual(DA.weighted_auroc(scores_tie, labels_tie), 5.0 / 6.0, places=12)
        self.assertAlmostEqual(DA.weighted_average_precision(scores_tie, labels_tie), 5.0 / 6.0, places=12)

        scores_w = [0.2, 0.5, 0.5, 0.8]
        labels_w = [0, 1, 0, 1]
        weights_w = [1.0, 2.0, 3.0, 1.0]
        self.assertAlmostEqual(DA.weighted_auroc(scores_w, labels_w, weights_w), 0.75, places=12)
        self.assertAlmostEqual(DA.weighted_average_precision(scores_w, labels_w, weights_w), 2.0 / 3.0, places=12)

        self.assertAlmostEqual(DA.weighted_auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.5, places=12)
        self.assertAlmostEqual(DA.weighted_average_precision([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.5, places=12)
        self.assertAlmostEqual(DA.weighted_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0, places=12)
        self.assertAlmostEqual(DA.weighted_auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]), 0.0, places=12)
        self.assertAlmostEqual(DA.weighted_average_precision([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0, places=12)

        pids = np.asarray([0, 0, 1, 1], dtype=np.int32)
        boot_m = DA._make_boot_multiplicity(2, 20, np.random.default_rng(7))
        pt_auc, _ = DA._bootstrap_auroc(scores_w, labels_w, weights_w, pids, 2, boot_m)
        pt_ap, _ = DA._bootstrap_ap(scores_w, labels_w, weights_w, pids, boot_m)
        self.assertAlmostEqual(pt_auc, 0.75, places=12)
        self.assertAlmostEqual(pt_ap, 2.0 / 3.0, places=12)

        rng = np.random.default_rng(99)
        s_rand = rng.integers(0, 5, size=50).astype(np.float64)
        y_rand = rng.integers(0, 2, size=50).astype(np.int32)
        order = np.argsort(s_rand, kind="mergesort")
        s_ord = s_rand[order]
        ranks = np.empty_like(s_ord, dtype=np.float64)
        i = 0
        while i < len(s_ord):
            j = i + 1
            while j < len(s_ord) and s_ord[j] == s_ord[i]:
                j += 1
            ranks[i:j] = 0.5 * (i + 1 + j)
            i = j
        y_ord = y_rand[order]
        n_pos = int((y_ord == 1).sum())
        n_neg = int((y_ord == 0).sum())
        ref_auc = float((ranks[y_ord == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
        self.assertAlmostEqual(DA.weighted_auroc(s_rand, y_rand), ref_auc, places=12)

        self.assertTrue(math.isnan(DA.weighted_auroc([0.1, 0.2], [0, 0])))
        self.assertTrue(math.isnan(DA.weighted_auroc([0.1, 0.2], [1, 1])))
        self.assertTrue(math.isnan(DA.weighted_average_precision([0.1, 0.2], [0, 0])))
        self.assertTrue(math.isnan(DA.weighted_average_precision([0.1, 0.2], [1, 1])))
        self.assertTrue(math.isnan(DA.weighted_auroc([0.1, 0.9], [0, 1], [0.0, 0.0])))
        self.assertTrue(math.isnan(DA.weighted_average_precision([0.1, 0.9], [0, 1], [0.0, 0.0])))
        self.assertTrue(math.isnan(DA.top_k_weighted_mean([0.1, 0.9], [0.0, 0.0])))
        tau_z, fpr_z = DA.clean_fpr_threshold([0.1, 0.9], [0.0, 0.0])
        self.assertTrue(math.isnan(tau_z) and math.isnan(fpr_z))
        self.assertTrue(math.isnan(DA.weighted_fpr_at_threshold([0.1, 0.9], [0.0, 0.0], 0.5)))

        with self.assertRaises(ValueError):
            DA.weighted_auroc([0.1, float("nan")], [0, 1])
        with self.assertRaises(ValueError):
            DA.weighted_average_precision([0.1, float("inf")], [0, 1])
        with self.assertRaises(ValueError):
            DA.weighted_auroc([0.1, 0.5, 0.9], [0, 2, 1])
        with self.assertRaises(ValueError):
            DA.weighted_average_precision([0.1, 0.5, 0.9], [0, 2, 1])
        with self.assertRaises(ValueError):
            DA.top_k_weighted_mean([0.1, float("nan")], [1.0, 1.0])

        clean_s = np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        clean_w = np.ones(4, dtype=np.float64)
        clean_p = np.asarray([0, 0, 1, 1], dtype=np.int32)
        sham_s = np.asarray([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        bm2 = DA._make_boot_multiplicity(2, 20, np.random.default_rng(11))
        med_tau, cf_clean, cf_sham, _ = DA._crossfit_sham_fpr(
            clean_s, clean_w, clean_p, sham_s, clean_w, clean_p, 2, bm2, target_fpr=0.05
        )
        self.assertAlmostEqual(med_tau, 0.55, places=12)
        self.assertAlmostEqual(cf_clean, 0.5, places=12)
        self.assertAlmostEqual(cf_sham, 0.5, places=12)

    def test_audit_edits_mask_locality_and_shams(self):
        rng = np.random.default_rng(42)
        yy, xx = np.meshgrid(np.arange(64, dtype=np.float32), np.arange(64, dtype=np.float32), indexing="ij")
        raw_base = np.stack(
            [
                (128.0 + 90.0 * np.sin(0.35 * yy + 0.2 * xx)),
                (128.0 + 90.0 * np.cos(0.25 * yy - 0.3 * xx)),
                (128.0 + 70.0 * np.sin(0.15 * yy + 0.45 * xx)),
            ],
            axis=-1,
        )
        img = np.clip(np.rint(raw_base), 0.0, 255.0).astype(np.uint8)
        base = DA.matched_identity_resample(img)
        donor_base = DA.matched_identity_resample(np.roll(img, shift=(17, 23), axis=(0, 1)))
        tissue = np.ones((64, 64), dtype=bool)

        for name in DA.EDIT_TYPES:
            fn = DA.EDIT_FUNCTIONS[name]
            edited, alpha, support, labels, valid = fn(
                base, rng, tissue_mask=tissue, sham=False, already_resampled=True
            )
            self.assertEqual(edited.shape, base.shape)
            self.assertEqual(edited.dtype, np.uint8)
            self.assertTrue(np.array_equal(edited[~support], base[~support]), f"{name} modified unmasked pixels")
            self.assertFalse(np.array_equal(edited[support], base[support]), f"{name} did not change masked pixels")
            self.assertGreater(int(labels.sum()), 0)
            self.assertLess(int(labels.sum()), labels.size)
            self.assertTrue(bool(np.all(alpha[~support] == 0.0)))
            ca = DA._cell_mean(alpha)
            partial = (ca > 0.001) & (ca < 0.999)
            self.assertFalse(bool(np.any(valid[partial])), f"{name} failed to ignore partial cells")

            sh_out, _, sh_sup, sh_lbl, sh_val = fn(
                base, rng, tissue_mask=tissue, sham=True, already_resampled=True
            )
            self.assertEqual(int(sh_lbl.sum()), 0, f"{name} sham must have label 0")
            self.assertTrue(bool(np.all(sh_val)))
            self.assertTrue(np.array_equal(sh_out[~sh_sup], base[~sh_sup]))
            self.assertFalse(np.array_equal(sh_out[sh_sup], base[sh_sup]), f"{name} sham must be non-identity")

        flat = np.full((64, 64, 3), 128, dtype=np.uint8)
        f_out, _, _, f_lbl, f_val = DA.apply_elastic_warp(flat, rng, tissue_mask=tissue, sham=False, already_resampled=True)
        self.assertEqual(int(f_lbl.sum()), 0)
        self.assertTrue(math.isnan(DA.weighted_auroc(np.zeros_like(f_lbl, dtype=np.float64), f_lbl, f_val.astype(np.float64))))

        sp_out, sp_alpha, sp_sup, sp_lbl, sp_val = DA.apply_splice_patch(
            base, donor_base, rng, tissue_mask=tissue, already_resampled=True
        )
        self.assertTrue(np.array_equal(sp_out[~sp_sup], base[~sp_sup]))
        self.assertFalse(np.array_equal(sp_out[sp_sup], base[sp_sup]))
        self.assertGreater(int(sp_lbl.sum()), 0)
        self.assertLess(int(sp_lbl.sum()), sp_lbl.size)
        sp_ca = DA._cell_mean(sp_alpha)
        self.assertFalse(bool(np.any(sp_val[(sp_ca > 0.001) & (sp_ca < 0.999)])))

        rendered = DA.render_source_variant(img, rng)
        self.assertEqual(rendered.shape, (64, 64))
        self.assertEqual(rendered.dtype, np.float32)
        self.assertGreaterEqual(float(rendered.min()), 0.0)
        self.assertLessEqual(float(rendered.max()), 1.0)
        self.assertGreater(float(rendered.std()), 1e-4)

    def test_audit_duplicates_overlap_and_nonfinite_logits(self):
        rng = np.random.default_rng(7)
        pids = [1, 1, 1, 2, 2, 3]
        recs = [
            {"patient_id": 1, "crop_sha256": "s0", "image_md5": "m1", "y0": 0, "x0": 0},
            {"patient_id": 1, "crop_sha256": "s0", "image_md5": "m1", "y0": 0, "x0": 0},
            {"patient_id": 1, "crop_sha256": "s2", "image_md5": "m1", "y0": 100, "x0": 100},
            {"patient_id": 2, "crop_sha256": "s3", "image_md5": "m2", "y0": 0, "x0": 0},
            {"patient_id": 2, "crop_sha256": "s4", "image_md5": "m2", "y0": 500, "x0": 500},
            {"patient_id": 3, "crop_sha256": "s5", "image_md5": "m3", "y0": 0, "x0": 0},
        ]
        pairs, st = DA._same_patient_wrong_indices(pids, recs, crop_size=384, rng=rng)
        self.assertEqual(pairs, [(3, 4), (4, 3)])
        self.assertEqual(st["n_excluded_single_crop_patients"], 1)
        self.assertEqual(st["n_excluded_duplicate_or_overlap_crops"], 3)
        self.assertEqual(st["n_same_image_md5_fallbacks"], 2)

        sp_pairs, sp_st = DA._choose_splice_donors(pids, recs, crop_size=384, rng=rng)
        self.assertEqual(len(sp_pairs), 6)
        for ti, dj in sp_pairs:
            self.assertNotEqual(recs[ti]["crop_sha256"], recs[dj]["crop_sha256"])
        self.assertEqual(sp_st["n_same_image_md5_fallbacks"], 2)
        self.assertEqual(sp_st["n_cross_patient_donor_fallbacks"], 4)
        self.assertEqual(sp_st["n_excluded_duplicate_crops"], 0)

        class _NanCritic(torch.nn.Module):
            def forward(self, s, o):
                return torch.full((o.shape[0], 1, o.shape[2] // 8, o.shape[3] // 8), float("nan"), dtype=torch.float32)

        src = np.zeros((2, 2, 32, 32), dtype=np.float32)
        imgs = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(2)]
        with self.assertRaises(K.EvalRefusedError):
            DA._score_critic_maps(_NanCritic(), src, imgs, torch.device("cpu"), bs=2)

    def test_audit_refuses_test_paths(self):
        for bad in (
            Path("/tmp/fold_0/10X_test"),
            Path("/tmp/fold_0/10X_test/nested"),
            Path("/tmp/fold_0/10x_test"),
            Path("/tmp/fold_0/10X_test_backup"),
        ):
            with self.assertRaises(K.EvalRefusedError):
                DA.refuse_test_bank_path(bad)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            test_dir = root / "fold_0" / "10X_test"
            test_dir.mkdir(parents=True)
            (test_dir / "test_tho.npy").write_bytes(b"x")
            link_dir = root / "val_alias"
            link_dir.symlink_to(test_dir)
            with self.assertRaises(K.EvalRefusedError):
                DA.refuse_test_bank_path(link_dir)

            rel_link = root / "fold_0" / "rel_alias"
            rel_link.symlink_to(Path("10X_test"))
            with self.assertRaises(K.EvalRefusedError):
                DA.refuse_test_bank_path(rel_link)

            fake_val = root / "fold_0" / "10X_full"
            fake_val.mkdir(parents=True)
            (fake_val / "val_tho.npy").symlink_to(test_dir / "test_tho.npy")
            with self.assertRaises(K.EvalRefusedError):
                DA.load_validation_bank(fake_val)

            for bad_argv in (
                ["--critic", str(root / "c.pt"), "--generator", str(root / "g.pt"), "--bank", str(test_dir), "--out", str(root / "r.json"), "--allow-cpu"],
                ["--critic", str(root / "c.pt"), "--generator", str(root / "g.pt"), "--bank", str(fake_val), "--out", str(test_dir / "r.json"), "--allow-cpu"],
                ["--critic", str(root / "c.pt"), "--generator", str(root / "g.pt"), "--bank", str(fake_val), "--out", str(root / "r.json"), "--allow-cpu", "--n-boot", "0"],
                ["--critic", str(root / "c.pt"), "--generator", str(root / "g.pt"), "--bank", str(fake_val), "--out", str(root / "r.json"), "--allow-cpu", "--batch-size", "0"],
                ["--critic", str(root / "c.pt"), "--generator", str(root / "g.pt"), "--bank", str(fake_val), "--out", str(root / "r.json"), "--allow-cpu", "--max-crops", "0"],
            ):
                buf_err = io.StringIO()
                with contextlib.redirect_stderr(buf_err):
                    rc = DA.audit_critic_main(bad_argv)
                self.assertEqual(rc, 2)
                self.assertIn("REFUSED:", buf_err.getvalue())

    def test_audit_critic_end_to_end_cpu_synthetic(self):
        rng = np.random.default_rng(1234)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bank_dir = root / "fold_0" / "10X_full"
            bank_dir.mkdir(parents=True)
            pids = [1, 1, 2, 2, 3, 3]
            for dom in ("tho", "he"):
                imgs = rng.integers(20, 235, size=(len(pids), 64, 64, 3), dtype=np.uint8)
                np.save(str(bank_dir / f"val_{dom}.npy"), imgs)
                recs = [
                    {
                        "patient_id": pid,
                        "image_md5": f"0{dom[0]}{i:030d}"[:32],
                        "crop_sha256": f"0{dom[0]}{i:062d}"[:64],
                    }
                    for i, pid in enumerate(pids)
                ]
                IO.write_json(bank_dir / f"val_{dom}_records.json", recs)

            torch.manual_seed(7)
            critic = MC.MatchCritic().eval()
            gen = GEN.build_generator("proposed").train()
            for mod in gen.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.momentum = 1.0
            with torch.no_grad():
                _ = gen(torch.randn(2, 3, 64, 64, dtype=torch.float32))
            gen = gen.eval()
            critic_p = root / "detector_fold0.pt"
            gen_p = root / "gen_002000.pt"
            torch.save(
                {
                    "critic": {k: v.detach().cpu() for k, v in critic.state_dict().items()},
                    "step": 2000,
                    "stage": "detector",
                    "args": {"seed": K.SEED, "fold": 0},
                },
                str(critic_p),
            )
            torch.save({"G_ema": {k: v.detach().cpu() for k, v in gen.state_dict().items()}}, str(gen_p))
            out_p = root / "report.json"

            buf_out = io.StringIO()
            with contextlib.redirect_stdout(buf_out):
                rc = DA.audit_critic_main(
                    [
                        "--critic",
                        str(critic_p),
                        "--generator",
                        str(gen_p),
                        "--bank",
                        str(bank_dir),
                        "--out",
                        str(out_p),
                        "--device",
                        "cpu",
                        "--allow-cpu",
                        "--max-crops",
                        "6",
                        "--n-boot",
                        "25",
                        "--batch-size",
                        "2",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_p.is_file())
            self.assertIn("MatchCritic Independent Audit Summary", buf_out.getvalue())

            rep = IO.read_json(out_p)
            self.assertEqual(rep["schema"], DA.DETECTOR_AUDIT_SCHEMA)
            self.assertIn("correspondence sensitivity", rep["scope_disclaimer"].lower())
            self.assertIn("not biological correctness", rep["scope_disclaimer"].lower())
            self.assertEqual(rep["cell_grid"], [8, 8])

            def _assert_unit_ci(entry):
                for k in ("value", "ci_low", "ci_high"):
                    self.assertIsNotNone(entry[k])
                    self.assertTrue(math.isfinite(entry[k]))
                    self.assertGreaterEqual(entry[k], 0.0)
                    self.assertLessEqual(entry[k], 1.0)
                self.assertLessEqual(entry["ci_low"], entry["ci_high"])

            def _assert_gap_ci(entry):
                for k in ("value", "ci_low", "ci_high"):
                    self.assertIsNotNone(entry[k])
                    self.assertTrue(math.isfinite(entry[k]))
                    self.assertGreaterEqual(entry[k], -1.0)
                    self.assertLessEqual(entry[k], 1.0)
                self.assertLessEqual(entry["ci_low"], entry["ci_high"])

            he_blk = rep["real_he_edits"]
            self.assertEqual(he_blk["headline_edits"], list(DA.HEADLINE_EDIT_TYPES))
            self.assertEqual(he_blk["threshold_method"], "patient_leave_one_out_crossfit")
            self.assertIn("blur_sensitivity_probe", he_blk)
            for name in DA.EDIT_TYPES:
                row = he_blk["per_edit"][name]
                for metric_key in ("cell_auroc", "cell_ap", "crop_auroc", "crop_ap", "sham_fpr_at_5pct_clean"):
                    _assert_unit_ci(row[metric_key])
            for key in ("mean_cell_auroc", "mean_cell_ap", "mean_crop_auroc", "mean_crop_ap", "sham_fpr_pooled_at_5pct_clean"):
                _assert_unit_ci(he_blk[key])
            expected_hl_mean = float(np.mean([he_blk["per_edit"][k]["cell_auroc"]["value"] for k in DA.HEADLINE_EDIT_TYPES]))
            self.assertAlmostEqual(he_blk["mean_cell_auroc"]["value"], expected_hl_mean, places=12)

            tg_blk = rep["real_tho_generator"]
            self.assertEqual(tg_blk["same_patient_wrong_source"]["n_pairs"], 6)
            self.assertIn("n_excluded_single_crop_patients", tg_blk["same_patient_wrong_source"])
            self.assertIn("n_cross_patient_donor_fallbacks", tg_blk["splice_localisation"])
            for key in ("crop_auroc", "crop_ap", "cell_auroc", "cell_ap"):
                _assert_unit_ci(tg_blk["same_patient_wrong_source"][key])
                _assert_unit_ci(tg_blk["splice_localisation"][key])

            ua_blk = rep["unary_shortcut_audit"]
            for key in (
                "mean_true_source_cell_auroc",
                "mean_other_patient_source_cell_auroc",
                "mean_blank_source_cell_auroc",
                "mean_true_source_crop_auroc",
                "mean_other_patient_source_crop_auroc",
                "mean_blank_source_crop_auroc",
            ):
                _assert_unit_ci(ua_blk["real_he_edits"][key])
            for key in (
                "mean_gap_vs_other_patient",
                "mean_gap_vs_blank",
                "mean_crop_gap_vs_other_patient",
                "mean_crop_gap_vs_blank",
            ):
                _assert_gap_ci(ua_blk["real_he_edits"][key])
            for key in (
                "true_source_cell_auroc",
                "other_patient_source_cell_auroc",
                "blank_source_cell_auroc",
                "true_source_crop_auroc",
                "other_patient_source_crop_auroc",
                "blank_source_crop_auroc",
            ):
                _assert_unit_ci(ua_blk["generator_splice_localisation"][key])
            for key in (
                "gap_vs_other_patient",
                "gap_vs_blank",
                "crop_gap_vs_other_patient",
                "crop_gap_vs_blank",
            ):
                _assert_gap_ci(ua_blk["generator_splice_localisation"][key])

            sf_blk = rep["source_free_baseline"]
            self.assertIn("Source-free baseline AUROC", buf_out.getvalue())
            self.assertIn("Blur sensitivity probe", buf_out.getvalue())
            self.assertIn("Rotation audit", buf_out.getvalue())
            self.assertEqual(rep["arch"], "proposed")
            rot_blk = rep["rotation"]
            self.assertEqual(rot_blk["orientations"], list(MC.D4_NAMES))
            for name in DA.HEADLINE_EDIT_TYPES:
                r_ed = rot_blk["per_edit"][name]
                self.assertEqual(set(r_ed["cell_auroc_per_orientation"].keys()), set(MC.D4_NAMES))
                for ori in MC.D4_NAMES:
                    v = r_ed["cell_auroc_per_orientation"][ori]
                    self.assertTrue(0.0 <= v <= 1.0)
                self.assertTrue(0.0 <= r_ed["min_cell_auroc"] <= 1.0)
                self.assertTrue(0.0 <= r_ed["spread_cell_auroc"] <= 1.0)
                self.assertAlmostEqual(r_ed["map_corr_per_orientation"]["rot0"], 1.0, places=6)
                self.assertTrue(-1.0 <= r_ed["mean_map_corr"] <= 1.0)
            for name in DA.EDIT_TYPES:
                for fk in DA.SOURCE_FREE_FEATURES:
                    self.assertTrue(0.0 <= sf_blk["real_he_edits"]["per_edit"][name][fk]["cell_auroc"] <= 1.0)
                    self.assertTrue(0.0 <= sf_blk["real_he_edits"]["per_edit"][name][fk]["crop_auroc"] <= 1.0)
            for fk in DA.SOURCE_FREE_FEATURES:
                self.assertTrue(0.0 <= sf_blk["generator_splice_localisation"][fk]["cell_auroc"] <= 1.0)
                self.assertTrue(0.0 <= sf_blk["generator_splice_localisation"][fk]["crop_auroc"] <= 1.0)

            cut_gen = GEN.build_generator("cut").eval()
            cut_gen_p = root / "cut_gen.pt"
            torch.save({k: v.detach().cpu() for k, v in cut_gen.state_dict().items()}, str(cut_gen_p))
            out_cut_p = root / "report_cut.json"
            buf_cut = io.StringIO()
            with contextlib.redirect_stdout(buf_cut):
                rc_cut = DA.audit_critic_main(
                    [
                        "--critic",
                        str(critic_p),
                        "--generator",
                        str(cut_gen_p),
                        "--arch",
                        "cut",
                        "--bank",
                        str(bank_dir),
                        "--out",
                        str(out_cut_p),
                        "--device",
                        "cpu",
                        "--allow-cpu",
                        "--max-crops",
                        "6",
                        "--n-boot",
                        "10",
                        "--batch-size",
                        "2",
                    ]
                )
            self.assertEqual(rc_cut, 0)
            rep_cut = IO.read_json(out_cut_p)
            self.assertEqual(rep_cut["arch"], "cut")

    def test_d4_helper_inverts_exactly(self):
        rng = np.random.default_rng(77)
        t4 = torch.from_numpy(rng.normal(size=(2, 3, 16, 16)).astype(np.float32))
        t3 = torch.from_numpy(rng.normal(size=(2, 8, 8)).astype(np.float32))
        arr_hwc = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        arr_bhw = rng.normal(size=(2, 8, 8)).astype(np.float64)

        seen_t4 = []
        for idx, name in enumerate(MC.D4_NAMES):
            fwd_i = MC.d4_apply(t4, idx)
            fwd_n = MC.d4_apply(t4, name)
            self.assertTrue(fwd_i.is_contiguous())
            self.assertTrue(torch.equal(fwd_i, fwd_n))
            inv_i = MC.d4_inverse(fwd_i, idx)
            inv_n = MC.d4_inverse(fwd_n, name)
            self.assertTrue(inv_i.is_contiguous())
            self.assertTrue(torch.equal(inv_i, t4))
            self.assertTrue(torch.equal(inv_n, t4))
            seen_t4.append(fwd_i)

            self.assertTrue(torch.equal(MC.d4_inverse(MC.d4_apply(t3, idx), idx), t3))
            np_fwd = MC.d4_apply(arr_hwc, idx, dims=(0, 1))
            self.assertTrue(np_fwd.flags["C_CONTIGUOUS"])
            self.assertTrue(np.array_equal(MC.d4_inverse(np_fwd, idx, dims=(0, 1)), arr_hwc))
            self.assertTrue(np.array_equal(MC.d4_inverse(MC.d4_apply(arr_bhw, name), name), arr_bhw))

            np_t4 = MC.d4_apply(t4.numpy(), idx)
            self.assertTrue(np.array_equal(np_t4, fwd_i.numpy()))

        for a in range(8):
            for b in range(a + 1, 8):
                self.assertFalse(torch.equal(seen_t4[a], seen_t4[b]), f"D4 transforms {a} and {b} collided")

        for bad in (-1, 8, "rot45", True):
            with self.assertRaises(ValueError):
                MC.d4_apply(t4, bad)
            with self.assertRaises(ValueError):
                MC.d4_inverse(t4, bad)

    def test_detector_train_only_train_he_deterministic_and_refusals(self):
        rng = np.random.default_rng(2026)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "vhe-data"
            he_dir = data_dir / "fold_0" / "10X_full"
            he_dir.mkdir(parents=True)
            imgs = rng.integers(25, 225, size=(6, 64, 64, 3), dtype=np.uint8)
            np.save(str(he_dir / "train_he.npy"), imgs)
            self.assertEqual([p.name for p in he_dir.iterdir()], ["train_he.npy"])

            out_a = root / "out_a"
            out_b = root / "out_b"
            for out_d in (out_a, out_b):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = DT.train_detector_main(
                        [
                            "--fold",
                            "0",
                            "--data-dir",
                            str(data_dir),
                            "--out-dir",
                            str(out_d),
                            "--device",
                            "cpu",
                            "--allow-cpu",
                            "--steps",
                            "4",
                            "--batch-size",
                            "4",
                            "--seed",
                            "777",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertTrue((out_d / "detector_fold0.pt").is_file())
                self.assertTrue((out_d / "detector_fold0.json").is_file())

            raw_a = torch.load(str(out_a / "detector_fold0.pt"), map_location="cpu", weights_only=True)
            raw_b = torch.load(str(out_b / "detector_fold0.pt"), map_location="cpu", weights_only=True)
            self.assertEqual(raw_a["stage"], "detector")
            self.assertEqual(raw_a["step"], 4)
            self.assertEqual(set(raw_a["critic"].keys()), set(raw_b["critic"].keys()))
            for k in raw_a["critic"]:
                self.assertTrue(torch.equal(raw_a["critic"][k], raw_b["critic"][k]), f"non-deterministic weight {k}")

            log_a = IO.read_json(out_a / "detector_fold0.json")
            log_b = IO.read_json(out_b / "detector_fold0.json")
            self.assertEqual(log_a["final_loss_100"], log_b["final_loss_100"])
            self.assertEqual([r["mean_loss"] for r in log_a["loss_every_100"]], [r["mean_loss"] for r in log_b["loss_every_100"]])
            loaded = MC.load_match_critic(out_a / "detector_fold0.pt", torch.device("cpu"))
            self.assertEqual(MC.count_parameters(loaded), 987841)

            out_fail = root / "out_fail"
            with mock.patch.object(DT, "DETECTOR_MIN_LEARN_STEPS", 2), mock.patch.object(DT, "DETECTOR_MAX_FINAL_LOSS", 0.01):
                with self.assertRaises(K.EvalRefusedError) as ctx:
                    DT.train_detector(
                        fold=0,
                        data_dir=data_dir,
                        out_dir=out_fail,
                        device=torch.device("cpu"),
                        steps=2,
                        batch_size=4,
                        seed=777,
                    )
                self.assertIn("did not learn", str(ctx.exception))
            self.assertFalse((out_fail / "detector_fold0.pt").exists())

            test_dir = root / "10X_test"
            test_dir.mkdir()
            link_test = root / "alias_test"
            link_test.symlink_to(test_dir)
            for bad_argv in (
                ["--fold", "0", "--data-dir", str(test_dir), "--out-dir", str(root / "o1"), "--device", "cpu", "--allow-cpu", "--steps", "2"],
                ["--fold", "0", "--data-dir", str(link_test), "--out-dir", str(root / "o2"), "--device", "cpu", "--allow-cpu", "--steps", "2"],
                ["--fold", "0", "--data-dir", str(data_dir), "--out-dir", str(test_dir / "o3"), "--device", "cpu", "--allow-cpu", "--steps", "2"],
                ["--fold", "0", "--data-dir", str(data_dir), "--out-dir", str(link_test / "o4"), "--device", "cpu", "--allow-cpu", "--steps", "2"],
            ):
                buf_err = io.StringIO()
                with contextlib.redirect_stderr(buf_err):
                    rc = DT.train_detector_main(bad_argv)
                self.assertEqual(rc, 2)
                self.assertIn("REFUSED:", buf_err.getvalue())

    def test_detector_learning_check_source_vs_blanked(self):
        dg = torch.Generator(device="cpu").manual_seed(123)
        c_h = MT.gaussian_blur(torch.rand((2, 1, 64, 64), generator=dg), 2.5)
        c_e = MT.gaussian_blur(torch.rand((2, 1, 64, 64), generator=dg), 3.0)
        c_h = ((c_h - c_h.amin(dim=(2, 3), keepdim=True)) / (c_h.amax(dim=(2, 3), keepdim=True) - c_h.amin(dim=(2, 3), keepdim=True) + 1e-6)) * 1.4
        c_e = ((c_e - c_e.amin(dim=(2, 3), keepdim=True)) / (c_e.amax(dim=(2, 3), keepdim=True) - c_e.amin(dim=(2, 3), keepdim=True) + 1e-6)) * 1.0
        he = DT.conc_to_rgb(torch.cat([c_h, c_e, torch.zeros_like(c_h)], dim=1).permute(0, 2, 3, 1))

        def _run(blank_source):
            critic = DT.build_critic(42, torch.device("cpu"))
            critic.train()
            gen = DT.new_critic_generator(42)
            opt = torch.optim.Adam(critic.parameters(), lr=3e-4, betas=DT.DETECTOR_BETAS)
            hist = []
            for _ in range(140):
                src0, o0, tgt0, ok0, wt0 = DT.make_anchors(he, gen, kinds=["clean", "clean"])
                src = torch.cat([src0, src0.roll(1, 0)], dim=0)
                o = torch.cat([o0, o0], dim=0)
                tgt = torch.cat([tgt0, torch.ones_like(tgt0)], dim=0)
                ok = torch.cat([ok0, ok0], dim=0)
                wt = torch.cat([wt0, wt0], dim=0)
                if blank_source:
                    src = torch.zeros_like(src)
                loss = DT.anchor_loss(critic(src, DT.perturb(o, gen)), tgt, ok, wt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                hist.append(float(loss.detach().item()))
            return float(sum(hist[-20:]) / 20.0)

        loss_with_source = _run(blank_source=False)
        loss_blanked = _run(blank_source=True)
        self.assertLess(loss_with_source, 0.35)
        self.assertGreater(loss_blanked, 0.68)

    def test_detector_score_rotation_invariant_stub_and_end_to_end(self):
        rng = np.random.default_rng(314)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bank_dir = root / "fold_0" / "10X_full"
            bank_dir.mkdir(parents=True)
            pids = [1, 1, 2, 2, 3, 3]
            yy, xx = np.meshgrid(np.arange(64, dtype=np.float32), np.arange(64, dtype=np.float32), indexing="ij")
            tho_list = []
            for i in range(len(pids)):
                ph = 0.7 * i
                base = np.stack(
                    [
                        120.0 + 70.0 * np.sin(0.22 * yy + 0.14 * xx + ph),
                        110.0 + 70.0 * np.cos(0.18 * yy - 0.25 * xx + 1.3 * ph),
                        130.0 + 60.0 * np.sin(0.12 * yy + 0.31 * xx - ph),
                    ],
                    axis=-1,
                )
                noise = rng.normal(0.0, 12.0, size=base.shape)
                tho_list.append(np.clip(np.rint(base + noise), 15.0, 235.0).astype(np.uint8))
            np.save(str(bank_dir / "val_tho.npy"), np.stack(tho_list, axis=0))
            recs = [
                {
                    "patient_id": pid,
                    "image_md5": f"0t{i:030d}"[:32],
                    "crop_sha256": f"0t{i:062d}"[:64],
                }
                for i, pid in enumerate(pids)
            ]
            IO.write_json(bank_dir / "val_tho_records.json", recs)

            class _SymStubCritic(torch.nn.Module):
                def forward(self, source, output):
                    sf = torch.nn.functional.avg_pool2d(source.float().abs(), 8, stride=8).mean(dim=1, keepdim=True)
                    of = torch.nn.functional.avg_pool2d(output.float(), 8, stride=8).mean(dim=1, keepdim=True)
                    return (sf - of).abs().contiguous()

            class _IdentityGen(torch.nn.Module):
                def forward(self, x):
                    return x.float().contiguous()

            dummy_c = root / "dummy_c.pt"
            dummy_g = root / "dummy_g.pt"
            dummy_c.write_bytes(b"c")
            dummy_g.write_bytes(b"g")
            with mock.patch.object(DS, "load_match_critic", return_value=_SymStubCritic()), mock.patch.object(
                DS, "load_generator", return_value=_IdentityGen()
            ):
                rep_sym = DS.run_detector_score(
                    critic_path=dummy_c,
                    generator_path=dummy_g,
                    arch="proposed",
                    bank_dir=bank_dir,
                    device=torch.device("cpu"),
                    max_crops=6,
                    batch_size=2,
                    seed=K.SEED,
                    n_boot=20,
                )
            rot_sym = rep_sym["rotation"]
            self.assertLess(rot_sym["patient_mean_logit_spread"], 1e-4)
            self.assertLess(rot_sym["wrong_source_crop_auroc_spread"], 1e-4)
            self.assertGreater(rot_sym["mean_map_corr"], 0.9999)
            ref_logit = rot_sym["per_orientation"]["rot0"]["patient_mean_logit"]
            for ori in MC.D4_NAMES:
                self.assertAlmostEqual(rot_sym["per_orientation"][ori]["patient_mean_logit"], ref_logit, places=4)

            torch.manual_seed(11)
            critic = MC.MatchCritic().eval()
            critic_p = root / "detector_fold0.pt"
            torch.save(
                {
                    "critic": {k: v.detach().cpu() for k, v in critic.state_dict().items()},
                    "stage": "detector",
                    "step": 2000,
                    "args": {"fold": 0, "seed": K.SEED},
                },
                str(critic_p),
            )

            gen_prop = GEN.build_generator("proposed").train()
            for mod in gen_prop.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.momentum = 1.0
            with torch.no_grad():
                _ = gen_prop(torch.randn(2, 3, 64, 64, dtype=torch.float32))
            gen_prop = gen_prop.eval()
            prop_p = root / "gen_prop.pt"
            torch.save({"G_ema": {k: v.detach().cpu() for k, v in gen_prop.state_dict().items()}}, str(prop_p))

            gen_cut = GEN.build_generator("cut").eval()
            cut_p = root / "gen_cut.pt"
            torch.save({k: v.detach().cpu() for k, v in gen_cut.state_dict().items()}, str(cut_p))

            for arch, gp in (("proposed", prop_p), ("cut", cut_p)):
                out_p = root / f"score_{arch}.json"
                buf_out = io.StringIO()
                with contextlib.redirect_stdout(buf_out):
                    rc = DS.score_detector_main(
                        [
                            "--critic",
                            str(critic_p),
                            "--generator",
                            str(gp),
                            "--arch",
                            arch,
                            "--bank",
                            str(bank_dir),
                            "--out",
                            str(out_p),
                            "--device",
                            "cpu",
                            "--allow-cpu",
                            "--max-crops",
                            "6",
                            "--batch-size",
                            "2",
                            "--n-boot",
                            "20",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertTrue(out_p.is_file())
                self.assertIn(f"MatchCritic Generator Score ({arch}", buf_out.getvalue())
                rep = IO.read_json(out_p)
                self.assertEqual(rep["schema"], DS.DETECTOR_SCORE_SCHEMA)
                self.assertEqual(rep["arch"], arch)
                self.assertEqual(rep["cell_grid"], [8, 8])
                unrot = rep["unrotated"]
                for key in ("patient_mean_logit", "wrong_source_crop_auroc"):
                    entry = unrot[key]
                    self.assertTrue(math.isfinite(entry["value"]))
                    self.assertTrue(math.isfinite(entry["ci_low"]))
                    self.assertTrue(math.isfinite(entry["ci_high"]))
                    self.assertLessEqual(entry["ci_low"], entry["ci_high"])
                self.assertTrue(0.0 <= unrot["wrong_source_crop_auroc"]["value"] <= 1.0)
                rot = rep["rotation"]
                self.assertEqual(rot["orientations"], list(MC.D4_NAMES))
                for ori in MC.D4_NAMES:
                    row = rot["per_orientation"][ori]
                    self.assertTrue(math.isfinite(row["patient_mean_logit"]))
                    self.assertTrue(0.0 <= row["wrong_source_crop_auroc"] <= 1.0)
                    self.assertTrue(-1.0 <= row["map_corr"] <= 1.0)
                self.assertAlmostEqual(rot["per_orientation"]["rot0"]["map_corr"], 1.0, places=6)
                self.assertGreaterEqual(rot["patient_mean_logit_spread"], 0.0)
                self.assertGreaterEqual(rot["wrong_source_crop_auroc_spread"], 0.0)
                self.assertTrue(-1.0 <= rot["mean_map_corr"] <= 1.0)
                wc = rep["worst_cells"]
                self.assertEqual(len(wc), 6)
                scores_wc = [e["score"] for e in wc]
                self.assertEqual(scores_wc, sorted(scores_wc, reverse=True))
                for entry in wc:
                    self.assertEqual(set(entry.keys()), {"crop_index", "patient_id", "score", "top_cells"})
                    self.assertIsInstance(entry["crop_index"], int)
                    self.assertIsInstance(entry["patient_id"], int)
                    self.assertTrue(math.isfinite(entry["score"]))
                    self.assertEqual(len(entry["top_cells"]), 5)
                    for rc_pair in entry["top_cells"]:
                        self.assertEqual(len(rc_pair), 2)
                        self.assertTrue(0 <= rc_pair[0] < 8 and 0 <= rc_pair[1] < 8)

            test_dir = root / "10X_test"
            test_dir.mkdir()
            for bad_argv in (
                ["--critic", str(critic_p), "--generator", str(cut_p), "--arch", "cut", "--bank", str(test_dir), "--out", str(root / "s1.json"), "--device", "cpu", "--allow-cpu"],
                ["--critic", str(critic_p), "--generator", str(cut_p), "--arch", "cut", "--bank", str(bank_dir), "--out", str(test_dir / "s2.json"), "--device", "cpu", "--allow-cpu"],
            ):
                buf_err = io.StringIO()
                with contextlib.redirect_stderr(buf_err):
                    rc = DS.score_detector_main(bad_argv)
                self.assertEqual(rc, 2)
                self.assertIn("REFUSED:", buf_err.getvalue())

    def test_repo_cleanliness(self):
        py_files = sorted(REPO_ROOT.rglob("*.py"))
        self.assertGreater(len(py_files), 10)
        for p in py_files:
            raw = p.read_text(encoding="utf-8")
            self.assertIsNone(VN_RE.search(raw), f"Vietnamese diacritic in {p.relative_to(REPO_ROOT)}")
            self.assertIsNone(VN_RE.search(p.name), f"Vietnamese diacritic in filename {p.name}")
            low = raw.lower()
            for tok in FORBIDDEN_TOKENS:
                self.assertNotIn(tok, low, f"forbidden token {tok} in {p.relative_to(REPO_ROOT)}")
            with io.BytesIO(raw.encode("utf-8")) as buf:
                for tok in tokenize.tokenize(buf.readline):
                    self.assertNotEqual(tok.type, tokenize.COMMENT, f"comment found in {p.relative_to(REPO_ROOT)}:{tok.start[0]}")
            tree = ast.parse(raw, filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.assertIsNone(ast.get_docstring(node, clean=False), f"docstring found in {p.relative_to(REPO_ROOT)}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], FORBIDDEN_IMPORTS)
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], FORBIDDEN_IMPORTS)
            if p.parent.name == "eval_pkg":
                self.assertNotIn(".double()", raw, f"float64 tensor cast found in {p.name}")

        for rel in (".github/workflows/ci.yml", "Dockerfile", "README.md", "THIRD_PARTY.md", "LICENSE"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(VN_RE.search(txt), f"Vietnamese diacritic in {rel}")
            low = txt.lower()
            for tok in FORBIDDEN_TOKENS:
                self.assertNotIn(tok, low, f"forbidden token {tok} in {rel}")
            if rel.endswith(".yml") or rel == "Dockerfile":
                for line in txt.splitlines():
                    self.assertFalse(line.lstrip().startswith("#"), f"comment found in {rel}")


if __name__ == "__main__":
    unittest.main()
