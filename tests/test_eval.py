import ast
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

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_pkg import comparison as CP
from eval_pkg import constants as K
from eval_pkg import generators as GEN
from eval_pkg import integrity as INT
from eval_pkg import io_utils as IO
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
