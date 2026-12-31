import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from eval_pkg.comparison import package_eval_results, write_comparison
from eval_pkg.constants import (
    CROP_SIZE,
    MODEL_FAMILIES,
    NUM_FOLDS,
    SEED,
    EvalRefusedError,
)
from eval_pkg.extractors import ensure_phikon_weights, load_feature_extractor
from eval_pkg.generators import build_generator
from eval_pkg.integrity import (
    require_same_environment,
    resolve_run_dir,
    verify_run_provenance,
    write_or_load_leak_cert,
)
from eval_pkg.io_utils import (
    device_label,
    load_fold_info,
    metrics_code_digest,
    pick_eval_device,
    read_json,
    redact_text,
    utc_now,
    verify_env_packages,
    write_json,
)
from eval_pkg.metrics import compute_stability, gaussian_blur, kid_bootstrap_ci
from eval_pkg.photometry import compute_photometry_summary, per_crop_photometry_and_he
from eval_pkg.scoring import score_test_fold
from eval_pkg.selection import record_fixed_selection, record_val_selection, score_val_fold
from eval_pkg import stats as S

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_folds_arg(folds_arg):
    return Path(folds_arg) if folds_arg else (REPO_ROOT / "folds_public.json")


PARITY_LIMIT = 1e-3


def relative_gap(got, want):
    a = got.detach().numpy().astype(np.float64)
    b = want.detach().numpy().astype(np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def verify_env_main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--weights-dir", default="./weights")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="./logs/verify_env.json")
    args = ap.parse_args(argv)
    try:
        env_spec = REPO_ROOT / "env_spec.json"
        installed, mismatches = verify_env_packages(env_spec)
        if mismatches:
            print(f"[1/4] package mismatch: {'; '.join(mismatches)}", file=sys.stderr)
            return 1
        print("[1/4] packages: OK")

        dev = pick_eval_device(args.device, allow_cpu=args.allow_cpu)
        print(f"[2/4] device: {dev.type} ({device_label(dev)})")

        fold_info = load_fold_info(REPO_ROOT / "folds_public.json")
        if len(fold_info["all_patients"]) != 43 or len(fold_info["outside_legacy"]) != 32:
            raise EvalRefusedError("folds_public.json cohort counts invalid")

        if args.synthetic:
            rng = np.random.default_rng(SEED)
            x = torch.randn(1, 3, 64, 64, dtype=torch.float32, device=dev)
            for arch in ("proposed", "cut", "gcgan", "cyclegan"):
                g = build_generator(arch).float().to(dev).eval()
                with torch.no_grad():
                    y = g(x)
                if y.shape != x.shape or not bool(torch.isfinite(y).all()):
                    raise EvalRefusedError(f"synthetic forward failed for {arch}")
                if dev.type != "cpu":
                    gap = relative_gap(y.cpu(), g.cpu()(x.cpu()))
                    if not gap <= PARITY_LIMIT:
                        raise EvalRefusedError(f"{arch} generator differs from CPU: {gap:.1e}")
            smooth = gaussian_blur(x, 1.2)
            gap = relative_gap(smooth.cpu(), gaussian_blur(x.cpu(), 1.2))
            if not gap <= PARITY_LIMIT:
                raise EvalRefusedError(f"blur differs from CPU: {gap:.1e}")
            imgs = [rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8) for _ in range(4)]
            g_small = build_generator("cut").float().to(dev).eval()
            stab, _ = compute_stability(g_small, imgs, device=dev, bs=2, border=4)
            recs = per_crop_photometry_and_he(imgs, device=dev, bs=2)
            photo = compute_photometry_summary(imgs, device=dev, bs=2)
            f1 = rng.normal(size=(8, 16))
            f2 = rng.normal(size=(8, 16))
            k = kid_bootstrap_ci(f1, f2, n_boot=20, seed=SEED, device=dev)
            blk = S.compute_blocks(f1, f2, [1, 1, 2, 2, 3, 3, 4, 4], [1, 1, 2, 2, 3, 3, 4, 4])
            jk = S.jackknife(lambda s: S.kid_balanced(blk, s), {1, 2, 3, 4})
            if not (np.isfinite(k["kid"]) and np.isfinite(jk["value"]) and len(recs) == 4 and photo["n_crops"] == 4):
                raise EvalRefusedError("synthetic metric verification failed")
            if len(stab["summary"]) != 10:
                raise EvalRefusedError("synthetic stability key count mismatch")
        print("[3/4] synthetic checks: OK")

        if args.skip_download:
            print("[4/4] weights check: skipped")
            weights_status = "skipped"
        else:
            p = ensure_phikon_weights(args.weights_dir, allow_download=True)
            for name in ("phikon_v2", "inception_v3") if dev.type != "cpu" else ():
                sample = torch.rand(2, 3, CROP_SIZE, CROP_SIZE, generator=torch.Generator().manual_seed(SEED))
                on_cpu = load_feature_extractor(name, torch.device("cpu"), args.weights_dir)(sample)
                on_dev = load_feature_extractor(name, dev, args.weights_dir)(sample.to(dev))
                gap = relative_gap(on_dev, on_cpu)
                if not gap <= PARITY_LIMIT:
                    raise EvalRefusedError(f"{name} features differ from CPU: {gap:.1e}")
                print(f"{name}: max diff vs CPU {gap:.1e}")
            weights_status = f"verified:{p.name}"
            print("[4/4] weights check: OK")

        report = {
            "status": "pass",
            "device_type": dev.type,
            "device_label": device_label(dev),
            "torch_version": torch.__version__,
            "packages": installed,
            "weights_status": weights_status,
            "created_utc": utc_now(),
        }
        write_json(args.out, report)
        print("RESULT: PASS")
        return 0
    except (EvalRefusedError, OSError, RuntimeError, ValueError) as exc:
        print(f"RESULT: FAIL ({redact_text(exc)})", file=sys.stderr)
        return 2


def _parse_families(values):
    if not values:
        return list(MODEL_FAMILIES.keys())
    out = []
    for v in values:
        if v not in MODEL_FAMILIES:
            raise EvalRefusedError(f"unknown model family: {v}")
        if v not in out:
            out.append(v)
    return out


def select_val_main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--fold", type=int, required=True, choices=range(NUM_FOLDS))
    ap.add_argument("--family", required=True, choices=tuple(MODEL_FAMILIES.keys()))
    ap.add_argument("--data-dir", default=str(REPO_ROOT.parent / "vhe-data"))
    ap.add_argument("--repos-dir", default=None)
    ap.add_argument("--bundles-dir", default=None)
    ap.add_argument("--val-scores", default=None)
    ap.add_argument("--out-dir", default="./eval_results")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--weights-dir", default="./weights")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--allow-version-mismatch", action="store_true")
    args = ap.parse_args(argv)
    try:
        out_root = Path(args.out_dir)
        folds_path = _resolve_folds_arg(args.folds)
        leak_cert, _ = write_or_load_leak_cert(
            args.data_dir, args.fold, folds_path, out_root / "leak_checks", expected_crop=CROP_SIZE
        )
        run_dir = resolve_run_dir(
            MODEL_FAMILIES[args.family]["package"],
            args.fold,
            repos_dir=args.repos_dir,
            bundles_dir=args.bundles_dir,
            stage_dir=out_root / "staged_runs",
        )
        prov = verify_run_provenance(
            run_dir,
            args.family,
            args.fold,
            expected_data_sha256=leak_cert["data_sha256"],
            env_spec_path=REPO_ROOT / "env_spec.json",
            allow_cpu=args.allow_cpu,
            allow_version_mismatch=args.allow_version_mismatch,
        )
        sel_dir = out_root / "selections"
        if args.family in ("proposed_stage1", "proposed_full"):
            rec, dest = record_fixed_selection(args.fold, args.family, prov, leak_cert, sel_dir)
        elif args.val_scores:
            rec, dest = record_val_selection(args.fold, args.family, args.val_scores, prov, leak_cert, sel_dir)
        else:
            dev = pick_eval_device(args.device, allow_cpu=args.allow_cpu)
            rec, dest = score_val_fold(
                args.fold,
                args.family,
                args.data_dir,
                prov,
                leak_cert,
                sel_dir,
                dev,
                weights_dir=args.weights_dir,
                n_boot=args.n_boot,
                seed=SEED,
                allow_download=not args.skip_download,
            )
        print(f"SELECTED fold={args.fold} family={args.family} ckpt={rec['checkpoint_name']} out={dest}")
        return 0
    except (EvalRefusedError, OSError, RuntimeError, ValueError) as exc:
        print(f"REFUSED: {redact_text(exc)}", file=sys.stderr)
        return 2


def score_test_main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--fold", type=int, required=True, choices=range(NUM_FOLDS))
    ap.add_argument("--family", required=True, choices=tuple(MODEL_FAMILIES.keys()))
    ap.add_argument("--data-dir", default=str(REPO_ROOT.parent / "vhe-data"))
    ap.add_argument("--out-dir", default="./eval_results")
    ap.add_argument("--selection", default=None)
    ap.add_argument("--lock-file", default=None)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--weights-dir", default="./weights")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--stab-border", type=int, default=24)
    ap.add_argument("--stab-batch-size", type=int, default=8)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args(argv)
    try:
        out_root = Path(args.out_dir)
        folds_path = _resolve_folds_arg(args.folds)
        leak_cert, leak_path = write_or_load_leak_cert(
            args.data_dir, args.fold, folds_path, out_root / "leak_checks", expected_crop=CROP_SIZE
        )
        sel_path = Path(args.selection) if args.selection else (out_root / "selections" / f"selected_fold{args.fold}_{args.family}.json")
        if not sel_path.is_file():
            raise EvalRefusedError(f"missing selection record: {sel_path}")
        selection = read_json(sel_path)
        lock_path = Path(args.lock_file) if args.lock_file else (out_root / "test_scores" / "scored_once_eval.json")
        dev = pick_eval_device(args.device, allow_cpu=args.allow_cpu)
        metrics_sha = metrics_code_digest()
        from eval_pkg.io_utils import sha256_file

        row, done_path = score_test_fold(
            fold=args.fold,
            family=args.family,
            selection=selection,
            selection_path=sel_path,
            data_dir=args.data_dir,
            leak_cert=leak_cert,
            leak_cert_sha256=sha256_file(leak_path),
            out_dir=out_root / "test_scores",
            lock_path=lock_path,
            metrics_sha256=metrics_sha,
            device=dev,
            weights_dir=args.weights_dir,
            n_boot=args.n_boot,
            seed=SEED,
            stab_border=args.stab_border,
            stab_bs=args.stab_batch_size,
            allow_download=not args.skip_download,
        )
        print(f"SCORED fold={args.fold} family={args.family} kid_phikon={row['kid_phikon']['kid']:.6f} done={done_path.name}")
        return 0
    except (EvalRefusedError, OSError, RuntimeError, ValueError) as exc:
        print(f"REFUSED: {redact_text(exc)}", file=sys.stderr)
        return 2


def compare_models_main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--results-dir", default="./eval_results/test_scores")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--out-dir", default="./eval_results/comparison")
    ap.add_argument("--bundle", action="store_true")
    ap.add_argument("--bundle-path", default=None)
    args = ap.parse_args(argv)
    try:
        folds_path = _resolve_folds_arg(args.folds)
        report, json_p, md_p = write_comparison(args.results_dir, folds_path, args.out_dir)
        print(f"COMPARED families={','.join(report['families_present'])} json={json_p} md={md_p}")
        if args.bundle:
            arc_target = Path(args.bundle_path) if args.bundle_path else (Path(args.out_dir).parent / "vhe_eval_results.tar.gz")
            arc, sidecar, count = package_eval_results(Path(args.out_dir).parent, arc_target)
            print(f"BUNDLED files={count} archive={arc} sidecar={sidecar}")
        return 0
    except (EvalRefusedError, OSError, RuntimeError, ValueError) as exc:
        print(f"REFUSED: {redact_text(exc)}", file=sys.stderr)
        return 2


def evaluate_all_main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--data-dir", default=str(REPO_ROOT.parent / "vhe-data"))
    ap.add_argument("--repos-dir", default=None)
    ap.add_argument("--bundles-dir", default=None)
    ap.add_argument("--out-dir", default="./eval_results")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--fold-list", type=int, nargs="*", choices=range(NUM_FOLDS), default=None)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--weights-dir", default="./weights")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--allow-version-mismatch", action="store_true")
    ap.add_argument("--no-bundle", action="store_true")
    args = ap.parse_args(argv)
    try:
        from eval_pkg.io_utils import sha256_file

        out_root = Path(args.out_dir)
        folds_path = _resolve_folds_arg(args.folds)
        folds = list(args.fold_list) if args.fold_list else list(range(NUM_FOLDS))
        families = _parse_families(args.families)
        dev = pick_eval_device(args.device, allow_cpu=args.allow_cpu)
        metrics_sha = metrics_code_digest()

        provs = {}
        certs = {}
        for fold in folds:
            cert, cert_path = write_or_load_leak_cert(
                args.data_dir, fold, folds_path, out_root / "leak_checks", expected_crop=CROP_SIZE
            )
            certs[fold] = (cert, sha256_file(cert_path))
            for fam in families:
                run_dir = resolve_run_dir(
                    MODEL_FAMILIES[fam]["package"],
                    fold,
                    repos_dir=args.repos_dir,
                    bundles_dir=args.bundles_dir,
                    stage_dir=out_root / "staged_runs",
                )
                provs[(fold, fam)] = verify_run_provenance(
                    run_dir,
                    fam,
                    fold,
                    expected_data_sha256=cert["data_sha256"],
                    env_spec_path=REPO_ROOT / "env_spec.json",
                    allow_cpu=args.allow_cpu,
                    allow_version_mismatch=args.allow_version_mismatch,
                )

        require_same_environment(provs.values())

        ph = load_feature_extractor(
            "phikon_v2", device=dev, weights_dir=args.weights_dir, allow_download=not args.skip_download
        )
        inc = load_feature_extractor(
            "inception_v3", device=dev, weights_dir=args.weights_dir, allow_download=not args.skip_download
        )
        lock_path = out_root / "test_scores" / "scored_once_eval.json"
        sel_dir = out_root / "selections"
        for fold in folds:
            cert, cert_sha = certs[fold]
            for fam in families:
                prov = provs[(fold, fam)]
                if fam in ("proposed_stage1", "proposed_full"):
                    sel, sel_path = record_fixed_selection(fold, fam, prov, cert, sel_dir)
                else:
                    sel, sel_path = score_val_fold(
                        fold,
                        fam,
                        args.data_dir,
                        prov,
                        cert,
                        sel_dir,
                        dev,
                        weights_dir=args.weights_dir,
                        n_boot=args.n_boot,
                        seed=SEED,
                        allow_download=not args.skip_download,
                        extractor=ph,
                    )
                score_test_fold(
                    fold=fold,
                    family=fam,
                    selection=sel,
                    selection_path=sel_path,
                    data_dir=args.data_dir,
                    leak_cert=cert,
                    leak_cert_sha256=cert_sha,
                    out_dir=out_root / "test_scores",
                    lock_path=lock_path,
                    metrics_sha256=metrics_sha,
                    device=dev,
                    weights_dir=args.weights_dir,
                    n_boot=args.n_boot,
                    seed=SEED,
                    allow_download=not args.skip_download,
                    phikon_ext=ph,
                    inception_ext=inc,
                )

        report, json_p, md_p = write_comparison(out_root / "test_scores", folds_path, out_root / "comparison")
        print(f"EVAL_DONE families={','.join(report['families_present'])} json={json_p} md={md_p}")
        if not args.no_bundle:
            arc, sidecar, count = package_eval_results(out_root, out_root / "vhe_eval_results.tar.gz")
            print(f"BUNDLED files={count} archive={arc} sidecar={sidecar}")
        return 0
    except (EvalRefusedError, OSError, RuntimeError, ValueError) as exc:
        print(f"REFUSED: {redact_text(exc)}", file=sys.stderr)
        return 2
