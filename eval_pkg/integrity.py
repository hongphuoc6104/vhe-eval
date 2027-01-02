import hashlib
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

import numpy as np

from eval_pkg.constants import (
    CROP_SIZE,
    LEAK_CERT_SCHEMA,
    MODEL_FAMILIES,
    NUM_FOLDS,
    PACKAGES,
    SEED,
    TEST_BANK_FILES,
    TRAINVAL_BANK_FILES,
    TRAINVAL_BANK_OPTIONAL,
    EvalRefusedError,
)
from eval_pkg.io_utils import (
    expected_checkpoints,
    load_fold_info,
    read_json,
    safe_member_name,
    sha256_file,
    sha256_json,
    utc_now,
    write_json_once,
)

HEX12_ONLY_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{12}(?![0-9a-fA-F])")
ARCHIVE_NAME_RE = re.compile(r"^(vhe-[a-z]+)_fold([0-4])_(?:results|ket_qua)\.tar\.gz$")


def _digest_entries(entries):
    text = "".join(f"{name}\0{value}\n" for name, value in sorted(entries.items()))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_trainval_data_hash(fold_dir, fold):
    root = Path(fold_dir)
    ready_path = root / f"fold_{fold}_ready.json"
    if ready_path.is_file():
        ready = read_json(ready_path)
        return _digest_entries(ready["files"])
    entries = {
        rel: sha256_file(root / rel)
        for rel in (*TRAINVAL_BANK_FILES, *TRAINVAL_BANK_OPTIONAL)
        if (root / rel).is_file()
    }
    missing = [rel for rel in TRAINVAL_BANK_FILES if rel not in entries]
    if missing:
        raise EvalRefusedError(f"missing train/val files in fold {fold}: {missing}")
    return _digest_entries(entries)


def _check_no_hex12_patient_hash(records, label):
    for idx, rec in enumerate(records):
        if "patient_hash" in rec:
            raise EvalRefusedError(f"{label} record {idx} contains forbidden patient_hash key")
        pid = rec.get("patient_id")
        if type(pid) is not int or not (1 <= pid <= 43):
            raise EvalRefusedError(f"{label} record {idx} has invalid neutral patient_id: {pid!r}")


def _verify_split_records(npy_path, rec_path, allowed_pids, expected_crop, label):
    arr = np.load(str(npy_path), mmap_mode="r")
    if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[3] != 3:
        raise EvalRefusedError(f"{label}: invalid array dtype or shape {arr.shape}")
    if expected_crop is not None and arr.shape[1:3] != (expected_crop, expected_crop):
        raise EvalRefusedError(f"{label}: expected crop {expected_crop}, got {arr.shape[1:3]}")
    records = read_json(rec_path)
    if not isinstance(records, list) or len(records) != len(arr):
        raise EvalRefusedError(f"{label}: record count does not match array length")
    _check_no_hex12_patient_hash(records, label)
    pids = set()
    md5s = set()
    crop_shas = set()
    for rec in records:
        pids.add(int(rec["patient_id"]))
        if rec.get("image_md5"):
            md5s.add(str(rec["image_md5"]))
        if rec.get("crop_sha256"):
            crop_shas.add(str(rec["crop_sha256"]))
    bad = pids - set(allowed_pids)
    if bad:
        raise EvalRefusedError(f"{label}: patient IDs outside assigned split: {sorted(bad)[:5]}")
    return pids, md5s, crop_shas, [int(rec["patient_id"]) for rec in records]


def _verify_ready_file(fold_dir, ready_name, required_files):
    ready_path = Path(fold_dir) / ready_name
    if not ready_path.is_file():
        return None
    ready = read_json(ready_path)
    files = ready.get("files")
    if not isinstance(files, dict):
        raise EvalRefusedError(f"{ready_name} is missing files map")
    for rel in required_files:
        if rel not in files:
            raise EvalRefusedError(f"{ready_name} is missing entry for {rel}")
        fp = Path(fold_dir) / rel
        if not fp.is_file():
            raise EvalRefusedError(f"missing data file listed in {ready_name}: {rel}")
        if sha256_file(fp) != files[rel]:
            raise EvalRefusedError(f"sha256 mismatch for {rel} against {ready_name}")
    for rel, expected in files.items():
        fp = Path(fold_dir) / rel
        if fp.is_file() and sha256_file(fp) != expected:
            raise EvalRefusedError(f"sha256 mismatch for {rel} against {ready_name}")
    return ready


def verify_fold_data(data_dir, fold, folds_path, expected_crop=CROP_SIZE):
    fold_dir = Path(data_dir) / f"fold_{fold}"
    if not fold_dir.is_dir():
        raise EvalRefusedError(f"missing fold directory: {fold_dir}")
    info = load_fold_info(folds_path)
    f_entry = info["raw"]["folds"][int(fold)]
    allowed = {
        "train": set(int(x) for x in f_entry["train"]),
        "val": set(int(x) for x in f_entry["val"]),
        "test": set(int(x) for x in f_entry["test"]),
    }
    for rel in (*TRAINVAL_BANK_FILES, *TEST_BANK_FILES):
        if not (fold_dir / rel).is_file():
            raise EvalRefusedError(f"missing required dataset file: fold_{fold}/{rel}")
    _verify_ready_file(fold_dir, f"fold_{fold}_ready.json", TRAINVAL_BANK_FILES)
    _verify_ready_file(fold_dir, f"fold_{fold}_test_ready.json", TEST_BANK_FILES)

    split_sets = {}
    for split, prefix in (("train", "10X_full/train"), ("val", "10X_full/val"), ("test", "10X_test/test")):
        p_all, m_all, c_all = set(), set(), set()
        per_dom = {}
        for dom in ("tho", "he"):
            p, m, c, pid_list = _verify_split_records(
                fold_dir / f"{prefix}_{dom}.npy",
                fold_dir / f"{prefix}_{dom}_records.json",
                allowed[split],
                expected_crop,
                f"fold_{fold}/{split}_{dom}",
            )
            p_all |= p
            m_all |= m
            c_all |= c
            per_dom[dom] = pid_list
        split_sets[split] = {"pids": p_all, "md5s": m_all, "crops": c_all, "dom_pids": per_dom}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_sets[a]["pids"] & split_sets[b]["pids"]:
            raise EvalRefusedError(f"cross-split overlap in patient_id between {a} and {b} (fold {fold})")
        if split_sets[a]["md5s"] & split_sets[b]["md5s"]:
            raise EvalRefusedError(f"cross-split overlap in image_md5 between {a} and {b} (fold {fold})")
        if split_sets[a]["crops"] & split_sets[b]["crops"]:
            raise EvalRefusedError(f"cross-split overlap in crop_sha256 between {a} and {b} (fold {fold})")

    pid_file = fold_dir / "10X_test/test_patient_ids.json"
    pid_text = pid_file.read_text(encoding="utf-8")
    if HEX12_ONLY_RE.search(pid_text):
        raise EvalRefusedError(f"fold_{fold}/10X_test/test_patient_ids.json contains 12-hex hash")
    pid_data = read_json(pid_file)
    for dom in ("tho", "he"):
        ids = [int(x) for x in pid_data[dom]]
        if ids != split_sets["test"]["dom_pids"][dom]:
            raise EvalRefusedError(f"fold_{fold} test_patient_ids.json does not match test_{dom}_records.json")
    if (fold_dir / "10X_test/test_patient_hashes.json").exists():
        raise EvalRefusedError(f"fold_{fold}/10X_test contains forbidden test_patient_hashes.json")

    bank_hashes = {
        rel: sha256_file(fold_dir / rel)
        for rel in (*TRAINVAL_BANK_FILES, *TRAINVAL_BANK_OPTIONAL, *TEST_BANK_FILES)
        if (fold_dir / rel).is_file()
    }
    return {
        "schema": LEAK_CERT_SCHEMA,
        "valid": True,
        "fold": int(fold),
        "folds_sha256": info["folds_sha256"],
        "data_sha256": compute_trainval_data_hash(fold_dir, fold),
        "test_bank_sha256": {rel: bank_hashes[rel] for rel in TEST_BANK_FILES},
        "val_bank_sha256": {
            "val_tho.npy": bank_hashes["10X_full/val_tho.npy"],
            "val_he.npy": bank_hashes["10X_full/val_he.npy"],
        },
        "files": bank_hashes,
        "created_utc": utc_now(),
    }


def write_or_load_leak_cert(data_dir, fold, folds_path, cert_dir, expected_crop=CROP_SIZE):
    cert_path = Path(cert_dir) / f"leak_check_fold{int(fold)}.json"
    cert = verify_fold_data(data_dir, fold, folds_path, expected_crop=expected_crop)
    return write_json_once(cert_path, cert), cert_path


def _collect_dicts(root):
    out = []
    if isinstance(root, dict):
        out.append(root)
        for k in ("device", "hardware", "environment", "env", "runtime", "device_info", "machine"):
            v = root.get(k)
            if isinstance(v, dict):
                out.append(v)
    return out


def _collect_values(dicts, keys):
    vals = []
    for d in dicts:
        for k in keys:
            v = d.get(k)
            if v not in (None, "", {}) and not isinstance(v, dict):
                vals.append(v)
    return vals


def extract_train_env(manifest, done=None, verify_json=None, allow_cpu=False):
    sources = _collect_dicts(manifest) + _collect_dicts(done)
    if isinstance(verify_json, dict):
        steps = verify_json.get("steps") if isinstance(verify_json.get("steps"), dict) else {}
        env_step = steps.get("env_check")
        if isinstance(env_step, dict):
            sources += _collect_dicts(env_step)
            if isinstance(env_step.get("gpu"), dict):
                sources.append(env_step["gpu"])
    dev_types = []
    for v in _collect_values(sources, ("device_type", "device", "type")):
        if not isinstance(v, str):
            raise EvalRefusedError("invalid device type in run_manifest.json")
        dev_types.append(v.split(":")[0].strip().lower())
    if not dev_types:
        raise EvalRefusedError("run_manifest.json is missing device type")
    if len(set(dev_types)) > 1:
        raise EvalRefusedError(f"inconsistent device types in run metadata: {sorted(set(dev_types))}")
    dev_type = dev_types[0]
    allowed_devices = ("mps", "cuda", "cpu") if allow_cpu else ("mps", "cuda")
    if dev_type not in allowed_devices:
        raise EvalRefusedError(f"disallowed training device: {dev_type}")

    prec_sources = [manifest, manifest.get("protocol_settings") if isinstance(manifest, dict) else None, done] + sources
    precs = [str(v).strip().lower() for v in _collect_values([d for d in prec_sources if isinstance(d, dict)], ("precision",))]
    if not precs:
        raise EvalRefusedError("run_manifest.json is missing precision")
    if len(set(precs)) > 1:
        raise EvalRefusedError(f"inconsistent precision values in run metadata: {sorted(set(precs))}")
    precision = precs[0]

    names = [str(v).strip() for v in _collect_values(sources, ("device_name", "gpu_name")) if isinstance(v, str) and str(v).strip()]
    if not names:
        names = [str(v).strip() for v in _collect_values(sources, ("chip", "name")) if isinstance(v, str) and str(v).strip()]
    if len(set(names)) > 1:
        raise EvalRefusedError(f"inconsistent device names in run metadata: {sorted(set(names))}")
    device_name = names[0] if names else dev_type

    torches = [str(v).strip() for v in _collect_values(sources, ("torch_version", "torch")) if isinstance(v, str) and str(v).strip()]
    env_dict = manifest.get("environment") if isinstance(manifest, dict) else None
    if isinstance(env_dict, dict) and isinstance(env_dict.get("packages"), dict):
        pkg_torch = env_dict["packages"].get("torch")
        if pkg_torch:
            torches.append(str(pkg_torch).strip())
    if len(set(torches)) > 1:
        raise EvalRefusedError(f"inconsistent torch versions in run metadata: {sorted(set(torches))}")
    torch_version = torches[0] if torches else None

    for d in sources:
        for k in ("mps_fallback", "mps_fallback_enabled"):
            val = d.get(k)
            if val is not None:
                is_on = val if isinstance(val, bool) else (val != 0 if isinstance(val, (int, float)) else str(val).strip().lower() not in ("", "0", "false", "no"))
                if is_on:
                    raise EvalRefusedError("training run enabled MPS CPU fallback")
    return {
        "device_type": dev_type,
        "device_name": device_name,
        "precision": precision,
        "torch_version": torch_version,
    }


def require_same_environment(records):
    items = list(records)
    if len(items) < 2:
        return
    checks = (
        ("device", lambda r: (r["train_env"]["device_type"], r["train_env"]["device_name"])),
        ("precision", lambda r: r["train_env"]["precision"]),
        ("torch_version", lambda r: r["train_env"]["torch_version"]),
    )
    for label, fn in checks:
        seen = {fn(r) for r in items}
        if len(seen) > 1:
            raise EvalRefusedError(f"environment mismatch across runs ({label}): {sorted(str(x) for x in seen)}")
    lock_vals = {r.get("lock_sha256") for r in items if r.get("lock_sha256") is not None}
    if len(lock_vals) > 1:
        raise EvalRefusedError("environment mismatch across runs (lock_sha256)")
    by_fold = {}
    for r in items:
        f = r.get("fold")
        ds = r.get("data_sha256")
        if f is not None and ds is not None:
            by_fold.setdefault(int(f), set()).add(str(ds))
    for f, vals in sorted(by_fold.items()):
        if len(vals) > 1:
            raise EvalRefusedError(f"environment mismatch across runs (data_sha256 on fold {f})")


def _parse_sha_sums(text):
    out = {}
    for line in text.splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not m or m.group(2) in out:
            raise EvalRefusedError("invalid SHA256SUMS.txt format in bundle")
        out[m.group(2)] = m.group(1)
    return out


def stage_bundle_archive(archive_path, stage_dir, expected_package=None, expected_fold=None):
    arc = Path(archive_path)
    m = ARCHIVE_NAME_RE.fullmatch(arc.name)
    if not m or m.group(1) not in PACKAGES:
        raise EvalRefusedError(f"invalid result archive name: {arc.name}")
    pkg, fold = m.group(1), int(m.group(2))
    if expected_package is not None and pkg != expected_package:
        raise EvalRefusedError(f"archive package {pkg} does not match expected {expected_package}")
    if expected_fold is not None and fold != int(expected_fold):
        raise EvalRefusedError(f"archive fold {fold} does not match expected {expected_fold}")
    sidecar = arc.with_name(arc.name + ".sha256")
    if not sidecar.is_file():
        raise EvalRefusedError(f"missing sha256 sidecar for {arc.name}")
    digest = sha256_file(arc)
    if sidecar.read_text(encoding="utf-8").split()[:1] != [digest]:
        raise EvalRefusedError(f"sha256 sidecar mismatch for {arc.name}")
    dest = Path(stage_dir) / pkg / f"fold_{fold}"
    if (dest / "run_manifest.json").is_file() and (dest / "TRAIN_DONE.json").is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arc, "r:gz") as tf:
        members = tf.getmembers()
        if any(not mem.isfile() for mem in members):
            raise EvalRefusedError("bundle archive contains non-regular file entry")
        names = [safe_member_name(mem.name) for mem in members]
        if len(set(names)) != len(names):
            raise EvalRefusedError("bundle archive contains duplicate member names")
        if not {"SHA256SUMS.txt", "bundle_manifest.json"} <= set(names):
            raise EvalRefusedError("bundle archive missing manifest or SHA256SUMS.txt")
        bundle = read_json_bytes(tf.extractfile("bundle_manifest.json").read())
        sums = _parse_sha_sums(tf.extractfile("SHA256SUMS.txt").read().decode("utf-8"))
        file_map = {safe_member_name(item["path"]): item for item in bundle["files"]}
        if len(file_map) != len(bundle["files"]) or bundle.get("file_count") != len(file_map):
            raise EvalRefusedError("bundle manifest file count mismatch")
        content_names = set(names) - {"SHA256SUMS.txt", "bundle_manifest.json"}
        if content_names != set(file_map.keys()):
            raise EvalRefusedError("bundle archive entries do not match bundle_manifest.json")
        if {k: v["sha256"] for k, v in file_map.items()} != sums:
            raise EvalRefusedError("bundle manifest checksums do not match SHA256SUMS.txt")
        tmp = Path(tempfile.mkdtemp(prefix=f".stage_{fold}_", dir=dest.parent))
        try:
            for mem in members:
                if mem.name not in file_map:
                    continue
                target = tmp / mem.name
                target.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                n = 0
                with tf.extractfile(mem) as src, target.open("wb") as out:
                    for chunk in iter(lambda: src.read(4194304), b""):
                        h.update(chunk)
                        n += len(chunk)
                        out.write(chunk)
                if h.hexdigest() != file_map[mem.name]["sha256"] or n != int(file_map[mem.name]["size_bytes"]):
                    raise EvalRefusedError(f"bundle entry checksum mismatch: {mem.name}")
            src_fold = tmp / f"fold_{fold}"
            if not (src_fold / "run_manifest.json").is_file() or not (src_fold / "TRAIN_DONE.json").is_file():
                raise EvalRefusedError("bundle missing run_manifest.json or TRAIN_DONE.json")
            if dest.exists():
                shutil.rmtree(dest)
            src_fold.replace(dest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return dest


def read_json_bytes(raw):
    import json

    return json.loads(raw.decode("utf-8"))


def resolve_run_dir(package, fold, repos_dir=None, bundles_dir=None, stage_dir=None):
    if bundles_dir is not None:
        bdir = Path(bundles_dir)
        for suffix in ("results", "ket_qua"):
            arc = bdir / f"{package}_fold{int(fold)}_{suffix}.tar.gz"
            if arc.is_file():
                if stage_dir is None:
                    raise EvalRefusedError("stage_dir is required when reading bundles")
                return stage_bundle_archive(arc, stage_dir, expected_package=package, expected_fold=fold)
        raise EvalRefusedError(f"missing bundle archive for {package} fold {fold} in {bdir}")
    if repos_dir is None:
        repos_dir = Path(__file__).resolve().parent.parent.parent
    run_dir = Path(repos_dir) / package / "runs" / f"fold_{int(fold)}"
    if not run_dir.is_dir():
        raise EvalRefusedError(f"missing run directory: {run_dir}")
    return run_dir


def verify_run_provenance(
    run_dir,
    family,
    fold,
    expected_data_sha256=None,
    env_spec_path=None,
    allow_cpu=False,
    allow_version_mismatch=False,
):
    info = MODEL_FAMILIES[family]
    pkg = info["package"]
    rdir = Path(run_dir)
    man_path = rdir / "run_manifest.json"
    done_path = rdir / "TRAIN_DONE.json"
    if not man_path.is_file() or not done_path.is_file():
        raise EvalRefusedError(f"missing run_manifest.json or TRAIN_DONE.json in {rdir}")
    manifest = read_json(man_path)
    done = read_json(done_path)
    expected_family = info["manifest_family"]
    for label, doc in (("run_manifest.json", manifest), ("TRAIN_DONE.json", done)):
        if doc.get("package_name") != pkg:
            raise EvalRefusedError(f"{label} package_name mismatch for {pkg}")
        if doc.get("model_family") != expected_family:
            raise EvalRefusedError(f"{label} model_family mismatch for {expected_family}")
        if int(doc.get("fold", -1)) != int(fold):
            raise EvalRefusedError(f"{label} fold mismatch (expected {fold})")
        if int(doc.get("seed", -1)) != SEED + int(fold):
            raise EvalRefusedError(f"{label} seed mismatch (expected {SEED + int(fold)})")
        if doc.get("allow_cpu_test") is True:
            raise EvalRefusedError(f"{label} indicates a CPU test run")
    proto = manifest.get("protocol_settings")
    if not isinstance(proto, dict):
        raise EvalRefusedError("run_manifest.json missing protocol_settings")
    if proto.get("test_only") or proto.get("test_overrides"):
        raise EvalRefusedError("run_manifest.json indicates synthetic test overrides")
    if manifest.get("data_sha256") != done.get("data_sha256"):
        raise EvalRefusedError("data_sha256 mismatch between run_manifest.json and TRAIN_DONE.json")
    if expected_data_sha256 is not None and manifest.get("data_sha256") != expected_data_sha256:
        raise EvalRefusedError(f"data_sha256 mismatch for fold {fold} {family}")
    if manifest.get("code_sha256") != done.get("code_sha256"):
        raise EvalRefusedError("code_sha256 mismatch between run_manifest.json and TRAIN_DONE.json")
    if (
        type(done.get("total_steps")) is not int
        or type(done.get("final_step")) is not int
        or done["total_steps"] <= 0
        or done["final_step"] != done["total_steps"]
    ):
        raise EvalRefusedError(f"incomplete training run for {family} fold {fold}")
    if env_spec_path is not None and not allow_version_mismatch:
        spec = read_json(env_spec_path)
        env_spec_sha = sha256_file(env_spec_path)
        if manifest.get("env_spec_sha256") is not None and manifest.get("env_spec_sha256") != env_spec_sha:
            raise EvalRefusedError(f"env_spec_sha256 mismatch for {family} fold {fold}")
        pkgs = (manifest.get("environment") or {}).get("packages")
        if isinstance(pkgs, dict):
            for name, want in spec.get("packages", {}).items():
                got = pkgs.get(name)
                if got is not None and str(got).split("+")[0] != str(want):
                    raise EvalRefusedError(f"package version mismatch for {name}: got {got}, expected {want}")

    verify_json = None
    for cand in (rdir / "verify_env.json", rdir.parent / "logs" / "verify_env.json"):
        if cand.is_file():
            verify_json = read_json(cand)
            break
    train_env = extract_train_env(manifest, done, verify_json=verify_json, allow_cpu=allow_cpu)

    ckpt_map = expected_checkpoints(family)
    ckpts = []
    for rel, step_kind in ckpt_map.items():
        cp = rdir / rel
        if not cp.is_file():
            if family == "proposed_match":
                raise EvalRefusedError(
                    f"missing expected checkpoint: {family} fold {fold} {rel} "
                    f"(run {rdir} has no step3_match output from an older or incomplete vhe-proposed run; "
                    f"finish step3_match training or pass --families without proposed_match)"
                )
            raise EvalRefusedError(f"missing expected checkpoint: {family} fold {fold} {rel}")
        ckpts.append(
            {
                "name": rel,
                "step": step_kind[0] if step_kind else info["fixed_step"],
                "kind": step_kind[1] if step_kind else "fixed",
                "path": str(cp.resolve()),
                "sha256": sha256_file(cp),
            }
        )
    shas = [c["sha256"] for c in ckpts]
    if len(set(shas)) != len(shas):
        raise EvalRefusedError(f"duplicate checkpoint contents found for {family} fold {fold}")

    return {
        "package_name": pkg,
        "family": family,
        "arch": info["arch"],
        "fold": int(fold),
        "seed": SEED + int(fold),
        "data_sha256": str(manifest["data_sha256"]),
        "code_sha256": str(manifest["code_sha256"]),
        "train_env": train_env,
        "checkpoints": ckpts,
        "protocol_sha256": sha256_json(proto),
    }


def list_all_folds():
    return list(range(NUM_FOLDS))
