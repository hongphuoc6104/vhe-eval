import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import re
import tarfile
import uuid

import numpy as np

from eval_pkg.constants import (
    CKPT_KINDS,
    EVAL_LOCK_SCHEMA,
    MATCHED_STEPS,
    MODEL_FAMILIES,
    NUM_FOLDS,
    OUTSIDE_LEGACY_VALTEST_IDS,
    EvalRefusedError,
)

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SECRET_RE = re.compile(r"(?i)(token|authorization|bearer|cookie|secret|password)\s*[:=]\s*\S+")
URL_RE = re.compile(r"https?://\S+")
HEX12_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{12}(?![0-9a-fA-F])")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def redact_text(text):
    s = URL_RE.sub("<url>", str(text))
    s = EMAIL_RE.sub("<email>", s)
    s = SECRET_RE.sub(r"\1=<redacted>", s)
    return HEX12_RE.sub("<id>", s)


def is_finite_number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(float(v))


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def sha256_file(path, chunk_size=4194304):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_bytes_atomic(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.part")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json(path, obj):
    payload = (json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    write_bytes_atomic(path, payload)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_once(path, obj, ignore_keys=("created_utc",)):
    p = Path(path)
    if p.is_file():
        existing = read_json(p)
        a = {k: v for k, v in existing.items() if k not in ignore_keys}
        b = {k: v for k, v in json.loads(json.dumps(obj)).items() if k not in ignore_keys}
        if a != b:
            raise EvalRefusedError(f"existing file has different content: {p.name}")
        return existing
    write_json(p, obj)
    return obj


def write_npz_atomic(path, **arrays):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.part")
    try:
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_sha256_sidecar(path, digest=None):
    p = Path(path)
    d = digest or sha256_file(p)
    sidecar = p.with_name(p.name + ".sha256")
    write_bytes_atomic(sidecar, f"{d}  {p.name}\n".encode("utf-8"))
    return sidecar


def safe_member_name(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise EvalRefusedError("unsafe archive member path")
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or str(p) != name:
        raise EvalRefusedError("unsafe archive member path")
    return name


def safe_extract_tar(archive_path, dest_dir, mode="r:*"):
    dst = Path(dest_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode) as tf:
        members = tf.getmembers()
        for m in members:
            rel_name = m.name
            if rel_name.startswith("./"):
                rel_name = rel_name[2:]
            if not rel_name:
                continue
            safe_member_name(rel_name)
            if m.issym() or m.islnk() or m.isdev():
                raise EvalRefusedError(f"unsupported tar entry type: {m.name}")
            target = (dst / rel_name).resolve()
            if target != dst and dst not in target.parents:
                raise EvalRefusedError(f"tar entry escapes destination: {m.name}")
        for m in members:
            rel_name = m.name[2:] if m.name.startswith("./") else m.name
            if not rel_name:
                continue
            target = (dst / rel_name).resolve()
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                src = tf.extractfile(m)
                if src is not None:
                    write_bytes_atomic(target, src.read())


@contextlib.contextmanager
def file_lock(path):
    lp = Path(f"{path}.lock")
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a+b") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def read_score_lock(path):
    p = Path(path)
    if not p.is_file():
        return {"schema": EVAL_LOCK_SCHEMA, "entries": {}, "history": []}
    data = read_json(p)
    if not isinstance(data.get("entries"), dict) or not isinstance(data.get("history"), list):
        raise EvalRefusedError("corrupted evaluation lock file")
    return data


def reserve_test_slot(lock_path, fold, family, checkpoint_sha256, bank_digest, metrics_sha256):
    key = f"{int(fold)}|{family}"
    item = {
        "fold": int(fold),
        "family": str(family),
        "checkpoint_sha256": str(checkpoint_sha256).lower(),
        "bank_sha256": str(bank_digest).lower(),
        "metrics_sha256": str(metrics_sha256).lower(),
    }
    with file_lock(lock_path):
        ledger = read_score_lock(lock_path)
        prev = ledger["entries"].get(key)
        if prev is not None:
            if prev.get("status") == "scored":
                raise EvalRefusedError(f"fold {fold} {family} was already scored once")
            for k in ("checkpoint_sha256", "bank_sha256", "metrics_sha256"):
                if prev.get(k) != item[k]:
                    raise EvalRefusedError(f"fold {fold} {family} already reserved with different {k}")
            return prev["ticket"]
        ticket = uuid.uuid4().hex
        ledger["entries"][key] = {
            **item,
            "status": "reserved",
            "ticket": ticket,
            "reserved_utc": utc_now(),
        }
        ledger["history"].append({"action": "reserve", "entry": key, "utc": utc_now()})
        write_json(lock_path, ledger)
        return ticket


def mark_test_done(lock_path, fold, family, ticket, result_sha256):
    key = f"{int(fold)}|{family}"
    with file_lock(lock_path):
        ledger = read_score_lock(lock_path)
        prev = ledger["entries"].get(key)
        if prev is None or prev.get("ticket") != ticket:
            raise EvalRefusedError("result ticket does not match active reservation")
        if prev.get("status") == "scored":
            if prev.get("result_sha256") == result_sha256:
                return
            raise EvalRefusedError(f"fold {fold} {family} already finalized with a different result")
        prev["status"] = "scored"
        prev["result_sha256"] = str(result_sha256).lower()
        prev["scored_utc"] = utc_now()
        ledger["history"].append({"action": "done", "entry": key, "utc": utc_now()})
        write_json(lock_path, ledger)


def expected_checkpoints(family):
    info = MODEL_FAMILIES[family]
    if info["fixed_rel"]:
        return {info["fixed_rel"]: None}
    return {f"gen_{step:06d}_{kind}.pt": (step, kind) for step in MATCHED_STEPS for kind in CKPT_KINDS}


def load_fold_info(folds_path):
    data = read_json(folds_path)
    patients = data["patients_10x"]
    if data.get("patient_id_format") == "neutral_int_1_to_43":
        ids_by_key = {str(k): int(k) for k in patients}
        if sorted(ids_by_key.values()) != list(range(1, len(patients) + 1)):
            raise EvalRefusedError("invalid neutral patient IDs in folds_public.json")
    else:
        ordered = sorted(patients.keys())
        ids_by_key = {k: i + 1 for i, k in enumerate(ordered)}
    fold_of = {}
    if len(data.get("folds", [])) != NUM_FOLDS:
        raise EvalRefusedError(f"expected {NUM_FOLDS} folds in folds file")
    for entry in data["folds"]:
        f_idx = int(entry["fold"])
        tr = {ids_by_key[str(k)] for k in entry["train"]}
        va = {ids_by_key[str(k)] for k in entry["val"]}
        te = {ids_by_key[str(k)] for k in entry["test"]}
        if (tr & va) or (tr & te) or (va & te):
            raise EvalRefusedError(f"overlapping train/val/test patients in fold {f_idx}")
        if (tr | va | te) != set(ids_by_key.values()):
            raise EvalRefusedError(f"incomplete patient partition in fold {f_idx}")
        for pid in te:
            if pid in fold_of:
                raise EvalRefusedError(f"patient {pid} appears in multiple test folds")
            fold_of[pid] = f_idx
    if set(fold_of.keys()) != set(ids_by_key.values()):
        raise EvalRefusedError("test folds do not cover all patients")
    has_tho = {ids_by_key[str(k)] for k, v in patients.items() if int(v["tho_unique_frames"]) > 0}
    has_he = {ids_by_key[str(k)] for k, v in patients.items() if int(v["he_unique_frames"]) > 0}
    outside_legacy = {ids_by_key[str(k)] for k, v in patients.items() if v.get("split_original") == "train"}
    if outside_legacy != set(OUTSIDE_LEGACY_VALTEST_IDS):
        raise EvalRefusedError("OUTSIDE_LEGACY_VALTEST_IDS does not match folds file")
    return {
        "fold_of": fold_of,
        "all_patients": set(ids_by_key.values()),
        "has_tho": has_tho,
        "has_he": has_he,
        "outside_legacy": outside_legacy,
        "folds_sha256": sha256_file(folds_path),
        "raw": data,
    }


def metrics_code_digest():
    pkg_dir = Path(__file__).resolve().parent
    entries = {}
    for name in ("constants.py", "generators.py", "extractors.py", "photometry.py", "stats.py", "metrics.py"):
        entries[name] = sha256_file(pkg_dir / name)
    return sha256_json(entries)


def pick_eval_device(device_str="auto", allow_cpu=False):
    import torch

    requested = str(device_str or "auto").strip().lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        if allow_cpu:
            return torch.device("cpu")
        raise EvalRefusedError("no GPU available; pass --allow-cpu for CPU verification")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise EvalRefusedError("CUDA device requested but unavailable")
        return torch.device("cuda")
    if requested == "mps":
        if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
            raise EvalRefusedError("MPS device requested but unavailable")
        return torch.device("mps")
    if requested == "cpu":
        if not allow_cpu:
            raise EvalRefusedError("CPU evaluation requires --allow-cpu")
        return torch.device("cpu")
    raise EvalRefusedError(f"unsupported device: {device_str}")


def device_label(device):
    import torch

    if device.type == "cuda":
        return str(torch.cuda.get_device_name(0))
    if device.type == "mps":
        return "mps"
    return "cpu"


def verify_env_packages(env_spec_path):
    spec = read_json(env_spec_path)
    installed = {}
    mismatches = []
    for pkg, expected in spec.get("packages", {}).items():
        try:
            actual = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            installed[pkg] = None
            mismatches.append(f"{pkg}: missing (expected {expected})")
            continue
        installed[pkg] = actual
        if actual.split("+")[0] != str(expected):
            mismatches.append(f"{pkg}: installed {actual} (expected {expected})")
    return installed, mismatches
