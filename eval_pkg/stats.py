import itertools
import math

import numpy as np

from eval_pkg.constants import T_CRIT_975_BY_N
from eval_pkg.io_utils import is_finite_number

Z_CRIT_975 = 1.959963984540054


def t_crit_975(c):
    n = int(c)
    if n < 2:
        raise ValueError("need at least 2 units for Student-t critical value")
    if n in T_CRIT_975_BY_N:
        return float(T_CRIT_975_BY_N[n])
    df = float(n - 1)
    z = Z_CRIT_975
    g1 = (z ** 3 + z) / 4.0
    g2 = (5.0 * z ** 5 + 16.0 * z ** 3 + 3.0 * z) / 96.0
    g3 = (3.0 * z ** 7 + 19.0 * z ** 5 + 17.0 * z ** 3 - 15.0 * z) / 384.0
    return float(z + g1 / df + g2 / (df ** 2) + g3 / (df ** 3))


def compute_blocks(f_pred, f_real, p_pred, p_real, row_chunk=512):
    x = np.asarray(f_pred, dtype=np.float64)
    y = np.asarray(f_real, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or x.shape[1] == 0:
        raise ValueError("invalid feature matrix shapes")
    if len(p_pred) != len(x) or len(p_real) != len(y):
        raise ValueError("patient label length does not match feature rows")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("features contain non-finite values")

    def group(feats, pids):
        arr = np.asarray([int(p) for p in pids])
        order = np.argsort(arr, kind="stable")
        uniq, starts, counts = np.unique(arr[order], return_index=True, return_counts=True)
        if counts.min() < 2:
            raise ValueError("every patient requires at least 2 crops per domain")
        return feats[order], uniq, starts, counts

    x, px, dx, nx = group(x, p_pred)
    y, py, dy, ny = group(y, p_real)
    dim = float(x.shape[1])

    def block_sum(a, da, b, db, drop_diag):
        cols = np.empty((len(a), len(db)), dtype=np.float64)
        for i in range(0, len(a), row_chunk):
            k = (a[i : i + row_chunk] @ b.T / dim + 1.0) ** 3
            if drop_diag:
                r = np.arange(len(k))
                k[r, r + i] = 0.0
            cols[i : i + row_chunk] = np.add.reduceat(k, db, axis=1)
        return np.add.reduceat(cols, da, axis=0)

    return {
        "p_pred": [int(v) for v in px],
        "p_real": [int(v) for v in py],
        "n_pred": nx.astype(np.float64),
        "n_real": ny.astype(np.float64),
        "SA": block_sum(x, dx, x, dx, True),
        "SB": block_sum(y, dy, y, dy, True),
        "SC": block_sum(x, dx, y, dy, False),
    }


def blocks_from_means(raw):
    nt = np.asarray(raw["n_pred"], dtype=np.float64)
    nh = np.asarray(raw["n_real"], dtype=np.float64)
    pids = [int(str(p).removeprefix("BN").removeprefix("P")) for p in raw["patients"]]
    return {
        "p_pred": pids,
        "p_real": list(pids),
        "n_pred": nt,
        "n_real": nh,
        "SA": np.asarray(raw["A"], dtype=np.float64) * (np.outer(nt, nt) - np.diag(nt)),
        "SB": np.asarray(raw["B"], dtype=np.float64) * (np.outer(nh, nh) - np.diag(nh)),
        "SC": np.asarray(raw["C"], dtype=np.float64) * np.outer(nt, nh),
    }


def _select(blocks, patients):
    it = [i for i, p in enumerate(blocks["p_pred"]) if p in patients]
    ih = [i for i, p in enumerate(blocks["p_real"]) if p in patients]
    if not it or not ih:
        raise ValueError("empty patient subset in one domain")
    return it, ih


def kid_balanced(blocks, patients):
    it, ih = _select(blocks, patients)
    nt, nh = blocks["n_pred"][it], blocks["n_real"][ih]
    a = blocks["SA"][np.ix_(it, it)] / (np.outer(nt, nt) - np.diag(nt))
    b = blocks["SB"][np.ix_(ih, ih)] / (np.outer(nh, nh) - np.diag(nh))
    c = blocks["SC"][np.ix_(it, ih)] / np.outer(nt, nh)
    return float(a.mean() + b.mean() - 2.0 * c.mean())


def kid_pooled(blocks, patients):
    it, ih = _select(blocks, patients)
    n, m = blocks["n_pred"][it].sum(), blocks["n_real"][ih].sum()
    a = blocks["SA"][np.ix_(it, it)].sum() / (n * (n - 1.0))
    b = blocks["SB"][np.ix_(ih, ih)].sum() / (m * (m - 1.0))
    return float(a + b - 2.0 * blocks["SC"][np.ix_(it, ih)].sum() / (n * m))


def real_he_floor(blocks, patients, max_exact=5000, n_samples=2000, seed=2026):
    ih = [i for i, p in enumerate(blocks["p_real"]) if p in patients]
    nh = blocks["n_real"][ih]
    b = blocks["SB"][np.ix_(ih, ih)] / (np.outer(nh, nh) - np.diag(nh))
    c = len(ih)
    if c < 4:
        return None
    half = c // 2
    if math.comb(c, half) <= 2 * max_exact:
        method = "exact"
        if c % 2 == 0:
            splits = [(0,) + tail for tail in itertools.combinations(range(1, c), half - 1)]
        else:
            splits = list(itertools.combinations(range(c), half))
    else:
        method = "sampled"
        rng = np.random.default_rng(seed)
        splits = [tuple(rng.permutation(c)[:half]) for _ in range(n_samples)]
    vals = []
    for grp in splits:
        w = np.full(c, -1.0 / (c - half), dtype=np.float64)
        w[list(grp)] = 1.0 / half
        vals.append(float(w @ b @ w))
    return {
        "method": method,
        "n_splits": len(vals),
        "median": float(np.median(vals)),
        "mean": float(np.mean(vals)),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def jackknife(fn, units, t=None):
    items = sorted(units)
    c = len(items)
    if c < 2:
        raise ValueError("need at least 2 patients for jackknife")
    full = frozenset(items)
    est = float(fn(full))
    lopo = np.asarray([fn(full - {u}) for u in items], dtype=np.float64)
    if not (math.isfinite(est) and np.isfinite(lopo).all()):
        raise ValueError("jackknife encountered non-finite value")
    se = float(math.sqrt((c - 1.0) / c * float(((lopo - lopo.mean()) ** 2).sum())))
    crit = t_crit_975(c) if t is None else float(t)
    return {
        "value": est,
        "se_jack": se,
        "ci_low": est - crit * se,
        "ci_high": est + crit * se,
        "t_crit": crit,
        "n_patients": c,
    }


def mean_sd(values):
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return {
        "mean": float(np.mean(v)) if v else None,
        "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
        "n": len(v),
    }


def group_by_patient(values, patient_ids, cond=None):
    out = {}
    for i, (v, p) in enumerate(zip(values, patient_ids, strict=True)):
        if is_finite_number(v) and (cond is None or cond[i]):
            out.setdefault(int(p), []).append(float(v))
    return out


def image_tables(records, patient_ids):
    return {
        "lap": group_by_patient([r["lap_tis"] for r in records], patient_ids),
        "glass": group_by_patient(
            [r["glass_luma"] for r in records],
            patient_ids,
            [int(r["glass_px"]) >= 1000 for r in records],
        ),
        "he": group_by_patient([r["he_ratio"] for r in records], patient_ids),
    }


def patient_medians(tables):
    return {k: {p: float(np.median(v)) for p, v in d.items()} for k, d in tables.items()}


def paired_means(pred_map, real_map, patients, paired):
    pt = {p for p in pred_map if p in patients}
    ph = {p for p in real_map if p in patients}
    if paired:
        pt = ph = pt & ph
    if not pt or not ph:
        raise ValueError("insufficient patients for paired mean")
    return float(np.mean([pred_map[p] for p in sorted(pt)])), float(np.mean([real_map[p] for p in sorted(ph)]))


def sharpness_ratio(pred_map, real_map, patients, paired):
    a, b = paired_means(pred_map, real_map, patients, paired)
    return a / b


def abs_diff(pred_map, real_map, patients, paired):
    a, b = paired_means(pred_map, real_map, patients, paired)
    return abs(a - b)


def rel_diff(pred_map, real_map, patients, paired):
    a, b = paired_means(pred_map, real_map, patients, paired)
    return abs(a - b) / max(b, 1e-6)


def patient_mean(values_by_patient, patients):
    vals = [values_by_patient[p] for p in sorted(values_by_patient) if p in patients]
    if not vals:
        raise ValueError("insufficient patients for mean")
    return float(np.mean(vals))


def _pooled_values(tables, key, patients):
    out = []
    for p in sorted(tables[key]):
        if p in patients:
            out.extend(tables[key][p])
    return out


def pooled_sharpness(pred_tables, real_tables, patients):
    a = _pooled_values(pred_tables, "lap", patients)
    b = _pooled_values(real_tables, "lap", patients)
    if not a or not b:
        return None
    mb = float(np.median(b))
    return float(np.median(a) / mb) if mb > 0.0 else None


def pooled_glass_err(pred_tables, real_tables, patients):
    a = _pooled_values(pred_tables, "glass", patients)
    b = _pooled_values(real_tables, "glass", patients)
    if not a or not b:
        return None
    return float(abs(float(np.median(a)) - float(np.median(b))))


def pooled_he_ratio(pred_tables, real_tables, patients):
    a = _pooled_values(pred_tables, "he", patients)
    b = _pooled_values(real_tables, "he", patients)
    if not a or not b:
        return None
    ma = float(np.median(a))
    mb = float(np.median(b))
    return ma, mb, float(abs(ma - mb) / max(mb, 1e-6))
