# vhe-eval

Standalone, zero-extra-dependency evaluation suite for 5-fold cross-validation of unpaired virtual H&E staining across four sibling training repositories (`vhe-proposed`, `vhe-cut`, `vhe-cyclegan`, `vhe-gcgan`).

## What It Evaluates

- **Distributional fidelity**: Patient-balanced and pooled cubic-polynomial KID with leave-one-patient-out jackknife 95% confidence intervals (Student-t critical values, pure NumPy) using:
  - Frozen **Phikon-v2** (`owkin/phikon-v2`, pure-PyTorch 24-layer ViT-L/16, SHA-256 verified)
  - Frozen **Inception-v3** (`torchvision` `IMAGENET1K_V1`)
- **Real H&E floor**: Split-half real H&E vs real H&E baseline KID across patient partitions.
- **Image photometry & stain fidelity (pure NumPy)**:
  - Tissue sharpness ratio (`Laplacian` variance inside adaptive tissue mask)
  - Slide-glass luminance error
  - Beer-Lambert H/E concentration ratio and relative error (`10X` Macenko vectors on eroded tissue masks)
- **Transform equivariance & input alignment (`float32`)**: 10-key stability correlations across `rot90`, `flip`, `shift2`, Gaussian noise (`sigma=4/255`, seed `0`), and fine/coarse input-output luminance bands with Ruifrok H/E/DAB hematoxylin unmixing.
- **Cohort reporting**: Both the full **43-patient** cohort and the **32-patient** subset outside the legacy validation/test split (`OUTSIDE_LEGACY_VALTEST_IDS`), with per-fold metrics, mean +/- SD across folds, and paired jackknife model differences.

## Guarantees

- **Strict validation-based selection**: Baseline families (`cut_matched`, `cyclegan_matched`, `gcgan_matched`) select 1 of 8 candidate checkpoints (`{10250, 20500, 30750, 41000} x {ema, raw}`) by lowest validation Phikon-v2 KID (tie-break: higher step, then `ema`). Proposed milestones are fixed (`step2_start/gen_005000.pt` for `proposed_stage1`, `step3_cons/gen_002000.pt` for `proposed_full`, `step3_match/gen_002000.pt` for `proposed_match`).
- **One-time test lock**: `score_test.py` atomically reserves and locks each `(fold, family)` in `scored_once_eval.json`; re-scoring a completed fold/model is refused. Adding `proposed_match` updated `eval_pkg/constants.py` and therefore `metrics_code_digest()`, so evaluating `proposed_match` alongside other families requires a fresh `--out-dir` rather than mixing with pre-existing results from an older digest.
- **Leakage & provenance checks**: Verifies `10X_full/` and `10X_test/` against `folds_public.json` (neutral IDs `1..43`, zero cross-split overlap of `patient_id`, `image_md5`, or `crop_sha256`), validates SHA-256 manifests, and refuses comparison if `device_type`, `device_name`, `precision`, `torch_version`, or per-fold `data_sha256` differ across runs.
- **Hardware safety**: All GPU forward passes run in `torch.float32`; all `float64` kernel, jackknife, Laplacian, and Beer-Lambert computations run in NumPy `np.float64` (never `float64` tensors on Apple MPS).
- **Exact shared lockfile**: Uses only packages listed in `requirements.lock` (no OpenCV, no SciPy, no Transformers).

## Expected Directory Layout

Place `vhe-eval` alongside the four training repos and unpacked dataset directory:

```text
workspace/
  vhe-proposed/
  vhe-cut/
  vhe-cyclegan/
  vhe-gcgan/
  vhe-eval/
  vhe-data/
    fold_0/
      10X_full/
      10X_test/
      fold_0_ready.json
      fold_0_test_ready.json
    ...
    fold_4/
```

Alternatively, pass `--bundles-dir /path/to/archives` containing `<pkg>_fold<k>_results.tar.gz` and their `.sha256` sidecars.

## Setup

Reuse the shared Python 3.12 virtual environment created from `requirements.lock`:

```bash
python3.12 -m venv ../.venv
source ../.venv/bin/activate
pip install --upgrade pip
pip install -r requirements.lock
```

## Quick Verification

Run the synthetic environment check (no dataset or trained checkpoints required):

```bash
python verify_env.py --synthetic --allow-cpu --skip-download
```

On Apple Silicon GPU or CUDA, omit `--allow-cpu` (and omit `--skip-download` once to fetch and verify Phikon-v2 weights into `./weights/phikon_v2`).

Run unit tests:

```bash
python -m unittest discover -s tests -v
```

## Full 5-Fold Evaluation

Run selection, one-time test scoring, cohort comparison, and lightweight result bundling (`vhe_eval_results.tar.gz`, zero images):

```bash
python evaluate_all.py
```

Or pass paths explicitly:

```bash
python evaluate_all.py --data-dir ../vhe-data --repos-dir .. --out-dir ./eval_results
```

Using packed training result archives instead of live `runs/` directories:

```bash
python evaluate_all.py --data-dir ../vhe-data --bundles-dir ./result_bundles --out-dir ./eval_results
```

## Step-by-Step Commands

1. **Select checkpoint on validation** (or record fixed milestone for `proposed_stage1` / `proposed_full` / `proposed_match`):
   ```bash
   python select_val.py --fold 0 --family cut_matched --data-dir ../vhe-data --repos-dir .. --out-dir ./eval_results
   python select_val.py --fold 0 --family proposed_full --data-dir ../vhe-data --repos-dir .. --out-dir ./eval_results
   python select_val.py --fold 0 --family proposed_match --data-dir ../vhe-data --repos-dir .. --out-dir ./eval_results
   ```
2. **Score held-out test set once**:
   ```bash
   python score_test.py --fold 0 --family cut_matched --data-dir ../vhe-data --out-dir ./eval_results
   ```
3. **Aggregate 5-fold comparison tables & bundle**:
   ```bash
   python compare_models.py --results-dir ./eval_results/test_scores --folds folds_public.json --out-dir ./eval_results/comparison --bundle
   ```
4. **Independent MatchCritic detector audit (validation bank only; refuses `10X_test` paths)**:
   ```bash
   python audit_critic.py --critic ../vhe-proposed/runs/fold_0/step3_match/critic_002000.pt --generator ../vhe-proposed/runs/fold_0/step3_match/gen_002000.pt --bank ../vhe-data/fold_0/10X_full --out ./eval_results/critic_audit_fold0.json
   ```
   Evaluates correspondence sensitivity (not biological correctness) using an independent weighted-gray/gamma/shading renderer, matched sub-pixel resampled headline edits (`elastic_warp`, `rotated_patch`) plus a separate `region_blur_merge` blur-sensitivity probe, tone-jittered round-trip shams with patient cross-fitted 5% clean-FPR thresholds, source-free Laplacian/variance baselines, real-`tho` same-patient wrong-source and contiguous splice localisation, and a unary shortcut audit with patient-cluster bootstrap 95% CIs.

## Outputs

- `eval_results/leak_checks/leak_check_fold<k>.json`
- `eval_results/selections/selected_fold<k>_<family>.json`
- `eval_results/test_scores/scored_once_eval.json`
- `eval_results/test_scores/fold_<k>/test_scores_<family>_fold<k>.json`
- `eval_results/test_scores/fold_<k>/pred_<family>_fold<k>.npz`
- `eval_results/comparison/comparison.json`
- `eval_results/comparison/comparison.md`
- `eval_results/vhe_eval_results.tar.gz` (+ `.sha256`, metrics only, zero images)

## Troubleshooting

| Error | Cause / Action |
|---|---|
| `already scored once` | Test lock prevented re-scoring a finished `(fold, family)`. |
| `environment mismatch` | Models or folds were trained with different device, precision, torch version, or data hash. |
| `cross-split overlap` | Patient ID, image MD5, or crop SHA-256 leaked between `10X_full` and `10X_test`. |
| `Phikon-v2 sha256 mismatch` | Remove corrupted file in `./weights/phikon_v2` and re-download. |
| `inconsistent real/bank/metrics reference` | Do not mix results scored before and after adding `proposed_match` (changed `metrics_code_digest()`); use a fresh `--out-dir`. |
| `expected 8/8 val candidates` | Ensure all 4 milestones x `{ema, raw}` exist in the baseline run directory. |
