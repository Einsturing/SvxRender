# Visual Baseline (MagicaVoxel vs RT)

## Goal

Create a repeatable A/B baseline so every rendering change can be measured and compared.

The baseline includes:

- fixed camera pose
- fixed model and resolution
- image metrics (assist only): luminance histogram, RGB MSE, edge contrast

## Directory Convention

Put comparison pairs under:

`docs/visual-baseline/cases/<case-name>/`

Required files per case:

- `magicavoxel.png` (reference screenshot)
- `rt.png` (current RT screenshot)

Optional:

- `notes.md` (camera/lighting/export notes)

## Capture Rules

1. Use the same model (for example `8x8x8.vox` -> `8x8x8.svx3`).
2. Use the same camera framing:
   - same orbit angle
   - same distance/FOV
   - same output size (for example `512x512`)
3. Keep a stable environment:
   - fixed RT parameters
   - no random setting changes between captures
4. Save outputs with exact names:
   - `magicavoxel.png`
   - `rt.png`

## Run Comparison

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\compare_screenshots\compare-screenshots.ps1 `
  -MagicPath .\docs\visual-baseline\cases\8x8x8\magicavoxel.png `
  -RtPath .\docs\visual-baseline\cases\8x8x8\rt.png `
  -OutDir .\docs\visual-baseline\results\8x8x8
```

The script outputs:

- `metrics.json`
- `metrics.txt`
- `histogram.csv`

## Metrics Interpretation

- `mse_rgb`: lower is better (0 means identical RGB).
- `rmse_rgb`: lower is better.
- `psnr_db`: higher is better.
- `edge_mean_*`: stronger edge magnitude means stronger contrast/structure.
- `edge_mean_ratio_rt_over_magic`: 1.0 means close structure strength.

Use these as guidance only; final decision is still visual.

## Per-Change Checklist

For each RT rendering change:

1. Update `rt.png` for the same case.
2. Re-run comparison script.
3. Record metric delta in PR/notes:
   - `mse_rgb`
   - `edge_mean_ratio_rt_over_magic`
4. Attach before/after images for manual review.

## Acceptance for Phase A

- A fixed A/B screenshot workflow exists.
- The comparison command can produce numeric metrics every run.
- Results are saved to files so metric history can be tracked.

