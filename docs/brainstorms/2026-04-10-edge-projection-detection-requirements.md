---
date: 2026-04-10
topic: edge-projection-detection
---

# Edge Projection Perforation Detection

## Problem Frame

The current contour-based perforation detector fails on ~16% of 8mm Regular frames (41/257 in the test batch, expected ~560/3500 in a full Diego batch). Root cause: contour detection requires a well-thresholded, closed blob. On overexposed frames the perforation "dissolves" into the bright film base — Otsu finds no bimodal boundary, the contour fragments, and area/solidity filters reject everything. The existing CLAHE + Otsu + adaptive fallback cascade addresses underexposure well but cannot recover overexposed frames where no binary threshold produces a clean closed shape.

Edge projection (the cpixip approach, community gold standard for film scanning) detects perforations from **horizontal brightness transitions** (Sobel gradient peaks) rather than closed contours. It finds the perf boundary as a gradient step — which survives overexposure because the gradient between hole and film base remains detectable even when absolute brightness is uniform.

## Detection Flow After This Change

```
Frame N (all formats)
│
├─ 1. Edge projection (new primary)
│    Sobel-Y → 1D row-mean profile → Gaussian smooth →
│    peak-pair search → sanity check → zone guard
│    If valid centroid found → ACCEPT
│
├─ 2. Contour detection (fallback, only when step 1 fails)
│    Existing CLAHE+Otsu+adaptive pipeline
│    collect_rejections=True only in debug mode
│    If valid contour found → ACCEPT
│
└─ 3. None → debug image (if debug mode) → linear interpolation
```

## Requirements

**Algorithm & Detection**

- R1. Replace the contour-based detector as the **primary** detection method for all three film formats (Super 8, 8mm Regular, Super 16). The edge projection detector runs first on every frame via a single pre-branch block in `detect_perforation()`, before the existing `if film_format in ('8mm', 'super16')` format branch. The same block serves all formats because the ROI is format-agnostic and topmost-pair selection is format-agnostic.
- R2. When edge projection returns no valid centroid for a frame, the existing contour detection pipeline (CLAHE + Otsu + adaptive fallback + `_best_contour()`) runs as a secondary attempt. Only when both methods return nothing is the frame counted as a failed detection and filled by linear interpolation.
- R3. Edge projection operates on the same left-ROI strip used by contour detection (`frame[:, :roi_w]`, `roi_ratio=0.22` default). No new ROI parameters are introduced.
- R4. The projection method:
  1. Convert the ROI to grayscale.
  2. Apply a Sobel operator that differentiates along the y-axis (`cv2.Sobel(gray, cv2.CV_64F, dx=0, dy=1, ksize=3)`) to detect horizontal edges — the top and bottom boundaries of perforation holes produce the strongest horizontal gradient steps.
  3. Take the absolute value and compute the **row-mean** across all columns: `profile = np.mean(np.abs(sobel), axis=1)`. This collapses the 2-D gradient to a 1-D signal (one scalar per row) where peaks correspond to horizontal perf edges.
  4. Smooth the profile with a Gaussian kernel via `np.convolve` (no scipy dependency) with σ = `edge_gauss_sigma`.
- R5. Peak-pair detection: scan the smoothed profile from the top of the ROI inward to find the first row where the signal exceeds `edge_peak_thresh_hi × profile.max()` — this is the **coarse top-edge**. Then scan from the coarse top-edge downward to find the first row where the signal drops below `edge_peak_thresh_lo × profile.max()` — this is the **bottom edge**. Both thresholds are provisional defaults (0.50 and 0.20 respectively); final values are determined during the parameter sweep described in Outstanding Questions. Implementers must handle the no-crossing case explicitly: if no row exceeds `threshold_hi`, or if the signal never drops below `threshold_lo` after the top edge, the search returns no detection (triggering R2 fallback) rather than relying on `np.argmax` over an all-False boolean array (which silently returns index 0).
- R6. The candidate centroid y-coordinate is the midpoint between the top-edge row and the bottom-edge row found in R5. For 8mm Regular and Super 16 (two perforations per frame), this search is run once on the full ROI; it naturally returns the **topmost** peak pair because it scans from the top inward. The bottom perforation is not targeted.
- R7. A detected centroid is accepted only when it passes a **height sanity check**: the detected perforation height (`bottom_edge_row − top_edge_row`) must be between 3% and 35% of the ROI height. Detections outside this range indicate a noise spike or failed peak search and are discarded, triggering the R2 contour fallback.
- R8. After the height sanity check (R7), the detected centroid must also pass the **vertical zone guard** already in the codebase: for 8mm Regular and Super 16, `cy` must be less than 30% of the full frame height. R8 is applied *after* R6 selects the topmost peak pair — it can reject even the topmost result if it lands below the zone threshold (e.g., due to a noise spike masquerading as the topmost edge). Detections failing this guard trigger the R2 fallback. The zone guard is not applied to Super 8 (single centred perf).
- R9. The detected centroid `cx` is the horizontal midpoint of the ROI strip (`roi_w / 2`). Exact horizontal sub-pixel positioning is not required; `target_x` may shift slightly from the current baseline in batches where edge projection handles the majority of frames (see Scope Boundaries). The y-axis anchor (`target_y`) is the primary stabilization axis and the focus of the success criteria.
- R10. All existing parameters (`roi_ratio`, `film_format`, `debug_dir`, `frame_name`) remain unchanged in the `detect_perforation()` signature. Edge projection is an internal implementation change, not an API change.

**Debug & Logging**

- R11. When debug mode is active (`debug_dir` is set) and **both** edge projection and contour fallback fail for a frame, the existing `_save_debug_frame()` annotated JPEG is still written using the rejection list from the contour fallback pass. The contour fallback is run with `collect_rejections=True` **only when edge projection has already failed** — never unconditionally — to avoid wasting compute on the ~84% of frames edge projection handles successfully.

**Parameters**

- R12. Three new keyword parameters are added to `detect_perforation()` with defaults that require no user-facing changes:
  - `edge_gauss_sigma` (float, default 15.0) — Gaussian smoothing σ applied to the row-mean profile.
  - `edge_peak_thresh_hi` (float, default 0.50) — fraction of profile max for the coarse top-edge scan.
  - `edge_peak_thresh_lo` (float, default 0.20) — fraction of profile max for the bottom-edge scan.
  These parameters are not exposed in `src/stabilizer_cli.py` or the Electron UI in this iteration; they are code-level tuning knobs only.

## Success Criteria

- Failed detections on the 257-frame test batch drop from 41 (16.0%) to under 20 (< 8%), **measured after parameter optimisation** (see Outstanding Questions). The default values in R12 are starting points; the benchmark is run with the tuned values.
- No regression on Super 8 or Super 16 formats (no increase in failure rate vs. current baseline on representative batches).
- `target_y` in `stabilization_report.txt` remains within ± 5 px of the current baseline (644.7 px for the test batch), confirming anchor quality is preserved. `target_x` may shift by more than 5 px as a known acceptable side effect of using ROI midpoint as cx (R9).
- Frames previously failing due to overexposure (no valid Otsu threshold) are recovered by edge projection.

## Scope Boundaries

- No changes to the stabilization pass (interpolation, warpAffine, output writing, IQR filter, anchor computation).
- No new CLI arguments or UI controls for edge projection parameters in this iteration.
- No changes to Super 8 or Super 16 contour filter values — the contour fallback path is unchanged.
- No ML / template-matching approach in this iteration.
- `target_x` stability (± 5 px) is explicitly **out of scope** for the success criteria; only `target_y` must remain stable. Horizontal drift is acceptable given the ROI-midpoint cx approach (R9).

## Key Decisions

- **Edge projection as primary, contour as fallback**: Makes the exposure-robust method the default. Contour detection is preserved as a fallback to protect the ~84% of frames that already detect cleanly and as insurance against edge-projection tuning failure.
- **Single pre-branch implementation block**: Edge projection is written once before the format branch in `detect_perforation()`, serving all three formats. The ROI and topmost-pair selection logic are format-agnostic, so per-format duplication is unnecessary.
- **Full-ROI single-pass for multi-perf formats**: Consistent with the existing architecture (topmost valid perf = anchor). Avoids the fragility of vertical splits.
- **All three formats**: Uniform codebase. Contour fallback provides safety net against regressions on Super 8 and Super 16.
- **Sanity check via perf height fraction (R7)**: Format-agnostic — works at any scan resolution without hardcoded pixel thresholds.
- **Vertical zone guard retained (R8)**: Keeps the 30% zone filter already validated in the current codebase; applied after the topmost-peak selection, not as an alternative to it.
- **`np.convolve` for Gaussian smoothing**: No scipy dependency introduced.

## Dependencies / Assumptions

- `numpy` and `cv2` are already project dependencies; `cv2.Sobel` and `np.mean` are available in all versions in use.
- The existing `detect_perforation()` baseline already implements topmost-perf selection for 8mm/super16 (introduced April 2026, replacing the previous h//2 split-band approach), which this change preserves as the search strategy.
- The core physical assumption of the approach: a detectable Sobel gradient exists at the perf boundary even on overexposed frames where binary thresholding fails. This is the community-reported advantage of the cpixip approach but cannot be verified from code alone — it is validated by the success criterion measurement.
- The 257-frame test batch in `EXPORT TEST FRAMES/` serves as the primary regression benchmark.

## Outstanding Questions

### Resolve Before Planning
_(none — all product decisions resolved)_

### Deferred to Planning

- [Affects R12][Needs research] Optimal values for `edge_gauss_sigma`, `edge_peak_thresh_hi`, and `edge_peak_thresh_lo` on Diego's scanner output. Recommend running a parameter sweep on the 257-frame batch, plotting the 1D profile for a sample of currently-failing frames, and inspecting where the peaks land before finalising defaults.
- [Affects R5][Technical] The no-crossing edge case: when `profile.max()` is near zero (all-dark or all-uniform ROI), both threshold values approach zero and the scan may misbehave. Implementers should add an explicit early-return guard: if `profile.max() < epsilon` (suggest epsilon = 1.0 on the float64 Sobel scale), return no detection immediately rather than proceeding with meaningless threshold comparisons.
- [Affects R9][Technical] Whether to use the ROI horizontal midpoint as cx or attempt to find the horizontal perf extent (left/right edges) from the Sobel-X response. The ROI midpoint is the safe default for this iteration; refine only if horizontal drift is observed in output batches.

## Next Steps

→ `/ce:plan` for structured implementation planning
