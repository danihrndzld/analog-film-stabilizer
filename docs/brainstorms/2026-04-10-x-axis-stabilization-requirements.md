---
date: 2026-04-10
topic: x-axis-stabilization
---

# X-Axis Stabilization: Fix EP Fallback cx + IQR Filter on X

## Problem Frame

The Y-axis stabilization is solved (0 failed detections, target_y=643.197px). The X-axis has two root causes of horizontal jitter:

1. **EP fallback cx=446 (dominant):** The edge-projection fallback fires on 42/257 frames (overexposed frames where contour detection fails). It returns `cx = roi_w / 2 = 446px` — a hardcoded placeholder that is 114px away from the real perf position (~560px). Every one of these 42 frames receives a wrong 114px horizontal correction, producing visible horizontal jumps in the output.

2. **target_x contamination:** The batch anchor `target_x` is computed as the median of ALL detected cx values, including the 42 EP frames' fixed 446px. This pulls the anchor off the true perf position.

3. **No X outlier rejection:** The existing IQR filter rejects outlier Y positions before computing `target_y`, but applies no equivalent filter to X positions. Bad contour detections with outlier cx values (e.g., cx=380 from a partial detection) are not caught before they influence `target_x` or produce wrong per-frame corrections.

The fix has two parts: stop EP frames from contributing a wrong cx (fix the source), and add IQR rejection on X to catch any remaining outlier cx values (defensive filter).

## Verified Codebase State

- **`_detect_by_edge_projection()`** (line 377): currently returns `(float(roi_w / 2.0), float(cy))` — cx is synthetic, cy is real.
- **IQR filter** (`stabilize_folder()`, lines 641–656): filters only on `p[1]` (Y); EP frames' cx=446 survives to `target_x`.
- **`target_x`** (line 655): `np.median([p[0] for p in valid])` — includes all Y-filtered frames including EP frames.
- **Interpolation** (lines 660–665): uses `np.isfinite()` + `np.interp()` to fill `nan` values — this mechanism already handles `float('nan')` in the xs array at no additional cost.
- **`moving_average()`**: defined but not called in `stabilize_folder()` — no temporal smoothing is currently applied to either axis.

## Requirements

**EP Fallback X Fix**

- R1. When the edge-projection fallback detects a perforation, its cy value (the real gradient-derived vertical position) is preserved and used for Y stabilization exactly as today. Its cx value is treated as unknown — EP frames do not contribute a synthetic cx value to X stabilization.
- R2. EP frames' unknown cx positions are filled by linear interpolation from the nearest contour-detected neighbors, using the same `np.interp` mechanism already applied to fully-failed detections. Note: `np.interp` constant-fills (clamps) for EP frames at the very start or end of a batch that have no contour-detected neighbor on one side — this is acceptable and consistent with how Y handles boundary failures.
- R3. The `target_x` batch anchor is computed only from frames with a real (contour-detected) cx value. EP frames are excluded from the cx distribution used to compute `target_x`. The computation must use `np.nanmedian` (not the current `np.median`) so that any NaN cx values from EP frames are automatically excluded without a separate filter pass.

**IQR Filter Extended to X**

- R4. Before computing `target_x`, apply IQR outlier rejection to the distribution of valid cx values (excluding EP frames per R3). The percentile computation must use `np.nanpercentile` to handle any NaN cx values correctly — `np.percentile` on NaN-containing input silently returns NaN bounds, which would make the filter a no-op. Frames whose cx falls outside `[Q1 - 1.5·IQR, Q3 + 1.5·IQR]` have their cx treated as unknown and filled by interpolation. Their cy is not affected — Y stabilization for those frames is unchanged.
- R5. The IQR rejection on X is independent from the Y rejection: a frame may be an X outlier without being a Y outlier and vice versa. Both filters run before computing their respective anchors.
- R6. When X IQR rejects any frames, a log line is emitted (matching the style of the existing Y IQR log): `"IQR X: descartados N anclas atípicas (fuera de [lo, hi] px)"`.

**Unchanged Behavior**

- R7. Y stabilization is unaffected: EP frames' cy values continue to be used for Y detection. Y IQR, target_y computation, and per-frame dy corrections are unchanged.
- R8. Frames that fail both contour and EP detection (return `None`) continue to be treated as fully failed — both cx and cy are interpolated, same as today. `failed_detections` in `stabilization_report.txt` continues to count only fully-failed frames (return `None`). EP frames are not counted as failures — their Y detection succeeded and X is filled from neighbors.
- R9. No new CLI flags, UI controls, or user-facing parameters are introduced. This is an internal correction only.
- R10. The `detect_perforation()` return type contract — `(cx, cy)` or `None` — is preserved for all callers (CLI, preview, Electron). The change is in how `stabilize_folder()` interprets the EP-originated cx value.
- R11. The `manual_anchor` path in `stabilize_folder()` bypasses `target_x`/`target_y` computation. However, per-frame dx still uses the raw `per_frame[i]` cx values, so EP frames' synthetic cx must be replaced by interpolation regardless of whether a manual anchor is active. The interpolation step (R2) runs unconditionally, before the warpAffine loop.

## Detection → Stabilization Flow (after fix)

```
detect_perforation() returns (cx, cy) or None
│
├─ Contour success → cx is real, cy is real → both used
├─ EP fallback success → cx is marked unknown (not contributed),
│                         cy is real → cy used, cx interpolated from neighbors
└─ Both fail → None → both cx and cy interpolated from neighbors

stabilize_folder():
  valid_pts = non-None detections
  Y IQR filter → drops cy outliers → computes target_y
  X IQR filter (new) → drops cx outliers (EP frames already excluded) → computes target_x
  Interpolation fills missing cx and cy
  warpAffine: dx = target_x − cx_filled, dy = target_y − cy_filled
```

## Success Criteria

- The 42 EP frames no longer produce ≈114px horizontal jumps — per-frame dx for EP frames is interpolated from contour neighbors, not computed from cx=446.
- `target_x` in `stabilization_report.txt` reflects only real (contour-detected) cx values — expected to remain near 560–561px.
- `target_y` remains within ±2px of the current baseline (643.197px) — Y detection is unaffected.
- `failed_detections` remains 0 — no regression in Y detection.
- Visually: horizontal position is stable across EP and contour frames in the output sequence.

## Scope Boundaries

- No changes to left bounding-box edge as X anchor (idea #3 from ideation — deferred).
- No separate `smooth_radius_x` parameter (idea #4 — deferred).
- No Y-only stabilization mode flag (idea #5 — deferred).
- No phase correlation (idea #6 — deferred).
- No changes to contour detection parameters, solidity filter, CLAHE, or Y detection logic.
- `moving_average()` is out of scope — it is currently unused and its activation is a separate decision.

## Key Decisions

- **EP frames retain cy, lose cx:** EP detection produces a real cy (gradient-derived vertical position) but a synthetic cx. Discarding only cx preserves Y accuracy while fixing X. Discarding the entire EP result (both axes) would increase Y failed detections.
- **Interpolation over Kalman or smoothing for EP cx:** Linear interpolation from neighbors is consistent with how fully-failed frames are handled, requires no new infrastructure, and is correct because the perf horizontal position is nearly constant across a batch.
- **IQR on X is independent from IQR on Y:** A frame can be an outlier on one axis without being an outlier on the other. Running filters independently avoids discarding valid cy when cx is bad (or vice versa).
- **`np.nanmedian` for target_x:** Handles EP frames' unknown cx naturally without a separate filter loop — EP frames' nan cx values are excluded automatically.

## Dependencies / Assumptions

- The 42 EP frames are not consecutive long runs; they are scattered across the batch. Linear interpolation is a reasonable fill strategy. (Unverified — planner should check frame index distribution of EP detections if needed.)
- Contour-detected cx values (std=21px, mean=560.8px) are the ground truth for X. Some of that variance is real scanner movement; the IQR filter will only catch gross outliers, not normal variation.

## Outstanding Questions

### Resolve Before Planning
_(none)_

### Deferred to Planning

- [Affects R1–R3][Technical] How to signal EP-origin cx within `stabilize_folder()` without changing the public `detect_perforation()` return type. Recommended: return `(float('nan'), cy)` from `_detect_by_edge_projection()` instead of `(float(roi_w / 2.0), cy)`. Whichever option is chosen, it has cascading effects on **four code sites in `stabilize_folder()` that must all be updated together**: (1) the `valid` list construction (`p is not None` guard — EP tuples with NaN cx would pass through); (2) the X IQR input list — must use `np.nanpercentile`, not `np.percentile` (R4); (3) `target_x` computation — must use `np.nanmedian`, not the current `np.median` (R3); (4) the `xs` array construction — `p[0] if p is not None else np.nan` already produces NaN for NaN-cx tuples, so no change needed there. All four sites must be updated atomically.
- [Affects R2][Technical] Verify that the 42 EP frames are not clustered in long consecutive runs where interpolation would span large gaps. If runs > 10 frames exist, note it — result is still acceptable but worth flagging.
- [Affects R4][Technical] Confirm the X IQR threshold (1.5×IQR default) does not incorrectly reject normal contour cx variation. With std=21px, IQR ≈ 28px, giving a rejection band of roughly [504, 618] px — verify this is safe before committing to the multiplier. If too tight, consider a larger multiplier (e.g., 2.5×IQR) for X only.
- [Affects R11][Technical] Verify that `manual_anchor` is used only via the Electron UI and not from any automated test path. If `manual_anchor` is set, the interpolation step (R2) still runs — confirm the code order places interpolation before the warpAffine loop regardless of `manual_anchor` state.

## Next Steps

→ `/ce:plan` for structured implementation planning
