---
title: "fix: Eliminate EP Fallback cx Jumps and Add X-Axis IQR Filter"
type: fix
status: active
date: 2026-04-10
origin: docs/brainstorms/2026-04-10-x-axis-stabilization-requirements.md
---

# fix: Eliminate EP Fallback cx Jumps and Add X-Axis IQR Filter

## Overview

The Y-axis stabilization is solved (0 failed detections, target_y=643.197px). The X-axis has visible horizontal jitter caused by the edge-projection (EP) fallback returning a hardcoded `cx = roi_w/2 = 446px` for 42/257 frames — 114px from the real perf position (~561px). This produces ±114px horizontal jumps on those frames. Additionally, the batch anchor `target_x` is computed from all frames including these synthetic EP values, pulling the anchor off the true position.

This fix has two parts: (1) make EP frames signal that their cx is unknown by returning `float('nan')`, so interpolation from contour-detected neighbors fills X correctly; (2) add an IQR outlier filter on the X axis (mirroring the existing Y filter) to catch any remaining contour cx outliers before they contaminate `target_x`.

## Problem Frame

See origin: `docs/brainstorms/2026-04-10-x-axis-stabilization-requirements.md`

Two root causes:
- `_detect_by_edge_projection()` returns `(float(roi_w / 2.0), float(cy))` — cx is synthetic, 114px wrong.
- `stabilize_folder()` IQR filter only covers Y; `target_x = np.median(...)` includes EP frames' fake cx.

The existing `np.interp` interpolation and `np.isfinite()` nan-guard already handle `float('nan')` in the `xs` array — so the fix is largely "use nan instead of roi_w/2" and plumb it through correctly.

## Requirements Trace

- R1. EP frames' cy preserved; cx treated as unknown — not contributed to X stabilization.
- R2. EP frames' cx filled by linear interpolation from nearest contour-detected neighbors.
- R3. `target_x` computed only from contour-detected frames, using `np.nanmedian`.
- R4. IQR outlier filter applied independently to cx; uses `np.nanpercentile`; outlier cx → nan for interpolation.
- R5. X and Y IQR run independently.
- R6. X IQR log line emitted when frames are rejected.
- R7–R10. Y stabilization, failed_detections count, return type contract, and manual_anchor behavior unchanged.
- R11. Interpolation runs unconditionally (before warpAffine) regardless of manual_anchor state.

## Scope Boundaries

- No changes to left bbox edge vs centroid (idea #3 from ideation — deferred).
- No `smooth_radius_x` parameter — `moving_average()` is currently unused and its activation is out of scope.
- No Y-only stabilization mode flag.
- No phase correlation.
- No changes to `detect_perforation()` public signature or any caller (CLI, preview, Electron).
- No new user-facing CLI flags or UI controls.

## Context & Research

### Relevant Code and Patterns

- **`_detect_by_edge_projection()`** (`src/perforation_stabilizer_app.py`, lines 271–384): Returns `(float(roi_w / 2.0), float(cy))` at line 377 (multi-perf pair found) and line 382 (super8 single-peak fallback). Both must change to `(float('nan'), float(cy))`.
- **Y IQR filter** (`stabilize_folder()`, lines 641–656): Pattern to mirror for X. Key difference: Y IQR removes whole frames from `valid`; X IQR must only null out cx while preserving cy (so EP frame cy still contributes to Y).
- **`target_x` computation** (line 655): `float(np.median([p[0] for p in valid]))` — must change to `np.nanmedian`.
- **`xs` array construction** (line 660): `p[0] if p is not None else np.nan` — EP tuples `(nan, cy)` are not `None`, so `p[0]` evaluates to `float('nan')`, correctly producing nan in `xs`. **No change needed here.**
- **`np.isfinite` + `np.interp` interpolation** (lines 663–665): Already handles nan in `xs`. EP frames' nan cx entries are interpolated from neighbors for free after Unit 1.
- **`valid` list** (line 631): `[p for p in points if p is not None]` — EP tuples `(nan, cy)` are not `None` and are included. Their nan cx reaches the Y IQR filter (which reads `p[1]` only — no crash), and reaches `target_x` (nanmedian handles nan). This is correct.

### Institutional Learnings

- No `docs/solutions/` directory exists.

### External References

- Not needed — `np.nanmedian`, `np.nanpercentile`, `np.isfinite`, `np.interp` are well-established NumPy APIs with no version concerns.

## Key Technical Decisions

- **`float('nan')` as cx sentinel (see origin R1–R3):** Chosen over a separate tracking list or modified return signature because it threads through all four code sites with minimal change — the `xs` array interpolation already handles nan, and `np.nanmedian` handles nan without a separate filter loop. Return type contract `(cx, cy) | None` is preserved.
- **X IQR on finite cx only, not on `valid` whole-frames (see origin R4–R5):** Y IQR removes whole frames from `valid` because a bad cy poisons both axes. For X, we only want to null the cx — the frame's cy is still valid for Y. So X IQR computes bounds from `finite_cx = xs_for_iqr[np.isfinite(xs_for_iqr)]` using `np.percentile` (not `np.nanpercentile`, since the input is already finite-only), then marks outlier cx as nan for interpolation.
- **X IQR outlier exclusion from target_x:** Achieved by applying the same lox/hix bounds to null out outlier cx values before the `np.nanmedian` call, or by computing target_x from only the inlier cx values. Both are equivalent; implementer chooses the cleaner expression.
- **`np.nanmedian` for target_x (see origin R3):** `np.median` on an array containing `float('nan')` returns nan, corrupting the anchor. `np.nanmedian` skips nan entries silently.
- **`np.percentile` (not `np.nanpercentile`) for X IQR bounds (see origin R4):** Applied to `finite_cx` which contains no nans, so the regular percentile is correct and cleaner.
- **Units 2 and 3 are a single atomic commit (see origin deferred R1–R3):** The requirements enumerated four code sites that must change together. Splitting them creates an intermediate state where `np.median` is still in use or X IQR runs without its nan-handling counterpart, producing nan `target_x`. They must land together.

## Open Questions

### Resolved During Planning

- **Which of the three EP signaling options to use?** → `float('nan')` sentinel in `_detect_by_edge_projection()` return value. Minimal change, threads through all four sites naturally, preserves return type contract.
- **`np.percentile` vs `np.nanpercentile` for X IQR?** → `np.percentile` on the finite-only array. Cleaner and avoids the silent all-NaN return bug that `np.percentile` has on nan-containing input.
- **Does the `xs` array construction need to change?** → No. `p[0] if p is not None else np.nan` already returns nan for EP tuples since the tuple is not None.
- **Is `np.interp` boundary behavior (constant-fill) acceptable?** → Yes. Documented in R2 of the requirements. EP frames at batch start/end receive constant-fill from the nearest contour-detected frame; this is consistent with how Y handles boundary failures.

### Deferred to Implementation

- **Exact IQR multiplier safety on this batch:** The requirements note that `1.5×IQR` gives a band of roughly [504, 618]px for this batch (std≈21px). Implementer should verify after running Unit 3 validation that no legitimate contour detections are rejected. If the band is too tight, widen to 2.5×IQR for X.
- **EP frame distribution:** Verify during Unit 3 that no long consecutive runs of EP frames exist where `np.interp` constant-fill would produce a noticeably wrong cx.

## High-Level Technical Design

> *This illustrates the intended approach and is directional guidance for review, not implementation specification.*

```
_detect_by_edge_projection() [Unit 1]
  return (float('nan'), float(cy))   ← was float(roi_w / 2.0)
  (both return sites: multi-perf pair + super8 single-peak fallback)

stabilize_folder() data flow [Units 2+3]

  points[]  ← built during detection pass
    contour frame: (560.x, 643.x)     real cx, real cy
    EP frame:      (nan,   643.x)     nan cx, real cy  ← after Unit 1
    failed frame:   None

  valid = [p for p in points if p is not None]
    → includes EP tuples (nan, cy)
    → Y IQR unchanged: reads p[1] only, unaffected by nan cx

  ── Unit 2+3: new code block, replaces existing target_x line ──

  xs_for_iqr = [p[0] for p in valid]          # nan for EP frames
  finite_cx  = xs_for_iqr[isfinite]           # contour-only values
  q1, q3    = percentile(finite_cx, [25,75])
  lox, hix  = q1 - 1.5*iqr, q3 + 1.5*iqr
  mark xs_for_iqr outliers as nan             # finite cx outside band
  log if any rejected
  target_x  = nanmedian(xs_for_iqr)           # excludes EP nan + outliers

  xs[] built from points (np.isfinite path)
    EP frames      → nan  (from sentinel)
    X IQR outliers → nan  (mask applied to xs)
    failed frames  → nan  (from None guard)
  np.interp fills all nan xs from finite neighbors

  warpAffine: dx = target_x − xs_filled[i]
```

## Implementation Units

- [ ] **Unit 1: Return nan cx from EP fallback**

**Goal:** `_detect_by_edge_projection()` returns `float('nan')` as cx so EP frames do not inject the synthetic `roi_w/2` value into the stabilization pipeline.

**Requirements:** R1, R10

**Dependencies:** None

**Files:**
- Modify: `src/perforation_stabilizer_app.py` (`_detect_by_edge_projection()`, `_annotate_roi_preview()`)
- Modify: `src/stabilizer_cli.py` (emit cx serialization fix)

**Approach:**
- At the multi-perf return (currently line 377): change `float(roi_w / 2.0)` → `float('nan')` in the returned cx.
- At the super8 single-peak fallback (currently line 382): change `float(roi_w / 2.0)` → `float('nan')` in the returned cx.
- The `cy` value at both sites is real and unchanged.
- No other changes to `_detect_by_edge_projection()`.
- Update the docstring to reflect that cx is now `float('nan')` when the perf is detected by gradient (not a spatial position).

**Patterns to follow:**
- `float(cy)` pattern already in the same return statements.
- `if anchor is not None` guard in `_annotate_roi_preview()` (line 237) — extend to also guard nan cx.

**Preview path fix (required alongside the sentinel change):**
Two crash/error sites must be fixed:

1. `_annotate_roi_preview()` (in `src/perforation_stabilizer_app.py`): enters `if anchor is not None:` and calls `int(round(anchor[0]))`. `round(float('nan'))` raises `ValueError` in Python 3. Fix: extend the condition to `if anchor is not None and np.isfinite(anchor[0]) and np.isfinite(anchor[1]):`. Nan-cx anchors fall to the `else` branch (show "NO DETECTADO" banner, no rejection boxes). EP frames are overexposed and the preview won't show the perf clearly regardless.

2. `stabilizer_cli.py` (line ~74–76): emits `{'cx': anchor[0], 'cy': anchor[1], ...}` via `emit()` → `json.dumps()`. Python's `json.dumps` raises `ValueError: Out of range float values are not JSON compliant` for `float('nan')`. Fix: emit `None` (JSON null) for `cx` when `anchor[0]` is not finite. Keep `"detected": anchor is not None` as True (the perf Y position was found). The CLI protocol already allows null cx/cy — this is consistent with how failed detections are handled.

**Test scenarios:**
- Happy path — EP fallback fires on an overexposed frame: returned tuple is `(float('nan'), <real_cy>)`. `math.isnan(result[0])` is True; `result[1]` is a finite float in `[0, frame_h)`.
- Super8 single-peak path: same — cx is nan, cy is the peak row, a finite float.
- Contour detection path (unchanged): returned tuple has finite cx and cy; no nan introduced.
- Preview path — EP anchor passed to `_annotate_roi_preview()`: no crash; "NO DETECTADO" banner shown (nan cx treated as undetected for display purposes only).
- `stabilizer_cli.py` emits `"detected": True` for EP frames (cy was found) — Electron UI shows detection succeeded.

**Verification:**
- `_detect_by_edge_projection()` never returns `roi_w/2` as cx; both return sites produce nan.
- Contour-detected frames are unaffected — their returned cx remains a finite float.
- `_annotate_roi_preview()` does not raise `ValueError` when called with a nan-cx anchor.

---

- [ ] **Unit 2+3: Update stabilize_folder() — nanmedian target_x + X IQR filter**

**Goal:** `target_x` is computed only from contour-detected frames (excluding EP nan cx and any contour cx outliers). X IQR outlier cx values are replaced with nan before the interpolation pass, so they are filled from neighbors like EP frames.

**Requirements:** R2, R3, R4, R5, R6, R7, R11

**Dependencies:** Unit 1 (EP sentinel must be in place before this unit's behavior is testable end-to-end)

**Files:**
- Modify: `src/perforation_stabilizer_app.py`

**Approach:**
- **Replace the current `target_x` line** (currently `float(np.median([p[0] for p in valid]))`) with a new block:
  1. Extract cx values from `valid` as a float array — EP frames produce nan entries.
  2. Isolate the finite-only subset (`finite_cx`) for IQR bounds computation using `np.percentile` (not `np.nanpercentile` — `finite_cx` has no nans so the regular call is correct and avoids an unnecessary import).
  3. If `finite_cx` is empty (all-EP batch): skip X IQR, emit a warning log, and raise `RuntimeError` (consistent with the existing `if not valid: raise RuntimeError(...)` pattern at line ~633). Do not fall back to `roi_w / 2` — `roi_w` is a local in `_detect_by_edge_projection()` and is not in scope here.
  4. Compute `q1, q3, iqr, lox, hix` with `1.5×IQR` multiplier.
  5. Mark outlier finite cx values as nan in the working array.
  6. Emit log line if any outliers rejected (matching style of Y IQR log at the line above).
  7. Compute `target_x = float(np.nanmedian(...))` from the working array (nans excluded automatically).
- **After building the `xs` array** (line 660 area), apply the `lox`/`hix` bounds to null out outlier cx values in `xs`. **Critical ordering**: this nulling must happen **before** the `np.isfinite(xs)` / `np.interp` block (currently lines 663–665), not after — otherwise interpolation runs first, propagating outlier values to neighboring slots. The nulling is done by a direct threshold test on `xs` itself: `xs[(np.isfinite(xs)) & ((xs < lox) | (xs > hix))] = np.nan`. Do **not** derive a boolean mask from `xs_for_iqr` (which has length M = len(valid)) and apply it to `xs` (length N = len(points)) — the two arrays are not index-aligned because Y IQR may have removed frames from `valid`.
- **Placement relative to `manual_anchor`**: The X IQR nulling on `xs` must be placed outside and after the `if manual_anchor is not None / else` block — in the unconditional section where `xs`/`ys` are built for interpolation. This ensures EP frames and X outliers are corrected regardless of whether a manual anchor is active.
- The existing Y IQR block is unchanged. `valid` still includes EP tuples after Y IQR (their cy is real and useful for Y).
- The `ys` interpolation pass is unchanged.

**Patterns to follow:**
- Y IQR block (lines 641–656): identical structure for X. Key difference — Y IQR replaces `valid` wholesale; X IQR only nulls cx values, `valid` is not shrunk.
- Y IQR log line format: `f"IQR: descartados {n} anclas atípicas (fuera de [{lo:.0f}, {hi:.0f}] px)"` — X log uses `"IQR X:"` prefix.

**Test scenarios:**
- Happy path — normal batch (all contour, no EP): `xs_for_iqr` has no nan; X IQR runs on all frames; `target_x` equals `np.median` of the same values (no outliers). Functionally identical to today.
- EP frames present (42 frames with nan cx): nan cx values excluded from IQR bounds computation and from `target_x` via `np.nanmedian`. `target_x` reflects only the 215 contour-detected values (~561px), not the synthetic 446px.
- X outlier contour frame (cx=380, well outside [504, 618]): caught by IQR, cx replaced with nan in xs, interpolated from neighbors. Log line emitted. `target_x` excludes the outlier.
- No finite cx at all (all EP batch): `finite_cx` is empty; the IQR block is skipped; `target_x = np.nanmedian([])` — guard against empty case to avoid runtime warning (return `target_x = 0` or raise, consistent with existing `if not valid:` guard).
- `manual_anchor` active: `target_x` computation is bypassed entirely (existing behavior). The interpolation pass runs and fills EP frame cx from neighbors — the 42 EP frames still get correct per-frame dx via interpolated cx.
- Edge case — EP frame at frame index 0 (first frame): `np.interp` constant-fills from the nearest right-side contour frame. No crash; the first few frames get the same cx as the nearest contour detection.
- Integration — full 257-frame batch run: EP frames produce no 114px horizontal jumps in output; `stabilization_report.txt` shows `target_x ≈ 560–561px` and `failed_detections: 0`.

**Verification:**
- `target_x` in `stabilization_report.txt` is in range [555, 570] px (reflecting contour-only median).
- `target_y` is within ±2px of 643.197px (Y unaffected).
- `failed_detections` remains 0.
- Per-frame xs array: EP frame indices have finite interpolated cx values (not nan after interpolation, not 446).

---

- [ ] **Unit 4: Validate on 257-frame test batch**

**Goal:** Confirm the fix eliminates the 114px horizontal jumps and produces the expected report metrics.

**Requirements:** All success criteria from origin.

**Dependencies:** Units 1 and 2+3 complete.

**Files:**
- No code changes — measurement and validation only.

**Approach:**
- Run `src/stabilizer_cli.py --input "EXPORT TEST FRAMES" --output "EXPORT TEST FRAMES_ESTABILIZADO" --film-format 8mm`
- Inspect `stabilization_report.txt`.
- Spot-check output frames at known EP frame positions for horizontal continuity.

**Test scenarios:**
- Test expectation: none — this is a measurement unit, not a behavioral unit. Verification criteria below define success.

**Verification:**
- `target_x` in report: [555, 570] px (no EP frame contamination).
- `target_y` in report: within ±2px of 643.197px.
- `failed_detections`: 0.
- Log output: X IQR log line appears (or does not appear with a note that no outliers were found — either is acceptable).
- Visual spot-check: compare output frames at known EP positions (frames with overexposed left ROI) — horizontal position should be stable, no 114px jump visible between adjacent frames.

## System-Wide Impact

- **Interaction graph:** `_detect_by_edge_projection()` is called only from `detect_perforation()`, which is called only from `stabilize_folder()` and from `stabilizer_cli.py`'s preview path. The preview path receives `(nan, cy)` from EP frames — preview annotates using `anchor` which is the returned tuple. `_annotate_roi_preview()` uses `int(round(anchor[0]))` for cx — `round(float('nan'))` raises `ValueError`. **The preview path must be checked.** If EP fires during preview, the current code will crash. Planner note: the preview typically runs on a single frame selected by the user; it is unlikely to hit an overexposed EP frame, but the crash risk must be addressed (guard against nan anchor before calling `_annotate_roi_preview()`, or return `None` when cx is nan in the preview path).
- **Error propagation:** nan cx reaching `warpAffine` via `per_frame[i]` would produce a NaN translation matrix and corrupt that output frame. The interpolation pass (`np.interp`) fills all nan xs before warpAffine — nan must not survive to the warpAffine loop.
- **State lifecycle risks:** The empty-finite-cx guard (all-EP batch) must be handled to avoid `np.nanmedian([])` runtime warning and undefined `target_x`.
- **API surface parity:** `detect_perforation()` return type is unchanged — all callers unaffected except the preview nan-crash noted above.
- **Unchanged invariants:** Y axis detection, IQR, interpolation, and target_y are unchanged. `failed_detections` semantics unchanged (None-only). Manual anchor path unchanged.

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| X IQR 1.5× multiplier too tight — rejects legitimate contour cx variation | Widen to 2.5× for X if validation shows real detections rejected; verify during Unit 4 |
| All-EP batch: `finite_cx` empty — no contour-detected frames to anchor X | Raise `RuntimeError` (consistent with existing `if not valid: raise RuntimeError(...)` pattern). `roi_w` is not in scope in `stabilize_folder()` — do not use it as a fallback. |
| EP frames clustered at batch boundary — `np.interp` constant-fills many frames | Acceptable per R2; note in log if run of EP frames > 10 consecutive |
| Preview path `ValueError` on nan cx | Mitigated in Unit 1 — `_annotate_roi_preview()` guards `np.isfinite(anchor[0])` before drawing |

## Sources & References

- **Origin document:** [docs/brainstorms/2026-04-10-x-axis-stabilization-requirements.md](docs/brainstorms/2026-04-10-x-axis-stabilization-requirements.md)
- Related code: `src/perforation_stabilizer_app.py` — `_detect_by_edge_projection()`, `stabilize_folder()`
- Related plan: [docs/plans/2026-04-10-001-feat-edge-projection-detection-plan.md](docs/plans/2026-04-10-001-feat-edge-projection-detection-plan.md) (prior EP implementation)
- Related ideation: [docs/ideation/2026-04-10-x-axis-stabilization-ideation.md](docs/ideation/2026-04-10-x-axis-stabilization-ideation.md)
