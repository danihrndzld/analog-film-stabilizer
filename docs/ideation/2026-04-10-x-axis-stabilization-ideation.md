---
date: 2026-04-10
topic: x-axis-stabilization
focus: reduce frame-to-frame horizontal jitter; Y-axis stabilization is already solved
---

# Ideation: X-Axis Stabilization

## Codebase Context

**Project shape:** Electron + Python OpenCV app. Detects film perforations in 4056×3040px scanned frames and applies warpAffine translation. Two Python modules: `src/perforation_stabilizer_app.py` (detection + stabilization) and `src/stabilizer_cli.py` (CLI wrapper). Electron UI in `electron/`.

**Detection architecture (current):**
- `detect_perforation()` crops a left ROI (22% frame width ≈ 893px wide), returns `(cx, cy)`
- Primary path: contour detection via CLAHE + Otsu + `_best_contour()` — fires on 215/257 test frames
- Fallback path: edge-projection via Sobel-Y row-mean profile + local maxima pairing — fires on 42/257 test frames
- Y-axis: 0 failed detections, `target_y = 643.197px` (±1.6px from prior baseline) ✓

**X-axis diagnosis:**
- Contour frames (215): `cx` mean=560.8px, std=21px, range=380–587px
- EP fallback frames (42): `cx = roi_w/2 = 446px` (fixed, hardcoded — 114px below the real position)
- `target_x = 560.52px` (computed as median of ALL cx values including EP frames)
- `warpAffine`: `dx = target_x - cx`, `dy = target_y - cy`
- EP frames produce ±114px horizontal jumps — visually obvious jitter
- Contour std=21px is partially real scanner mechanics + partially detection noise

**Existing infrastructure to leverage:**
- IQR outlier filter — currently Y-axis only; X extension would be trivial
- `moving_average()` via `np.convolve` — smooth_radius=9 applied before anchoring (need to verify if X is smoothed)
- `cv2.boundingRect()` already called in `_best_contour()` — left_x available but discarded

## Ranked Ideas

### 1. Fix EP Fallback cx — Return None, Let Interpolation Handle It
**Description:** Change the EP fallback to return `(None, cy)` or otherwise signal that the X position is unknown. The existing linear interpolation machinery (already used for fully-failed frames) then fills those 42 frames' X positions from neighboring contour-detected frames. Also exclude EP-flagged frames from the `target_x` median computation so the anchor is pure.
**Rationale:** The EP fallback cx=446 is 114px wrong for all 42 frames it handles. This is the single dominant source of X instability. Interpolation from neighbors is both simple and physically correct — the perf's horizontal position changes slowly, so neighbors are good predictors.
**Downsides:** Over a long consecutive run of EP frames, interpolation is a straight line (same as existing Y interpolation behavior). Returning `(None, cy)` requires restructuring how cx and cy are returned/handled in stabilize_folder.
**Confidence:** 90%
**Complexity:** Low
**Status:** Unexplored

---

### 2. IQR Filter Extended to X Axis
**Description:** Extend the existing IQR outlier filter (Y-axis only today) to also filter the cx series. Frames where cx falls outside `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` of the contour-frame distribution are treated as failed X detections and receive interpolated values instead.
**Rationale:** The EP frames (cx=446) sit 114px below the contour cluster — they are trivial statistical outliers that the existing filter threshold would catch immediately. Near-zero implementation cost since the machinery already exists. Works whether or not idea #1 is implemented first.
**Downsides:** Same IQR multiplier as Y may not be optimal for X; may need per-axis tuning. Adds another data pass.
**Confidence:** 85%
**Complexity:** Low
**Status:** Unexplored

---

### 3. Left Bounding-Box Edge as X Anchor
**Description:** Use `bbox.x` (the leftmost x coordinate of the contour bounding rect) as the horizontal stabilization reference instead of centroid cx. Combine with keeping centroid cy for Y: decouple the X and Y reference signals. The perf left edge is at the physical film rail — mechanically invariant — while the centroid wobbles as the right side of the perf varies with overexposure and partial detection.
**Rationale:** Centroid cx std=21px is partly driven by right-edge detection noise. The left edge (`bbox.x`) is constrained by the physical film sprocket rail and should have substantially lower variance. Using it collapses that source of horizontal jitter without any smoothing.
**Downsides:** `bbox.x` must be threaded up from `_best_contour()` through `detect_perforation()` to `stabilize_folder()`. The meaning of target_x changes (it becomes "target left-edge position," not "target centroid x"). Actual variance reduction is unverified — requires measurement.
**Confidence:** 70% (physically sound but unverified in practice)
**Complexity:** Low–Medium
**Status:** Unexplored

---

### 4. Separate Wide Smoothing Radius for X Axis
**Description:** Add a `smooth_radius_x` parameter (distinct from `smooth_radius` which applies to Y). Set a much larger default for X (e.g., 25–40 frames). The perf's horizontal position is nearly constant — aggressive smoothing eliminates residual noise without distorting Y, which has legitimate per-frame variation.
**Rationale:** `smooth_radius=9` is a compromise for Y. X has no legitimate high-frequency variation (scanner mechanics constrain horizontal position). A wider window specifically for X absorbs all remaining detection noise without over-smoothing Y.
**Downsides:** Adds a user-facing parameter. Wide window has higher latency at batch start/end (edge effects at boundaries). May be redundant if idea #1 is implemented and EP frames are eliminated.
**Confidence:** 80%
**Complexity:** Low
**Status:** Unexplored

---

### 5. Y-Only Stabilization Mode
**Description:** Add a `--stabilize-axes` CLI flag (`y` or `xy`, default `xy`) that sets `dx = 0` for all frames when Y-only mode is selected. Corresponding checkbox in the Electron UI. This is the right choice when the scanner physically constrains horizontal position well and X correction is net-negative (pure noise amplification).
**Rationale:** Film scanners with sprocket-tooth transport have near sub-pixel horizontal repeatability by design. If this scanner does too, the std=21px in cx is entirely detection noise and every dx applied makes the output worse. A Y-only mode lets Diego verify this hypothesis without code risk.
**Downsides:** If real X drift exists and is significant, Y-only mode leaves it uncorrected. Adds UI/CLI surface area. Doesn't help if both X and Y correction are needed.
**Confidence:** 65% (depends on scanner mechanics, unverified)
**Complexity:** Low
**Status:** Unexplored

---

### 6. Phase Correlation ROI Registration for X
**Description:** Replace per-frame cx detection with `cv2.phaseCorrelate()` on the left ROI strip. Compute the pixel-accurate shift of each frame's ROI against a reference frame (e.g., the anchor frame). Returns (shift_x, shift_y) using all ROI pixels — perf, film border, and edge all contribute signal. No contour or EP detection needed for X.
**Rationale:** Phase correlation uses all the signal in the ROI rather than one detected point, is sub-pixel accurate, and is completely immune to the overexposure failure that forces 42 frames into EP fallback. It's the community gold standard for image registration.
**Downsides:** Replaces rather than fixes the existing architecture. Produces relative-to-reference offsets, not absolute positions — needs reference frame selection strategy. Moderate refactor even though phaseCorrelate is already in OpenCV.
**Confidence:** 75% (concept proven; integration complexity uncertain)
**Complexity:** Medium
**Status:** Unexplored

## Rejection Summary

| # | Idea | Reason Rejected |
|---|------|-----------------|
| 1 | Kalman filter on X position | Overkill — IQR + median smoothing solves the same problem with far less complexity |
| 2 | Film physical border as X reference | New detection algorithm; only justified if ideas #1–4 all fail |
| 3 | Right-edge perf box as X anchor | Right edge is the noise source (varies with overexposure); left edge (#3) is more stable |
| 4 | Width-confidence weighted centroid | Vague; doesn't address the EP hardcoded cx root cause |
| 5 | Frame-to-frame delta clamp | Redundant with IQR (#2) + smoothing (#4) at higher complexity |
| 6 | Bootstrap X from first N frames | Weaker form of idea #1 (exclude EP frames from target_x); harder to reason about |
| 7 | Improve contour recall to eliminate EP fallback | Already achieved — 0 failed Y detections; EP is the correct fallback for overexposed frames |
| 8 | Clamp dx to ±N pixels | Safety net only; still produces residual jitter; doesn't fix root cause |
| 9 | Visual diagnostic confidence map | Useful for debugging, not a stabilization improvement; out of scope for this ideation |

## Session Log
- 2026-04-10: Initial ideation — 24 candidates generated (4 parallel agents × ~8 each, deduped), 6 survivors. Focus: eliminate EP fallback cx=446 jumps and reduce contour cx std=21px noise.
