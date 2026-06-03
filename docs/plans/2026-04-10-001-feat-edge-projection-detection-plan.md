---
date: 2026-04-10
type: feat
status: completed
origin: docs/brainstorms/2026-04-10-edge-projection-detection-requirements.md
---

# feat: Edge Projection Primary Detector with Contour Fallback

## Problem Frame

The current contour-based detector fails on ~16% of 8mm Regular frames (41/257 in the test batch). Root cause: overexposed frames where the perforation "dissolves" into the bright film base — Otsu finds no bimodal boundary, contours fragment, and area/solidity filters reject everything. The white-reference and zone guard improvements implemented 2026-04-10 corrected false positives but did not reduce the genuine failure count; edge projection (Sobel gradient → 1D profile → peak-pair search) is exposure-robust and is the community gold standard for this class of failure.

(see origin: `docs/brainstorms/2026-04-10-edge-projection-detection-requirements.md`)

## Scope

- `src/perforation_stabilizer_app.py` — all detection changes are here
- No changes to `src/stabilizer_cli.py`, Electron UI, stabilization pass, IQR filter, warpAffine, or output writing
- No new CLI flags or UI controls for edge projection parameters in this iteration
- No ML or template-matching approach

## Research Findings

- **No tests exist** in the project — no test suite to update or break
- **No docs/solutions/** directory — no institutional learnings to carry forward
- **Gaussian smoothing pattern**: `moving_average()` (lines 24–43) uses `np.convolve`. The same `np.convolve` + kernel approach should be used for Gaussian smoothing to stay consistent and avoid a scipy dependency
- **`_save_debug_frame()` signature**: `(roi_bgr, rejections, frame_name, debug_dir)` — the rejections list is the contour-pass rejection list; it must only be populated when edge projection has already failed
- **Insertion point**: line 353 (`roi = frame[:, :roi_w]`) → line 355 (`if film_format in ('8mm', 'super16'):`) — a single pre-branch block inserted here serves all formats without duplication
- **Preview path** in `stabilizer_cli.py` calls `detect_perforation()` without `debug_dir` or `frame_name` — the new parameters must have defaults that keep this path working unchanged

## Key Decisions

- **Edge projection as primary, contour as fallback** (see origin R1–R2): Makes the exposure-robust method the default. Contour detection is preserved as a safety net for the ~84% of frames that already detect cleanly and as insurance against edge-projection tuning failure.
- **Single pre-branch block** (see origin R1): Inserted once before the format branch, serves all three formats. The ROI and topmost-pair selection logic are format-agnostic; per-format duplication is unnecessary.
- **Full-ROI single pass** (see origin R6): Consistent with existing architecture. Topmost valid peak pair = anchor. Avoids vertical-split fragility.
- **Normalization relative to `profile.max()`** (see origin R5): Per-frame adaptive — works across exposure levels without recalibrating absolute thresholds. `threshold_hi = edge_peak_thresh_hi × profile.max()`, `threshold_lo = edge_peak_thresh_lo × profile.max()`.
- **`profile.max() < 1.0` early-return guard** (see origin Outstanding Questions): When the profile max is near zero (all-dark or all-uniform ROI), both computed thresholds collapse to near-zero and the scan produces meaningless results. Guard: `if profile.max() < 1.0: return None` immediately, triggering contour fallback. Value `1.0` is safe on float64 Sobel scale — genuine gradient steps produce values in the hundreds.
- **"Signal never drops below threshold_lo" → failure** (see origin R5): If the signal never crosses `threshold_lo` after the top edge is found, return `None` (triggering contour fallback). Do not fall back to the last row of the array.
- **Zone guard in full-frame coordinates** (see origin R8): The detected centroid `cy` is already in full-frame coordinates (the ROI `frame[:, :roi_w]` preserves the y-axis). The existing `h * 0.30` check in the contour path applies without coordinate conversion.
- **`cx = roi_w / 2`** (see origin R9): Horizontal sub-pixel positioning is not required for the y-axis-primary stabilization. ROI midpoint is the safe default.
- **`np.convolve` for Gaussian smoothing**: Consistent with `moving_average()` in the same file. No scipy dependency.
- **Contour `collect_rejections=True` only when edge projection failed** (see origin R11): Avoids wasting compute on the ~84% of frames edge projection handles successfully.

## High-Level Flow

```
detect_perforation(frame, film_format, ...)
│
├─ Build ROI: roi = frame[:, :roi_w]
│
├─ [PRE-BRANCH] _detect_by_edge_projection(roi, h, film_format, ...)
│    Sobel-Y → abs row-mean profile → Gaussian smooth →
│    profile.max() guard → peak-pair search → height sanity → zone guard
│    → returns (cx, cy) or None
│
│    If (cx, cy) → return immediately  ← handles ~84% of frames
│
├─ [FALLBACK] existing contour branch (if film_format in ('8mm', 'super16') / else)
│    collect_rejections=True only here (edge projection already failed)
│    → returns (cx, cy) or None
│
└─ None → _save_debug_frame() if debug_dir → caller does linear interpolation
```

## Implementation Units

### Unit 1 — `_detect_by_edge_projection()` helper function

**Files:** `src/perforation_stabilizer_app.py`

**Where:** Add as a module-level helper near `_best_contour()` and `_save_debug_frame()`.

**What it does:**
1. Convert ROI to grayscale
2. `sobel = cv2.Sobel(gray, cv2.CV_64F, dx=0, dy=1, ksize=3)`
3. `profile = np.mean(np.abs(sobel), axis=1)` — 1D array, one value per row
4. Build a Gaussian kernel via `np.convolve` (follow `moving_average()` pattern); smooth `profile` with `edge_gauss_sigma`
5. Guard: `if profile.max() < 1.0: return None`
6. `threshold_hi = edge_peak_thresh_hi * profile.max()`; `threshold_lo = edge_peak_thresh_lo * profile.max()`
7. Scan from row 0 downward: first row ≥ `threshold_hi` → `top_edge`; if no row found → `return None`
8. Scan from `top_edge` downward: first row ≤ `threshold_lo` → `bottom_edge`; if no row found → `return None`
9. Height sanity check: `perf_height = bottom_edge - top_edge`; must be between `0.03 * roi_h` and `0.35 * roi_h`; if not → `return None`
10. Zone guard (8mm / super16 only): `cy = (top_edge + bottom_edge) / 2`; if `cy >= h * 0.30` → `return None` (h = full frame height)
11. `cx = roi_w / 2`
12. Return `(float(cx), float(cy))`

**Signature:**
```python
def _detect_by_edge_projection(
    roi_bgr,
    frame_h,
    film_format,
    roi_w,
    edge_gauss_sigma=15.0,
    edge_peak_thresh_hi=0.50,
    edge_peak_thresh_lo=0.20,
):
```

**Gaussian kernel construction** (no scipy): Build a kernel of odd length covering ±3σ, use `np.convolve(profile, kernel / kernel.sum(), mode='same')`. Follow the `np.convolve` structure already in `moving_average()`.

**Test scenarios:**
- Normal overexposed frame: strong horizontal gradient at perf boundaries → top and bottom edge found → valid (cy, cx) returned
- All-dark ROI: `profile.max() < 1.0` → returns `None`
- Uniform bright ROI (no gradient): profile flat, `threshold_hi` high, no row crosses it → returns `None`
- Perf height too small (dust spot): `perf_height < 0.03 * roi_h` → returns `None`
- Perf height too large (full-frame artifact): `perf_height > 0.35 * roi_h` → returns `None`
- Gradient found but `cy >= h * 0.30` on 8mm (noise spike at bottom): zone guard rejects → returns `None`
- Zone guard NOT applied on Super 8 (single centered perf): detection succeeds even when `cy` is at 50% height

---

### Unit 2 — Wire edge projection as primary in `detect_perforation()`

**Files:** `src/perforation_stabilizer_app.py`

**Where:** Between line 353 (`roi = frame[:, :roi_w]`) and line 355 (`if film_format in ('8mm', 'super16'):`).

**What it does:**
- Call `_detect_by_edge_projection(roi, h, film_format, roi_w, edge_gauss_sigma, edge_peak_thresh_hi, edge_peak_thresh_lo)`
- If result is not `None`, return it immediately — contour branch is skipped entirely
- If result is `None`, fall through to the existing contour branch (unchanged)

**Note:** The contour branch `collect_rejections` logic changes in Unit 3 — Unit 2 only adds the pre-branch call and early return.

**Test scenarios:**
- Edge projection succeeds: contour branch never runs; result returned directly
- Edge projection returns `None`: execution falls through to contour branch exactly as before
- Super 8 format: edge projection runs (pre-branch is format-agnostic); if it succeeds the Super 8 contour branch is skipped
- Frame with `debug_dir=None` (normal run): no debug output generated on edge projection success (correct)

---

### Unit 3 — Defer `collect_rejections=True` to edge-projection-failure path only

**Files:** `src/perforation_stabilizer_app.py`

**Where:** The existing 8mm/super16 contour branch and the Super 8 contour branch.

**Current behavior:** `collect_rejections=True` when `debug_dir` is set, unconditionally.

**New behavior:** `collect_rejections=True` only when edge projection already returned `None` AND `debug_dir` is set. Since Unit 2 returns early on edge projection success, the contour branch only runs when edge projection failed — so the logic becomes: `collect_rejections = (debug_dir is not None)` within the contour branch, which is the same expression but is now only reached when edge projection has already failed.

This is a no-op behavior change when edge projection fails (contour behaves identically), but avoids computing rejections on the ~84% of successful frames.

**Implementation note:** Because Unit 2's early return means the contour branch is only reachable after edge projection failure, the existing `if debug_dir: collect_rejections=True` logic inside the contour branch requires no code change — it is already correct by construction. Verify this is true and document it; no code edit may be needed here.

**Test scenarios:**
- Edge projection succeeds, `debug_dir` set: `_save_debug_frame()` is NOT called (correct — frame succeeded)
- Edge projection fails, contour succeeds, `debug_dir` set: `_save_debug_frame()` is NOT called (correct — frame eventually succeeded)
- Both fail, `debug_dir` set: `_save_debug_frame()` called with contour rejections (correct behavior, same as today)
- Both fail, `debug_dir` None: no debug output (same as today)

---

### Unit 4 — Add 3 new keyword parameters to `detect_perforation()` signature

**Files:** `src/perforation_stabilizer_app.py`

**Where:** `detect_perforation()` function signature.

**New parameters** (see origin R12):
- `edge_gauss_sigma: float = 15.0`
- `edge_peak_thresh_hi: float = 0.50`
- `edge_peak_thresh_lo: float = 0.20`

Pass these through to `_detect_by_edge_projection()` in Unit 2.

These parameters are not exposed in `src/stabilizer_cli.py` or the Electron UI in this iteration.

**Test scenarios:**
- Existing call sites (CLI, preview) pass no new arguments → defaults apply → no breakage
- Caller passes `edge_gauss_sigma=25.0` → overridden value flows through to helper
- Defaults produce working detection on the 257-frame test batch (validated by Unit 5)

---

### Unit 5 — Validate on 257-frame test batch and tune defaults

**Files:** No code changes — this is a measurement and tuning step.

**What to do:**
1. Run `src/stabilizer_cli.py` with `--input "EXPORT TEST FRAMES" --output "EXPORT TEST FRAMES_ESTABILIZADO" --film-format 8mm`
2. Check `EXPORT TEST FRAMES_ESTABILIZADO/stabilization_report.txt` for `failed_detections`
3. Success criterion: `failed_detections < 20` (< 8% of 257)
4. If criterion not met, inspect debug images for failing frames and adjust `edge_gauss_sigma`, `edge_peak_thresh_hi`, and `edge_peak_thresh_lo` defaults
5. Verify `target_y` is within ±5 px of baseline `644.768` (from current report)
6. Confirm no regression on any Super 8 or Super 16 test frames if available

**Parameter sweep guidance** (if criterion not met on first run):
- Plot the 1D Sobel profile for 3–5 currently-failing frames using a diagnostic script
- `edge_gauss_sigma`: increase if profile is too noisy (spurious peaks before the real perf edge); decrease if the peak is being over-smoothed away
- `edge_peak_thresh_hi`: lower if the top edge isn't being detected (peak doesn't reach 50% of max); raise if noise spikes are triggering false top-edge detections
- `edge_peak_thresh_lo`: raise if the bottom edge search never finds a descent; lower if it exits too early

---

## Dependencies and Sequencing

Units 1–4 must be implemented together (Unit 2 calls Unit 1; Units 3–4 modify the same function). Unit 5 runs after all code changes are in place.

No dependency on any external libraries beyond `numpy` and `cv2`, which are already project dependencies.

## Risk Assessment

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| Horizontal scratches produce dominant horizontal Sobel gradient, masking real perf edge | Low–Medium | Height sanity check (R7) and zone guard (R8) catch most cases; contour fallback recovers the rest |
| `edge_peak_thresh_hi=0.50` default too high on some frames → top edge not detected | Medium | Unit 5 parameter sweep; easily tuned |
| `edge_peak_thresh_lo=0.20` default too low → bottom edge detected too far down → perf height fails sanity | Low | Unit 5 parameter sweep |
| Super 8 regression: single centered perf → zone guard must NOT apply | Low | Zone guard is explicitly gated on `film_format in ('8mm', 'super16')` in Unit 1 |
| `target_x` drifts > 5 px (acceptable per origin scope boundary) | Expected | Documented as acceptable — only `target_y` stability is required |

## Success Criteria

- `failed_detections` on 257-frame test batch drops from 41 to < 20 after parameter tuning
- `target_y` in `stabilization_report.txt` within ±5 px of 644.768 px
- No regression on Super 8 or Super 16 representative batches
- `target_x` may drift (acceptable per origin scope boundaries)
- Existing call sites (CLI, preview, Electron UI) work without modification
