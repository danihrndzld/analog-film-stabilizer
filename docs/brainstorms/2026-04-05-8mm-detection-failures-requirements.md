---
date: 2026-04-05
topic: 8mm-detection-failures
---

# 8mm Perforation Detection: Reduce ~10% Miss Rate

## Problem Frame

Diego (the client) processes batches of 3,500–3,900 scanned frames in `8mm` format and sees ~10% failed detections even on well-captured frames. The `8mm` format has 2 perforations per frame on the left side. The current algorithm naively bisects the frame at `h//2` to find each perf in its own half — but perforations that straddle or fall near that midpoint produce incomplete contours that fail the area/fill filters, yielding `None` for the frame. Additionally, several filter thresholds appear calibrated too tightly for real-world scan variation.

Failing frames are interpolated in position during stabilization, which propagates positioning error to neighbors and degrades output quality. At 10% failures, the effect is noticeable.

## Requirements

**Detection algorithm**

- R1. Replace the rigid `h//2` vertical split in the `8mm`/`super16` detection path with a single-pass scan of the full ROI that collects all qualifying contours, records the rejection reason for each disqualified contour (area too small, aspect ratio out of range, fill ratio too low, centroid-x too far right), and selects the top-2 by score. The two winning contours are separated by vertical position to assign top/bottom roles. Rejection reasons are needed by R6 to produce annotated debug images.
- R2. Relax the aspect ratio filter for `8mm` and `super16` specifically: extend the lower bound from `0.40` to `0.25` to accommodate tall, narrow perforation shapes common on regular 8mm film. Since `film_format` is already a parameter of `detect_perforation()`, format-specific filter values are passed into the contour-scoring logic at the call site rather than hardcoded in a shared helper.
- R3. Relax the fill ratio filter from `0.75` to `0.65` for `8mm` and `super16`, using the same format-specific parameter approach as R2. The `super8` fill ratio remains at `0.75`.
- R4. Widen the Otsu saturation fallback in `thresh_band()` (used by the `8mm`/`super16` path only): trigger adaptive threshold not only when `countNonZero == 0` (all-black) but also when `countNonZero > 95%` of total pixels (all-white / inverted result). Both conditions indicate Otsu failed to find a meaningful threshold. The `super8` path has its own separate fallback logic and is not affected by this change.
- R5. Fix the contour x-position filter to use the contour centroid `cx` (computed via image moments) rather than the bounding rect left edge `x`. This requires computing the centroid before the filter check, not after. A perforation whose centroid is within 70% of roi_w must pass, even if its bounding rect left edge falls slightly past that point.

**Diagnostics**

- R6. Add an optional `--debug-frames DIR` argument to `src/stabilizer_cli.py`. When provided, the CLI saves an annotated JPEG (quality 80) to that directory for every frame where detection returns `None`. Each debug image shows the ROI crop only (not the full frame, to keep file sizes small), with: all candidate contours drawn in gray, rejected-candidate bounding rects labeled with the disqualifying reason (area / aspect / fill / centroid-x), and the source frame filename as a text overlay. ROI-crop-only keeps debug images under ~100KB each even for large frames.
- R7. Debug images must be saved only for failed frames (not all frames) to keep output volume manageable for 3,900-frame batches.
- R8. The `--debug-frames` option must be exposed in the Electron UI as an optional "Debug output folder" path picker in the advanced options section (always visible alongside other advanced params). It defaults to empty (disabled); when empty, the flag is not passed to the CLI.

## Success Criteria

- Failed detections on Diego's 3,932-frame 8mm batch drop from ~367 (~10%) to under 50 (~1.3%) without changing any other film format's behavior.
- No regression in `super8` or `super16` detection.
- When `--debug-frames` is used, every frame filename logged as `Sin detección` during the detection pass has a corresponding annotated image file in the debug directory (named after the source frame).

## Scope Boundaries

- No changes to the stabilization pass (interpolation, warpAffine, output writing).
- No changes to `super8` detection logic (single-perf path is separate and not affected by this bug).
- No ML/template-matching approach — contour-based detection is sufficient if filters are corrected.
- The debug UI is a path picker only; no in-app image viewer.

## Key Decisions

- **Full-ROI scan over split-band scan**: The split-at-midpoint approach is the primary root cause. Replacing it with a full-scan + top-2 by score/vertical-position is cleaner and avoids the geometric fragility without adding complexity.
- **Format-specific filter relaxation**: Aspect ratio and fill ratio changes are scoped to `8mm`/`super16` paths only, leaving `super8` filters untouched.
- **Diagnostics included**: Diego cannot tune parameters without knowing why specific frames fail. Debug images are the lowest-cost way to make failures inspectable.

## Dependencies / Assumptions

- The 4056×3040 frame size means `roi_w ≈ 892px` at `roi_ratio=0.22`. Filter values (area ≥ 5000 px²) remain reasonable at this resolution; no change needed.
- `super16` uses the same 2-perf detection path as `8mm` and benefits from the same fixes.

## Outstanding Questions

### Deferred to Planning

- [Affects R1][Technical] When the full-ROI scan finds only 1 qualifying contour for an `8mm` frame (one perf visible, one missing/obstructed), should the behavior remain "fall back to that single centroid" (current) or count as a failure? Current fallback behavior is intentional and should be preserved unless the planner finds a reason to change it.

## Next Steps

→ `/ce:plan` for structured implementation planning
