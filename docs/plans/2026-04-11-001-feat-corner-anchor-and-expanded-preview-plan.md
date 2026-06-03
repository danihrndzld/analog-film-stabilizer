---
title: "feat: Corner-Based Anchor Detection and Expanded Preview"
type: feat
status: completed
date: 2026-04-11
---

# feat: Corner-Based Anchor Detection and Expanded Preview

## Overview

Change the perforation anchor point from **centroid** (center of mass) to **inner corner** (bottom-right corner closest to the exposed image area). This provides more stable anchoring because perforation size can vary slightly along the film roll, but the corner position remains consistent. Additionally, expand the preview panel to show more of the frame so users can see the full perforation context.

## Problem Frame

Diego Fabriccio reported that the current centroid-based anchor is not ideal because perforation size varies along the roll. The corner of the perforation closest to the exposed image area is a more stable reference point. This matches how professional scanners like Lasergraphics handle stabilization, and how DaVinci Resolve's tracker works.

Additionally, the preview panel currently shows only the narrow ROI strip (22% of frame width), which doesn't provide enough context to see the full perforation.

**Per-format anchor rules (unchanged selection, changed point):**
- **Super 8**: Single perforation's bottom-right corner `(x+w, y+h)`
- **8mm Regular**: TOP perforation's bottom-right corner `(x+w, y+h)`
- **Super 16mm**: TOP perforation's bottom-right corner `(x+w, y+h)`

All formats use the same corner formula on their respective reference perforation.

## Requirements Trace

- R1. Anchor point changes from perforation centroid to bottom-right corner (inner corner closest to exposed image)
- R2. All film formats use inner corner anchoring consistently
- R3. Preview panel shows expanded view (40% of frame width instead of 22%)
- R4. ROI boundary is visually indicated in expanded preview
- R5. Manual anchor click still works on expanded preview
- R6. Existing stabilization quality is maintained or improved
- R7. Visual feedback distinguishes manual anchors inside vs. outside detection zone

## Scope Boundaries

- No template matching mode (deferred to future iteration)
- No changes to per-format perforation selection logic (still uses top perforation for 8mm/super16)
- No changes to CLI parameter names or IPC message signatures (semantic meaning of coordinates changes but protocol unchanged)
- No changes to IQR outlier filtering logic

## Context & Research

### Relevant Code and Patterns

- **`_best_contour()`** (`src/perforation_stabilizer_app.py:46-152`): Returns `(cx, cy)` centroid via `cv2.moments()`. Must change to return bottom-right corner of bounding rect.
- **`detect_perforation()`** (`src/perforation_stabilizer_app.py:444-655`): Calls `_best_contour()` and returns anchor. No changes needed here if `_best_contour()` returns the new anchor format.
- **`_annotate_roi_preview()`** (`src/perforation_stabilizer_app.py:220-317`): Draws crosshair on ROI crop. Must adapt for expanded preview area.
- **`run_preview()`** (`src/stabilizer_cli.py:49-92`): Crops ROI and saves annotated preview. Must expand crop width.
- **`renderer.js`** (`electron/renderer/renderer.js:240-256`): Click-to-set-anchor maps click position to frame coordinates. Must account for ROI offset in expanded view.

### Institutional Learnings

- No relevant `docs/solutions/` entries.

### External References

- OpenCV `cv2.boundingRect()` returns `(x, y, w, h)` where `(x, y)` is top-left corner
- Bottom-right corner = `(x + w, y + h)`

## Key Technical Decisions

- **Bottom-right corner as anchor**: For perforations on the left side of the frame, the right edge is closest to the exposed image area. The bottom edge (for the top perforation) provides a consistent Y reference. Using `(x + bw, y + bh)` from bounding rect instead of centroid from moments.

- **Expanded preview at 40% width**: Doubling the preview width from 22% to ~40% provides enough context to see the full perforation plus surrounding film content. This is wide enough to show context but narrow enough to keep the preview image manageable.

- **ROI boundary indicator**: Draw a subtle vertical line at the ROI boundary (22% mark) so users understand where detection happens vs. context area.

- **Coordinate system consistency**: The expanded preview shows coordinates in full-frame space. Manual anchor clicks outside the ROI area are allowed but will use the ROI-constrained detection during stabilization.

## Open Questions

### Resolved During Planning

- **Which corner to use?** Bottom-right corner of bounding rect. This is the inner corner closest to the exposed image area for perforations on the left side.

- **How much to expand preview?** 40% of frame width. Wide enough for context, narrow enough for usability.

- **Should EP fallback change?** Yes. Edge projection currently returns `(nan, midpoint_cy)` where midpoint_cy is the vertical center between top and bottom edges. For consistency with corner anchoring, EP should return `(nan, bottom_edge_cy)` — the bottom edge of the detected perforation. This ensures contour-detected frames and EP-fallback frames produce anchors at the same vertical position, preventing visible jumps at transition points.

### Deferred to Implementation

- Exact visual styling of ROI boundary indicator (color, opacity, line style)
- Whether to add a label explaining the ROI boundary

## Implementation Units

- [x] **Unit 1: Change anchor from centroid to inner corner**

**Goal:** `_best_contour()` returns the bottom-right corner of the perforation bounding rect instead of the centroid.

**Requirements:** R1, R2

**Dependencies:** None

**Files:**
- Modify: `src/perforation_stabilizer_app.py`
- Test: Manual testing with sample frames

**Approach:**
- In `_best_contour()`, replace centroid calculation from `cv2.moments()` with bottom-right corner from bounding rect
- Currently: `cx = M["m10"] / M["m00"]`, `cy = M["m01"] / M["m00"]`
- Change to: `cx = x + bw`, `cy = y + bh` (where `x, y, bw, bh = cv2.boundingRect(cnt)`)
- **Critical:** Update the x-position filter at line 112. Currently `cx > roi_w * 0.70` assumes centroid. With corner-based cx at the right edge (x+bw), this threshold would reject legitimate perforations. Change filter to `x + bw > roi_w * 0.95` or use `x > roi_w * 0.70` (left edge of bounding rect) to preserve original intent of rejecting perforations too far right.
- The score calculation can continue using `area` and `fill_ratio` as before
- Update docstring to reflect the anchor point change

**Patterns to follow:**
- Existing bounding rect usage in the same function (`x, y, bw, bh = cv2.boundingRect(cnt)` at line 91)

**Test scenarios:**
- Happy path: Contour detected, anchor returned is at bottom-right corner of bounding rect
- Edge case: Very small perforation near minimum area threshold still returns valid corner
- Edge case: Perforation touching ROI boundary still returns corner within ROI bounds
- Integration: Full batch stabilization produces stable output without horizontal/vertical jumps

**Verification:**
- Anchor coordinates are consistently at perforation's inner corner, not center
- Stabilization output quality is maintained or improved
- No regressions in detection success rate

---

- [x] **Unit 1b: Update edge projection fallback to return bottom edge**

**Goal:** `_detect_by_edge_projection()` returns the bottom edge of the detected perforation instead of the midpoint, ensuring consistency with corner-based contour anchors.

**Requirements:** R1, R2

**Dependencies:** Unit 1 (contour anchor change should land first so both changes are consistent)

**Files:**
- Modify: `src/perforation_stabilizer_app.py` (`_detect_by_edge_projection()`)

**Approach:**
- Currently EP finds a pair of peaks (top edge, bottom edge) and returns `cy = (r_top + r_bot) / 2.0` (midpoint)
- Change to return `cy = r_bot` (bottom edge of the perforation) for consistency with `y + bh` from contour detection
- For Super 8 single-peak fallback (line ~439), the peak *is* the edge, so no change needed there
- Update docstring to reflect the anchor position change

**Patterns to follow:**
- Existing EP peak-pair detection logic at lines 426-434

**Test scenarios:**
- Happy path: EP fallback returns bottom edge cy, not midpoint
- Edge case: EP frame followed by contour frame — no vertical jump in anchor position
- Integration: Batch with mixed contour/EP frames produces stable Y stabilization

**Verification:**
- EP-detected cy values are at the bottom edge of the perforation
- No visible vertical jumps at contour-to-EP or EP-to-contour transitions
- Stabilization quality maintained

---

- [x] **Unit 2: Expand preview crop width**

**Goal:** Preview shows 40% of frame width instead of 22%, providing context around the perforation.

**Requirements:** R3

**Dependencies:** None (can be done in parallel with Unit 1)

**Files:**
- Modify: `src/stabilizer_cli.py` (`run_preview()`)
- Modify: `src/perforation_stabilizer_app.py` (`_annotate_roi_preview()`)

**Approach:**

*Note: The detection ROI remains 22% of frame width (`roi_ratio` parameter, unchanged). The preview display expands to 40% width to provide context. These are independent values.*

- In `run_preview()`, compute `preview_w = max(roi_w, int(w * 0.40))` for the preview crop
- Detection continues using `roi_w = max(50, int(w * args.roi))` — unchanged
- The detection still runs with the standard ROI ratio; only the preview crop is wider
- Pass both `roi_w` (for detection) and `preview_w` (for cropping) appropriately
- Update `_annotate_roi_preview()` signature to accept optional `roi_w` for drawing the boundary indicator

**Patterns to follow:**
- Existing preview crop logic in `run_preview()`

**Test scenarios:**
- Happy path: Preview image is wider, shows more context around perforation
- Edge case: Very narrow frame (< 200px) still produces valid preview
- Integration: Electron UI displays expanded preview correctly

**Verification:**
- Preview image width is approximately 40% of original frame width
- Detection anchor is still drawn correctly
- Preview file size remains reasonable (< 500KB typical)

---

- [x] **Unit 3: Add ROI boundary indicator to preview**

**Goal:** Draw a subtle vertical line at the ROI boundary (22% mark) so users understand the detection zone.

**Requirements:** R4

**Dependencies:** Unit 2 (expanded preview must exist)

**Files:**
- Modify: `src/perforation_stabilizer_app.py` (`_annotate_roi_preview()`)

**Approach:**
- Add parameter `roi_boundary_x` to `_annotate_roi_preview()`
- Draw a dashed or semi-transparent vertical line at `x = roi_boundary_x`
- Use a muted color (e.g., amber/yellow with 50% opacity) to indicate "detection happens here"
- Add a small label "ROI" near the line if space permits

**Patterns to follow:**
- Existing crosshair drawing in `_annotate_roi_preview()` (line colors, thickness)

**Test scenarios:**
- Happy path: ROI boundary line visible in expanded preview
- Edge case: Line doesn't overlap with anchor crosshair in confusing way
- Visual: Line is subtle enough not to distract from perforation

**Verification:**
- ROI boundary is clearly visible but not dominant
- Users can distinguish between detection area and context area

---

- [x] **Unit 4: Update manual anchor coordinate mapping and feedback**

**Goal:** Click-to-set-anchor in Electron UI correctly maps coordinates when preview is expanded, with visual feedback for out-of-ROI clicks.

**Requirements:** R5, R7

**Dependencies:** Unit 2 (expanded preview), Unit 3 (ROI boundary indicator)

**Files:**
- Modify: `electron/renderer/renderer.js` (click handler on `previewImg`)

**Approach:**
- Current code maps click position to frame coordinates using image natural dimensions
- With expanded preview, the mapping is still correct (preview shows left 40% of frame, coordinates are in that space)
- However, if user clicks outside the ROI area (22-40% range), the anchor x-coordinate will be beyond the detection zone
- **Add visual feedback:** When click x-coordinate exceeds ROI boundary (22%), show the anchor dot in a different color (orange/warning) and update status text to indicate "Manual: (X, Y) — fuera de zona de detección". This gives users clear feedback that their anchor is outside the auto-detection area.
- Allow clicks anywhere but communicate the distinction clearly

**Patterns to follow:**
- Existing click coordinate mapping in `renderer.js:240-256`
- Existing anchor dot styling (green for detected)

**Test scenarios:**
- Happy path: Click in ROI area (0-22%) sets valid anchor with green indicator
- Edge case: Click in context area (22-40%) sets anchor with orange/warning indicator and status message
- Integration: Manual anchor passed to stabilization works correctly regardless of position

**Verification:**
- Manual anchor coordinates are correctly computed from click position
- Visual distinction between in-ROI and out-of-ROI manual anchors is clear
- Status text communicates when anchor is outside detection zone

---

- [x] **Unit 5: End-to-end validation**

**Goal:** Verify the complete flow works correctly with corner anchoring and expanded preview.

**Requirements:** R6

**Dependencies:** Units 1, 1b, 2, 3, 4

**Files:**
- No code changes — testing only

**Approach:**
- Run stabilization on test batch with 8mm Regular format
- Compare output quality to previous centroid-based approach
- Verify preview shows expanded view with ROI indicator
- Test manual anchor selection in both ROI and context areas

**Test scenarios:**
- Test expectation: none — this is a validation unit

**Verification:**
- Stabilization output is stable with no visible jumps
- Preview UI is usable and informative
- Manual anchor workflow is intuitive
- No regressions in detection success rate or stabilization quality

## System-Wide Impact

- **Interaction graph:** `_best_contour()` is called by `detect_perforation()`, which is called by `stabilize_folder()` and `run_preview()`. Anchor coordinate meaning changes from centroid to corner throughout.
- **Error propagation:** No new error paths introduced. Corner coordinates are always valid if bounding rect is valid.
- **State lifecycle risks:** None. The anchor format change is transparent to the rest of the pipeline.
- **API surface parity:** CLI and IPC protocols unchanged. Only the semantic meaning of anchor coordinates changes.
- **Integration coverage:** Manual testing required to verify visual quality of stabilization output.
- **Unchanged invariants:** Edge projection fallback behavior unchanged (returns nan cx, valid cy). IQR filtering unchanged. Per-format perforation selection unchanged.

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| Corner anchor may be less stable than centroid for some film types | Test on multiple film batches; can revert if quality degrades |
| Expanded preview increases file I/O and memory | Keep preview at 40% (not full frame); use JPEG compression |
| Manual anchor in context area may confuse users | Document behavior; ROI indicator helps clarify |

## Sources & References

- Related feedback: Diego Fabriccio conversation 2026-04-10
- Related code: `src/perforation_stabilizer_app.py` — `_best_contour()`, `detect_perforation()`, `_annotate_roi_preview()`
- Related code: `src/stabilizer_cli.py` — `run_preview()`
- Related code: `electron/renderer/renderer.js` — click handler
