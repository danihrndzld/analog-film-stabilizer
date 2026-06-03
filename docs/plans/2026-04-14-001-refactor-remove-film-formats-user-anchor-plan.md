---
title: "refactor: Remove film format options — user-selected anchor as sole stabilization reference"
type: refactor
status: completed
date: 2026-04-14
---

# refactor: Remove film format options — user-selected anchor as sole stabilization reference

## Overview

Remove the Super 8 / 8mm Regular / Super 16 film format selector and all format-dependent detection logic. Replace with a single workflow: the user clicks a reference point on the preview frame, and template matching tracks that point across all frames. Also remove the ROI and threshold parameters from the UI since they only served the automatic contour detection.

## Problem Frame

The current app has three film format modes that control contour filter parameters, zone guards, and single-vs-dual perforation logic. This complexity exists to handle different perforation layouts automatically. In practice, the user already has a "click to set anchor" feature that works well with template matching. Making the user-selected point the *only* workflow eliminates format-specific code paths, simplifies the UI, and makes the tool work with *any* film format or reference feature — not just perforations.

## Requirements Trace

- R1. Remove the `film_format` parameter from all layers (Python, CLI, IPC, UI)
- R2. Remove ROI and threshold parameters from the UI (no longer user-facing)
- R3. User must click a reference point on the preview before stabilization can start
- R4. Template matching tracks the user-selected point across all frames
- R5. No automatic perforation detection — no contour-based fallback
- R6. Preview shows the full frame (not the 40% ROI strip), since the anchor can be anywhere
- R7. Existing parameters (smooth radius, quality, border mode, debug frames) remain unchanged

## Scope Boundaries

- **Not changing:** the stabilization pass itself (warpAffine translation + rotation correction), output folder naming, report format (beyond removing `film_format` line), auto-update mechanism, build/CI pipeline logic
- **Not adding:** any new detection algorithms, multi-point tracking, or crop/resize features
- **Removing:** `detect_perforation()`, `_best_contour()`, `_detect_by_edge_projection()`, `_annotate_roi_preview()`, `_save_debug_frame()`, and all format-branching code. The `debug_dir` parameter remains but debug frames will only be written for template-match failures (blank ROI patch)

## Context & Research

### Relevant Code and Patterns

- `stabilize_folder()` already has `manual_anchor` parameter plumbing (lines 909, 1026-1029)
- Renderer already has click-to-set-anchor on `previewImg` (renderer.js:240-264) with `previewAnchor` state
- CLI already accepts `--manual-anchor-x/y` args
- IPC already forwards `manualAnchorX/Y` through `start-process`
- Template matching pipeline (`_build_perforation_template`, `_build_averaged_template`, `_template_match_perforation`, `_estimate_rotation`) is fully format-agnostic

### Key Existing Behavior to Preserve

- The click-to-anchor coordinate mapping (display coords → frame coords via naturalWidth/offsetWidth scaling) in renderer.js:240-264
- The `previewAnchor` state object `{ x, y }` in frame coordinates
- The anchor dot visual indicator on the preview image

## Key Technical Decisions

- **Remove contour detection entirely:** `detect_perforation()`, `_best_contour()`, `_detect_by_edge_projection()` and related helpers are deleted, not kept as dead code. Template matching from the user's point is the sole tracking method.
- **Bootstrap changes:** Instead of detecting perforations on 15-30 frames to build an averaged template, extract a single template patch around the user's clicked point from the first frame. `_build_perforation_template()` already does this — call it once with the user's anchor coordinates.
- **Preview simplification:** Show the full first frame in the preview (not 40% ROI crop), since the user may click anywhere. The preview CLI mode becomes a simple "save first frame as preview JPEG" without running detection.
- **ROI internal use:** Template matching internally uses a search region (ROI) around the expected position for efficiency. This remains as an internal constant (not user-configurable). A sensible default like 0.25 of frame width centered on the last known position works well.
- **Mandatory anchor:** The "Estabilizar" button stays disabled until the user has clicked a point on the preview. No auto-detection fallback.
- **"Restablecer" button removed:** Since there is no auto-detected anchor to revert to, the reset button is removed. The user can click a new point to change their selection.

## Open Questions

### Resolved During Planning

- **Q: Should `_build_averaged_template` still average across multiple frames?** No. Build template from the single user-selected point on the first frame. This is simpler and the user explicitly chose that point, so averaging adds no value and could blur the reference.
- **Q: What happens if template matching fails on a frame?** Same as current behavior — the point is recorded as `None`, counted as a failure, interpolated from neighbors. The log reports it. If `debug_dir` is set, a debug image is saved.
- **Q: Keep ROI/threshold in CLI for scripting?** No. Remove them entirely. The CLI becomes simpler: `--input DIR --output DIR --anchor-x N --anchor-y N [--smooth N] [--quality N] [--border-mode STR] [--debug-frames DIR]`. Anchor is required.

### Deferred to Implementation

- Exact template patch size (currently uses `padding=25` around the anchor bounding box). May need tuning once contour-derived bounding box is gone — will use a fixed pixel radius around the click point instead.

## Implementation Units

- [ ] **Unit 1: Strip film_format and contour detection from Python backend**

**Goal:** Remove all format-dependent code paths and contour detection functions from `perforation_stabilizer_app.py`. Make `stabilize_folder()` require a user-provided anchor and use template matching exclusively.

**Requirements:** R1, R4, R5

**Dependencies:** None

**Files:**
- Modify: `src/perforation_stabilizer_app.py`
- Test: `tests/test_detection.py`

**Approach:**
- Delete functions: `detect_perforation()`, `_best_contour()`, `_detect_by_edge_projection()`, `_annotate_roi_preview()`, `_save_debug_frame()` (or any helper only used by contour detection)
- Keep: `_build_perforation_template()`, `_build_averaged_template()` (may simplify to single-frame), `_template_match_perforation()`, `_estimate_rotation()`, `list_images()`, `stabilize_folder()`
- Modify `stabilize_folder()` signature: remove `film_format`, `roi_ratio`, `threshold` params. Add required `anchor` param (tuple of x, y). Keep `smooth_radius`, `jpeg_quality`, `debug_dir`, `border_mode`
- Rewrite bootstrap phase: build template from first frame using the provided anchor coordinates with `_build_perforation_template(first_frame, anchor)`. No multi-frame averaging, no contour detection loop.
- Remove contour fallback in the per-frame detection loop (lines 996-1006). If template matching returns None, record as failure.
- Remove the IQR outlier rejection / median target computation (lines 1031-1059) — the user's anchor IS the target. `target_x, target_y = anchor`
- Remove `film_format` from the stabilization report output
- Update `_build_perforation_template()` to accept a raw (x, y) point and a fixed pixel radius (e.g., 60px) instead of requiring a contour bounding box

**Patterns to follow:**
- Current `manual_anchor` path in `stabilize_folder()` (lines 1026-1029) for how the target is set
- Current `_template_match_perforation()` call pattern (lines 982-993) for per-frame matching

**Test scenarios:**
- Happy path: `stabilize_folder()` with 5 identical synthetic frames and an anchor at the perforation centroid produces 5 output images
- Happy path: template is built from first frame at the given anchor coordinates and has expected dimensions
- Edge case: anchor near frame edge — template extraction clips to frame bounds without crashing
- Edge case: single-frame input — produces one output image
- Error path: `stabilize_folder()` raises when anchor is not provided (None)
- Error path: all-black frames with valid anchor — template matching fails on all, function raises RuntimeError (no valid detections)
- Integration: template match on subsequent frames returns positions close to the anchor on identical frames (dx/dy ≈ 0)

**Verification:**
- `pytest tests/test_detection.py` passes with all new tests
- `film_format` string does not appear anywhere in `perforation_stabilizer_app.py`
- `detect_perforation` function no longer exists in the module

---

- [ ] **Unit 2: Simplify CLI — remove film-format, roi, threshold args; make anchor required**

**Goal:** Update `stabilizer_cli.py` to remove format/roi/threshold arguments and require anchor coordinates for batch mode. Simplify preview mode to just save the first frame as a JPEG (no detection).

**Requirements:** R1, R2, R3

**Dependencies:** Unit 1

**Files:**
- Modify: `src/stabilizer_cli.py`

**Approach:**
- Remove `--film-format`, `--roi`, `--threshold` arguments from argparse
- Rename `--manual-anchor-x/y` to `--anchor-x/y` and make them required for batch mode
- In `run_batch()`: pass `anchor=(args.anchor_x, args.anchor_y)` to `stabilize_folder()` instead of `film_format`, `roi_ratio`, `threshold`
- Simplify `run_preview()`: just read the frame, save a resized preview JPEG to `--preview-out`, and return `{"type": "preview", "previewPath": "..."}`. No detection, no cx/cy — the user will click on it in the UI.
- Keep `--smooth`, `--quality`, `--debug-frames`, `--border-mode`

**Patterns to follow:**
- Current argparse structure in `stabilizer_cli.py`

**Test scenarios:**
- Happy path: CLI batch mode with `--anchor-x 100 --anchor-y 200` invokes `stabilize_folder()` with correct anchor tuple
- Happy path: CLI preview mode saves a readable JPEG of the first frame
- Error path: batch mode without `--anchor-x/y` exits with argparse error

**Verification:**
- `python3 src/stabilizer_cli.py --help` shows no `--film-format`, `--roi`, `--threshold`
- `--anchor-x` and `--anchor-y` appear as required args in batch mode

---

- [ ] **Unit 3: Update Electron main process IPC — remove film-format, roi, threshold forwarding**

**Goal:** Remove format/roi/threshold from the spawn args in main.js for both batch and preview IPC handlers.

**Requirements:** R1, R2

**Dependencies:** Unit 2

**Files:**
- Modify: `electron/main.js`

**Approach:**
- In `start-process` handler (both packaged and dev branches): remove `--film-format`, `--roi`, `--threshold` from args array. Change `--manual-anchor-x/y` to `--anchor-x/y`.
- In `preview-frame` handler (both packaged and dev branches): remove `--film-format`, `--roi`, `--threshold` from args array. Preview no longer needs these params — just sends `--frame-path` and `--preview-out`.
- Keep `--smooth`, `--quality`, `--debug-frames`, `--border-mode`, `--anchor-x/y` forwarding

**Patterns to follow:**
- Current IPC handler structure in main.js (lines 120-270)

**Test scenarios:**
Test expectation: none — IPC wiring is verified by manual testing with `cd electron && npm start`

**Verification:**
- `grep -n 'film-format\|filmFormat' electron/main.js` returns no matches
- `grep -n 'roi\|threshold' electron/main.js` returns no matches (for the param args, not unrelated strings)

---

- [ ] **Unit 4: Simplify Electron UI — remove format selector, ROI, threshold; make anchor mandatory**

**Goal:** Remove the film format dropdown and ROI/threshold inputs from the UI. Show full frame in preview. Require anchor click before enabling the run button.

**Requirements:** R1, R2, R3, R6

**Dependencies:** Unit 3

**Files:**
- Modify: `electron/renderer/index.html`
- Modify: `electron/renderer/renderer.js`
- Modify: `electron/renderer/styles.css`

**Approach:**

*index.html:*
- Delete the entire `format-section` div (lines 117-126) — the film format `<select>` and its label/hint
- In `params-section`, remove the `paramRoi` and `paramThreshold` fields. Keep: smooth, quality, border mode, debug path
- Update preview hint text from "Haz clic en la imagen para ajustar el punto de referencia manualmente" to "Haz clic en la imagen para seleccionar el punto de referencia" (it's no longer "manual adjustment" — it's the primary action)
- Update preview label from "Referencia de estabilización" to something like "Selecciona punto de referencia"

*renderer.js:*
- Remove `filmFormatEl` DOM ref and its `change` event listener
- Remove `filmFormat` from the `previewFrame()` call opts
- Remove `filmFormat`, `roi`, `threshold` from the `startProcess()` call opts
- Remove `autoDetectedAnchor` state and the "Restablecer" button logic — no auto-detection to revert to
- Remove ROI boundary warning logic from click handler (the `isOutsideRoi` check, lines 250-253) — any point on the frame is valid
- Change `runBtn.disabled` logic: button starts disabled and only becomes enabled when BOTH a folder is selected AND `previewAnchor` is set (not null). Currently folder selection alone enables it.
- Update `previewStatusEl` messages: remove "Auto:" prefix, remove "No detectado" — after preview loads, show "Haz clic para seleccionar referencia" until user clicks
- Simplify `triggerPreview()`: just loads the preview image. No detection result parsing (no cx/cy from Python). Status goes straight to "Haz clic para seleccionar referencia".
- Keep the anchor dot indicator and coordinate display on click

*styles.css:*
- Remove `.format-section`, `.format-label`, `.format-select`, `.format-hint` styles
- Remove `.is-outside-roi` anchor dot variant style (if it exists)

**Patterns to follow:**
- Current DOM ref and event listener patterns in renderer.js
- Current param-field structure in index.html for the remaining params

**Test scenarios:**
Test expectation: none — UI changes verified by manual testing with `cd electron && npm start`

**Verification:**
- App launches without console errors
- No film format dropdown visible
- No ROI or threshold fields in advanced params
- Preview shows full first frame after folder selection
- "Estabilizar" button remains disabled until user clicks a point on the preview
- After clicking, anchor dot appears and button becomes enabled
- Stabilization completes successfully with the user-selected point

---

- [ ] **Unit 5: Update tests for new anchor-required API**

**Goal:** Rewrite `tests/test_detection.py` to test the new anchor-based workflow. Remove all format-specific tests.

**Requirements:** R4, R5

**Dependencies:** Unit 1

**Files:**
- Modify: `tests/test_detection.py`

**Approach:**
- Remove all imports of deleted functions (`detect_perforation`, `_best_contour`, `_annotate_roi_preview`, etc.)
- Remove test classes: `TestBestContour`, `TestAnnotateRoiPreview`, `TestDetectPerforation` — these test deleted code
- Keep and adapt: `TestTemplateMatching` — remove `film_format` from calls, use direct anchor coords instead of `detect_perforation()` result
- Keep and adapt: `TestRotationEstimation` — same: remove `detect_perforation()`, provide anchor directly
- Keep and adapt: `TestDebugFrames` — update `stabilize_folder()` calls to pass `anchor=` instead of `film_format=`
- Add new test class `TestAnchorWorkflow` covering the scenarios from Unit 1

**Patterns to follow:**
- Existing synthetic frame helpers (`make_frame`, `_write_frame`)
- Existing `tempfile.TemporaryDirectory()` pattern for I/O tests

**Test scenarios:**
- Happy path: `stabilize_folder()` with anchor at known perforation position produces correct output count
- Happy path: template built from anchor has non-zero content and expected dimensions
- Edge case: anchor at (0, 0) — template clips to available pixels, doesn't crash
- Edge case: anchor at frame edge (max x, max y) — template clips correctly
- Error path: `stabilize_folder()` with `anchor=None` raises TypeError or ValueError
- Integration: end-to-end stabilization with 3+ frames produces output files and report

**Verification:**
- `pytest tests/test_detection.py -v` — all tests pass, zero skips
- No references to `film_format`, `detect_perforation`, or `_best_contour` in the test file

---

- [ ] **Unit 6: Update CLAUDE.md**

**Goal:** Update project documentation to reflect the simplified architecture.

**Requirements:** R1, R2, R3

**Dependencies:** Units 1-5

**Files:**
- Modify: `CLAUDE.md`

**Approach:**
- Remove all references to `film_format`, Super 8, 8mm, Super 16
- Update architecture section: describe the user-anchor + template matching pipeline
- Update CLI args documentation
- Remove `roi_ratio` and `threshold` from key parameters
- Update client requirements to reflect "click a reference point" workflow

**Test scenarios:**
Test expectation: none — documentation only

**Verification:**
- `grep -i 'film.format\|super.?8\|8mm\|super.?16\|roi_ratio\|threshold' CLAUDE.md` returns no matches

## System-Wide Impact

- **Interaction graph:** `renderer.js` → IPC → `main.js` → spawn → `stabilizer_cli.py` → `stabilize_folder()` — the `film_format` parameter flows through all layers and must be removed from each. The `anchor` parameter already flows through all layers via `manual_anchor` plumbing.
- **Error propagation:** If template matching fails on all frames, `stabilize_folder()` raises `RuntimeError` → CLI emits `{"type": "error"}` → Electron shows error in UI. This chain is unchanged.
- **API surface parity:** The CLI is the only programmatic interface. Removing `--film-format`, `--roi`, `--threshold` and requiring `--anchor-x/y` is a breaking change for any scripts using the CLI directly.
- **Unchanged invariants:** Output folder naming (`_ESTABILIZADO`), report file (`stabilization_report.txt`), JPEG/PNG quality handling, border mode, progress reporting protocol — all unchanged.

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| Template patch size from a raw click point (no contour bounding box) may be too small or too large | Use a fixed radius (e.g., 60px) around the click point. This is tunable later without API changes. |
| Users accustomed to auto-detection may be confused by the mandatory click | Preview hint text clearly instructs them to click. The workflow is actually simpler — one click vs. choosing a format. |
| CLI breaking change for existing scripts | Document in release notes. The old `--film-format` flag was niche; the CLI is primarily used by the Electron wrapper. |
| Preview image size for large frames (3500+ px wide) | Preview already resizes for display. Keep current resize behavior — just show full frame width instead of 40% crop. |

## Sources & References

- Related plans: `docs/plans/2026-04-05-001-fix-8mm-detection-and-debug-frames-plan.md` (created the format-specific debug frames)
- Related plans: `docs/plans/2026-04-08-002-fix-8mm-single-perf-anchor-and-preview-plan.md` (added the manual anchor click UI)
