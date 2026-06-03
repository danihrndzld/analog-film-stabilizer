---
title: "fix: Reduce 8mm perforation detection failures and add debug-frames diagnostic"
type: fix
status: active
date: 2026-04-05
origin: docs/brainstorms/2026-04-05-8mm-detection-failures-requirements.md
---

# fix: Reduce 8mm Perforation Detection Failures + Debug Frames

## Overview

The `8mm` film format detection currently misses ~10% of frames due to a rigid
`h//2` vertical split that bisects perforations near the midpoint, combined with
overly strict filter thresholds. This plan fixes the detection geometry and
filter values, and adds an optional `--debug-frames` diagnostic output to make
future failures inspectable.

## Problem Frame

Diego processes 3,500–3,900 frame batches and sees ~367 failed detections per
run. Interpolation covers the gap but propagates positioning error to neighboring
frames. The root cause is geometric: splitting the ROI at exactly `h//2` produces
incomplete contours when a perforation falls near that line, causing it to fail
the area/fill filters. Secondary causes are filter thresholds calibrated too
tightly for real-world scan variation. See origin document for full analysis.

## Requirements Trace

- R1. Replace `h//2` split with full-ROI scan + top-2 by score, tracking rejection reasons
- R2. Relax aspect ratio lower bound from 0.40 → 0.25 for `8mm`/`super16`
- R3. Relax fill ratio from 0.75 → 0.65 for `8mm`/`super16`
- R4. Fix `thresh_band()` Otsu fallback to also trigger on all-white output (>95% white)
- R5. Fix centroid-x filter to use `cx` (image moments) not bounding rect `x`
- R6. Add `--debug-frames DIR` to CLI — saves annotated ROI-crop JPEG for each failed frame
- R7. Debug images saved for failed frames only
- R8. Expose debug folder picker in Electron UI advanced params section

## Scope Boundaries

- No changes to the stabilization pass (interpolation, warpAffine, output writing)
- No changes to `super8` filter values (single-perf path stays untouched)
- No ML or template-matching approach
- Debug UI is a path input + browse button only — no in-app image viewer
- `super16` uses the same 2-perf detection path as `8mm` and receives the same fixes

## Context & Research

### Relevant Code and Patterns

- Detection logic: `src/perforation_stabilizer_app.py` — `_best_contour()` (lines 40–74), `detect_perforation()` (lines 77–145), nested `thresh_band()` helper (lines 90–106)
- CLI entry point: `src/stabilizer_cli.py` — argparse setup (lines 32–41), `stabilize_folder()` call (lines 44–56)
- IPC parameter flow: renderer collects DOM values → `window.api.startProcess(opts)` → preload forwards via `ipcRenderer.invoke('start-process', opts)` → `main.js` builds CLI args array from `opts` fields and spawns process
- Existing folder-picker pattern: `browseInput()` / `browseOutput()` in `electron/renderer/renderer.js` (lines 102–113) both call `window.api.openFolder()` — identical pattern for debug folder
- Advanced params section: `<details id="paramsSection">` in `electron/renderer/index.html` (lines 129–170) — `.params-body` already contains a `.params-grid` of number inputs; debug folder row goes below the grid
- `main.js` args construction at lines 126–147 — two branches (packaged + dev) both build the same `args` array; both need the `--debug-frames` conditional

### Institutional Learnings

- No `docs/solutions/` directory exists in this repo; no prior learnings to carry forward

### External References

- No external research needed — OpenCV contour API and Electron IPC patterns are fully established in the codebase

## Key Technical Decisions

- **Full-ROI scan over split-band**: `detect_perforation()` for `8mm`/`super16` calls `thresh_band()` on the entire ROI once, then passes the result to `_best_contour()` with `top_n=2`. Candidates are separated by y-coordinate after scoring rather than before thresholding. This eliminates the midpoint bisection failure mode. (see origin: `docs/brainstorms/2026-04-05-8mm-detection-failures-requirements.md`)
- **Format-specific filters via call-site params**: `_best_contour()` accepts `aspect_min` and `fill_min` keyword arguments with existing defaults (0.40 / 0.75). The `8mm`/`super16` call site passes 0.25 / 0.65. `super8` call sites pass nothing, preserving current behavior.
- **Rejection tracking inside `_best_contour()`**: A `collect_rejections` flag causes the function to build a `[(bounding_rect, reason_str)]` list for each disqualified contour. This list is returned alongside the candidates when the flag is set.
- **Debug image generation inside `detect_perforation()`**: When `debug_dir` and `frame_name` are provided and detection returns `None`, the function saves the annotated debug JPEG before returning. Keeping this inside `detect_perforation()` avoids threading debug state back through `stabilize_folder()`.
- **Both `main.js` branches need the debug-frames arg**: The packaged binary path and the dev python3 path both construct args the same way; the conditional `if (opts.debugFrames)` must be added to both.

## Open Questions

### Resolved During Planning

- **Debug image format/resolution**: ROI crop only, JPEG q80. Compact, sufficient for diagnosing rejection reasons; keeps per-image size well under 100KB at 892×3040px ROI. (see origin: R6)
- **Single-candidate fallback for 8mm**: Preserve current behavior — if only one contour qualifies, use its centroid as the anchor rather than failing the frame. This is intentional (one perf may be obstructed).
- **thresh_band saturation check scope**: Applies only to `thresh_band()`, which is only called from the `8mm`/`super16` path. The `super8` path has its own Otsu + adaptive sequence (lines 129–145) and is not affected.

### Deferred to Implementation

- **Exact threshold for "all-white" saturation check**: `countNonZero > 0.95 * total_pixels` is the direction; the implementer should verify this ratio works against actual failing frames if sample data is available.
- **`cv2.putText` font size for debug overlay**: Depends on actual ROI dimensions at runtime; implementer should size it so the frame filename is legible at typical scanner resolutions.

## High-Level Technical Design

> *This illustrates the intended approach and is directional guidance for review, not implementation specification. The implementing agent should treat it as context, not code to reproduce.*

```
detect_perforation() for 8mm/super16 — new flow:

  full_roi = frame[:, :roi_w]
  binary = thresh_band(full_roi)         # single call on full ROI

  thresh_band() — updated fallback logic:
    Otsu → if all-black OR all-white → adaptive fallback

  candidates, rejections = _best_contour(
      binary, roi_w, top_n=2,
      aspect_min=0.25, fill_min=0.65,
      collect_rejections=True
  )

  _best_contour() — updated filter order:
    for each contour:
      area check        → reject("area")
      compute cx,cy     ← MOVED UP (before x-position filter)
      cx > 0.70*roi_w   → reject("centroid-x")
      aspect check      → reject("aspect")
      fill check        → reject("fill")
      add to candidates

  if len(candidates) == 2:
      pt_top = candidate with smaller cy
      pt_bot = candidate with larger cy
      return midpoint

  if len(candidates) == 1:
      return that centroid        # single-perf fallback

  if len(candidates) == 0:
      if debug_dir:
          _save_debug_frame(full_roi, rejections, frame_name, debug_dir)
      return None
```

## Implementation Units

- [ ] **Unit 1: Extend `_best_contour()` with format-specific filters and rejection tracking**

  **Goal:** Make `_best_contour()` accept `aspect_min`, `fill_min`, and `collect_rejections` params; move centroid computation before the x-position filter; return rejection reasons when requested.

  **Requirements:** R2, R3, R5

  **Dependencies:** None

  **Files:**
  - Modify: `src/perforation_stabilizer_app.py`
  - Test: `tests/test_detection.py` (create)

  **Approach:**
  - Add keyword params `aspect_min=0.40`, `fill_min=0.75`, `collect_rejections=False` to `_best_contour()`
  - Move centroid computation (`cv2.moments`) before the `x > roi_w * 0.70` check; replace `x` with `cx` in that guard
  - When `collect_rejections=True`, accumulate `(x, y, bw, bh, reason_str)` tuples for every disqualified contour
  - Return signature matrix (all combinations must be handled):
    - `top_n=1, collect_rejections=False` → `(cx, cy) or None` (current behavior, unchanged)
    - `top_n>1, collect_rejections=False` → `list of (cx, cy)` up to top_n length (current behavior, unchanged)
    - `top_n=1, collect_rejections=True` → `((cx, cy) or None, rejections_list)`
    - `top_n>1, collect_rejections=True` → `(candidates_list, rejections_list)`
    - In other words: `collect_rejections=True` always wraps the first return value in a tuple with the rejections list; callers that pass it must always unpack both values

  **Patterns to follow:**
  - Existing `_best_contour()` structure at `src/perforation_stabilizer_app.py:40–74`

  **Test scenarios:**
  - Happy path: synthetic binary image with one rectangular blob meeting all filters → returns its centroid
  - Edge case — aspect ratio boundary: contour with aspect 0.30 rejected when `aspect_min=0.40`, passes when `aspect_min=0.25`
  - Edge case — fill ratio boundary: contour with fill 0.67 rejected at `fill_min=0.75`, passes at `fill_min=0.65`
  - Edge case — centroid vs bounding rect: contour whose bounding rect left edge is at 72% of roi_w but whose centroid cx is at 65% → passes (was previously rejected with the old `x` check)
  - Rejection tracking: `collect_rejections=True` returns non-empty rejections list with correct reason string for each disqualified contour

  **Verification:**
  - All existing call sites (super8 path) continue to work without passing new params — backward-compatible defaults

---

- [ ] **Unit 2: Fix 8mm/super16 detection path in `detect_perforation()` and `thresh_band()`**

  **Goal:** Replace the `h//2` split with a full-ROI scan; fix the Otsu saturation fallback; wire format-specific filter values.

  **Requirements:** R1, R2, R3, R4

  **Dependencies:** Unit 1

  **Files:**
  - Modify: `src/perforation_stabilizer_app.py`
  - Test: `tests/test_detection.py`

  **Approach:**
  - In `thresh_band()`: after the existing `countNonZero == 0` check, add an `elif countNonZero > 0.95 * t.size` branch that also runs the adaptive fallback
  - In the `8mm`/`super16` branch of `detect_perforation()`: remove the `mid = h // 2` split; call `thresh_band(roi)` once on the full ROI; call `_best_contour(..., top_n=2, aspect_min=0.25, fill_min=0.65, collect_rejections=True)`
  - Assign top/bottom roles by sorting the two candidates by cy
  - **Remove the `+ mid` y-offset** from any midpoint computation (currently lines 120 and 125: `pt_bot[1] + mid`). This offset was only valid when bottom-half y-coordinates were band-relative; in the full-ROI scan all `cy` values are already full-frame coordinates, so adding `mid` would silently produce wrong anchor coordinates.
  - Pass `rejections` through to the None branch for use in Unit 3
  - Store `rejections` in a local variable so Unit 3 can read it (e.g., return early from detection if None and debug needed)

  **Patterns to follow:**
  - `thresh_band()` fallback at `src/perforation_stabilizer_app.py:97–106`
  - Existing `pt_top` / `pt_bot` averaging logic at lines 117–126 (same math, different candidate source)

  **Test scenarios:**
  - Happy path — two perfs: synthetic 8mm frame with two rectangular blobs at y=25% and y=75% of frame height → returns their midpoint
  - Root-cause fix: two rectangular blobs where one straddles the original `h//2` line → both are now detected and midpoint returned (was previously None)
  - Single-perf fallback: only one blob qualifies → returns that centroid, not None
  - Zero perfs: no blobs qualify → returns None
  - Otsu saturation: synthetic band that Otsu thresholds to all-white → thresh_band triggers adaptive fallback instead of returning garbage
  - Super8 regression: `detect_perforation()` called with `film_format='super8'` is unaffected by the 8mm path changes

  **Verification:**
  - Failed detection count on the problem batch drops significantly (target: from ~367 to under 50)
  - `super8` behavior is identical before and after

---

- [ ] **Unit 3: Add debug image generation for failed detections**

  **Goal:** When `debug_dir` is provided and detection returns None, save an annotated JPEG of the ROI crop showing all contours and rejection reasons.

  **Requirements:** R6, R7

  **Dependencies:** Unit 2 (rejection reasons available from updated `_best_contour()`)

  **Files:**
  - Modify: `src/perforation_stabilizer_app.py`
  - Modify: `src/stabilizer_cli.py`
  - Test: `tests/test_detection.py`

  **Approach:**
  - Add a module-level helper `_save_debug_frame(roi_bgr, rejections, frame_name, debug_dir)`: draws all rejection bounding rects in red with reason text, adds frame filename as a text overlay at the top, saves as `{frame_name}_debug.jpg` at quality 80
  - In `detect_perforation()`: add optional params `debug_dir=None`, `frame_name=''`; call `_save_debug_frame()` just before **every** `return None` site (both the `8mm`/`super16` path and the `super8` path at the end of the function). For `super8`, `rejections` comes from `_best_contour(..., collect_rejections=True)` — add `collect_rejections=True` to both the Otsu and adaptive `_best_contour()` calls in the `super8` path when `debug_dir` is set, or unconditionally. Pass `rejections=[]` as a safe default if the `super8` adaptive fallback also returned None. Debug works for all film formats.
  - In `stabilize_folder()`: add optional `debug_dir=None` param; pass `debug_dir=debug_dir` and `frame_name=os.path.basename(f)` into each `detect_perforation()` call; create the debug dir with `os.makedirs(..., exist_ok=True)` at the start if `debug_dir` is set
  - In `stabilizer_cli.py`: add `--debug-frames` argparse argument (optional, default `None`); pass it as `debug_dir=args.debug_frames` to `stabilize_folder()`

  **Patterns to follow:**
  - `stabilize_folder()` parameter additions follow the existing pattern of `roi_ratio`, `threshold`, etc. at `src/perforation_stabilizer_app.py:148–150`
  - Argparse additions follow existing pattern at `src/stabilizer_cli.py:33–40`

  **Test scenarios:**
  - Happy path: call `stabilize_folder()` with `debug_dir` set on a batch containing one failing frame → one `_debug.jpg` file created in debug_dir
  - Isolation: successful detections produce no debug file
  - Naming: debug file name matches source frame basename with `_debug` suffix
  - Content (smoke): debug JPEG is readable by `cv2.imread` and has dimensions matching the ROI width × frame height
  - Error path: `_save_debug_frame()` raises an OS error (e.g., non-writable path) → implementer must decide between propagating (fails the run) or catching and logging a warning; whichever is chosen must be consistent with verification expectations

  **Verification:**
  - Every frame filename appearing in the `Sin detección` log has a corresponding `{name}_debug.jpg` in the debug directory
  - No debug files exist for frames that were successfully detected

---

- [ ] **Unit 4: Wire `debugFrames` through Electron main process**

  **Goal:** `main.js` passes `--debug-frames` to the spawned CLI process when `opts.debugFrames` is a non-empty string.

  **Requirements:** R8

  **Dependencies:** Unit 3 (CLI arg must exist before wiring it)

  **Files:**
  - Modify: `electron/main.js`

  **Approach:**
  - In `ipcMain.handle('start-process', ...)`, after the existing `args` array is built in both the packaged (`if (app.isPackaged)`) and dev (`else`) branches, add a conditional push: if `opts.debugFrames` is truthy, append `'--debug-frames'` and `opts.debugFrames` to `args`
  - No changes to `preload.js` — `startProcess(opts)` already forwards the full opts object without filtering

  **Patterns to follow:**
  - Existing args construction at `electron/main.js:126–148` — identical pattern in both branches

  **Test scenarios:**
  - Integration: `start-process` IPC called with `{ ..., debugFrames: '/tmp/debug' }` → spawned process receives `--debug-frames /tmp/debug` in its argv
  - Omission: `start-process` called with `debugFrames: ''` or `debugFrames: undefined` → `--debug-frames` flag absent from argv

  **Verification:**
  - With `debugFrames` set, the CLI process receives the flag and writes debug images to the specified directory
  - With `debugFrames` empty, no `--debug-frames` flag in argv, CLI behaves as before

---

- [ ] **Unit 5: Add debug folder picker to Electron UI**

  **Goal:** Add a "Depuración" path row and browse button inside the advanced params `<details>` section, wired to `startProcess()`.

  **Requirements:** R8

  **Dependencies:** Unit 4

  **Files:**
  - Modify: `electron/renderer/index.html`
  - Modify: `electron/renderer/renderer.js`

  **Approach:**
  - In `index.html`: inside `.params-body`, insert a new `<div class="path-row">` **before** the `</div>` that closes `.params-body` (currently line 169 — insert at line 169 to push the closing tag down, keeping the row inside the collapsible section). It contains a label ("Depuración (frames fallidos)"), a `<input class="path-input" id="debugFramesPath" ...>`, and a browse button (`id="browseDebug"`). Do not insert after line 169 — that places the row outside the `<details>` section entirely.
  - In `renderer.js`:
    - Add DOM ref: `const debugFramesPathEl = document.getElementById('debugFramesPath')`
    - Add `browseDebug()` function following the same pattern as `browseOutput()` (calls `window.api.openFolder()`, sets `debugFramesPathEl.value`)
    - Wire `document.getElementById('browseDebug').addEventListener('click', browseDebug)`
    - In `startProcess()`, add `debugFrames: debugFramesPathEl.value.trim()` to the opts object passed to `window.api.startProcess()`

  **Patterns to follow:**
  - `browseOutput()` and its event listener at `electron/renderer/renderer.js:107–113`
  - Existing `.path-row` HTML structure at `electron/renderer/index.html:101–114`

  **Test scenarios:**
  - Test expectation: none — pure DOM/IPC wiring change. Manual verification: open the app, expand Advanced Params, confirm the debug folder row is visible, click Elegir, select a folder, run a job, verify debug images appear in that folder for failed frames.

  **Verification:**
  - Debug folder field is visible in the expanded Advanced Params section
  - Leaving the field empty produces no `--debug-frames` flag (Unit 4 behavior)
  - Selecting a folder and running a job produces debug images for failed detections

---

## System-Wide Impact

- **Unchanged invariants:** `super8` detection logic, the stabilization pass, output file naming, and the report format are all unchanged. The `stabilizer_cli.py` `--film-format` choices and all existing arguments remain backward-compatible.
- **Interaction graph:** `detect_perforation()` is called only from `stabilize_folder()`. No other callers exist in the codebase.
- **Error propagation:** If `_save_debug_frame()` raises (e.g., debug dir not writable), the exception will propagate through `detect_perforation()` and surface as an error in the UI. The implementer should decide whether to wrap it in a try/except to degrade gracefully (log a warning, skip the debug image, continue processing).
- **State lifecycle risks:** Debug images are written during the first pass (detection). If the process is cancelled mid-run, partial debug output will exist in the debug dir — this is acceptable.
- **API surface parity:** The `--debug-frames` flag is added to `stabilizer_cli.py` for CLI users and wired through the Electron UI. No other interfaces exist.

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| Full-ROI scan picks the same contour twice as top-2 | Sort candidates by score and deduplicate by checking that top-2 cy values differ by at least N pixels (e.g., 10% of frame height) before averaging |
| Otsu 95% threshold too aggressive — triggers adaptive when Otsu was actually correct | The 95% value is conservative; validate against a sample of frames if available. Adaptive is a safe fallback in practice. |
| Debug images written for all frames accidentally (missing filter) | Unit 3 test explicitly verifies no debug file for successful detections |
| `cv2.putText` on ROI crop too small to read | Use a font scale proportional to ROI height; verify readability at 892px wide |

## Documentation / Operational Notes

- No changes to `stabilization_report.txt` format — failed detection count is still reported
- Diego should be told to enable "Depuración" folder in Advanced Params to diagnose any remaining failures after this fix

## Sources & References

- **Origin document:** [docs/brainstorms/2026-04-05-8mm-detection-failures-requirements.md](docs/brainstorms/2026-04-05-8mm-detection-failures-requirements.md)
- Related code: `src/perforation_stabilizer_app.py:40–145`, `src/stabilizer_cli.py:32–58`, `electron/main.js:117–210`, `electron/renderer/renderer.js:156–176`
