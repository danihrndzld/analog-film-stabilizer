---
title: "fix: Replace 8mm midpoint anchor with single-perf reference + interactive preview picker"
type: fix
status: active
date: 2026-04-08
---

# fix: Replace 8mm midpoint anchor with single-perf reference + interactive preview picker

## Overview

8mm Regular stabilization is erratic because the anchor position alternates between two different
coordinate spaces frame-to-frame: when both perforations are detected the anchor is their midpoint
(vertically centred between them), but when only one is detected the anchor snaps to that perf's
centroid — a jump of roughly half the inter-perf distance (~760 px at typical scanner resolution).
The fix is to always lock to the **topmost** single perforation, eliminating the inconsistency.

Separately, Diego wants a preview panel that shows the detected reference point on the first frame
before the batch runs, with the ability to click-to-override the anchor position for finer control.

## Problem Frame

The plan 001 fix (full-ROI scan, relaxed filters) reduced missed detections, but introduced a new
consistency failure: a frame where both perfs are clearly visible produces a midpoint anchor at
~y=1520, while a frame where only the top perf is detectable produces an anchor at ~y=600. After
the median computation, `target_y` sits somewhere between these values and neither group of frames
aligns cleanly. The result is residual jitter or large systematic offsets depending on the ratio
of 1-perf vs 2-perf frames in the batch.

Diego confirmed: stabilising against a single consistent perforation reference would solve this.
He also requests a preview screen inspired by approaches like Ben Heckendorn's OpenCV sprocket
detector, allowing the user to see and fine-tune the detected reference before committing to a run.

## Requirements Trace

- R1. 8mm format always returns the **topmost** qualifying perforation as anchor (min cy among candidates), never a midpoint
- R2. Anchor position is consistent frame-to-frame regardless of whether 1 or 2 perfs are detected in a given frame
- R3. A preview panel appears after folder selection, showing an annotated ROI crop of the first frame with the detected anchor marked
- R4. The preview runs automatically on folder drop/browse; a "Actualizar" button re-runs with current ROI/threshold params
- R5. User can click the preview image to manually override the anchor position
- R6. When a manual anchor is set, it is used as `target_x/target_y` in batch processing (bypassing median computation)
- R7. A "Restablecer" button clears the manual override and reverts to auto-detected anchor

## Scope Boundaries

- `super16` format is NOT changed — it retains midpoint anchor behaviour (Diego has not reported issues with it)
- `super8` format is NOT changed
- The per-frame detection pass still runs in full even when a manual anchor is set; only the target computation changes
- Preview panel is read-only except for the click-to-set-anchor gesture — no drag, no zoom, no crop editing
- Preview only loads the **first** frame of the selected folder; it does not scan or preview all frames
- No changes to the stabilization pass, output format, or report structure

## Context & Research

### Relevant Code and Patterns

- Detection logic: `src/perforation_stabilizer_app.py` — `detect_perforation()` 8mm path (lines 217–256); the two-candidate branch is the only site to change
- Candidate selection: `_best_contour()` already returns a `list` of up to `top_n` `(cx, cy)` tuples sorted by score; the topmost-by-cy selection happens in the caller, not inside `_best_contour()`
- Debug image generation: `_save_debug_frame()` (lines 121–169) — pattern to follow for the preview image generator; accepts `roi_bgr`, `rejections`, `frame_name`, saves a JPEG annotated with bounding rects and labels
- Batch target computation: `stabilize_folder()` lines 321–328 — `target_x = float(np.median(...))` is the only line to bypass when a manual anchor is provided
- CLI argparse pattern: `src/stabilizer_cli.py` lines 1–end — all existing args use `add_argument`; the preview mode and manual anchor args follow the same pattern
- IPC invoke pattern: `ipcMain.handle('start-process', ...)` in `electron/main.js` (lines 117–212) — same request/response shape used for the new `preview-frame` handler
- contextBridge pattern: `electron/preload.js` lines 6–38 — all new API methods added here following existing conventions
- Folder selection flow: `setInputFolder()` in `electron/renderer/renderer.js` (lines 131–152) — preview trigger hooks here

### Institutional Learnings

- No `docs/solutions/` entries exist for this project yet

### External References

- No external research needed — all patterns (OpenCV drawing, Electron IPC, argparse subcommands) are established in the codebase

## Key Technical Decisions

- **Topmost by cy, not highest score**: Using `min(candidates, key=lambda p: p[1])` selects the perf at the smallest y value (top of image). Score-based `top_n=1` would be non-deterministic when both perfs are equally well-lit — score could flip between frames. Spatial position is stable.
- **Keep scanning top_n=2 in the 8mm path**: We still want `_best_contour(..., top_n=2)` to maximise the chance of finding at least one qualifying candidate on difficult frames. We then pick the topmost from the result list rather than averaging them.
- **super16 unchanged**: Super16 is a different film format with different frame geometry. Diego has not reported instability there. Changing both simultaneously would make it harder to isolate any regression.
- **Preview generates an annotated ROI-crop JPEG via Python**: Consistent with the existing `_save_debug_frame` approach. Python writes to a `tmpfile.NamedTemporaryFile` path returned in the IPC response; Electron loads it as a `file://` URL in an `<img>` tag. No base64 encoding needed.
- **Preview auto-triggers on folder selection**: Removes friction — user drops a folder and immediately sees whether detection works on the first frame. A "Actualizar" button handles re-runs after param adjustment.
- **Manual anchor replaces only the target, not the per-frame detections**: `stabilize_folder()` still runs the full detection pass so that per-frame positions are accurate. The manual anchor only overrides `target_x/target_y`. This means the stabilization math is identical — only the destination point changes.
- **`--mode` arg in CLI** with `batch` (default) and `preview` choices: cleanly separates the preview single-frame path from the batch path without adding complexity to the existing arg structure.

## Open Questions

### Resolved During Planning

- **Which perf to anchor to — top or bottom?** Top (min cy). Both would work equally well for consistency; top is chosen because in typical 8mm scan setups the top perf is more often in frame than the bottom one.
- **Should the preview scale/crop the ROI strip?** Display the full ROI-strip JPEG (same dimensions as debug images) scaled via CSS `max-height`. This matches the existing pattern and avoids a separate Python crop operation.
- **Does clicking the preview panel need sub-pixel precision?** No. The frame is 4056px wide; at typical UI widths the image scales ~5:1. A click accuracy of ±5px in UI space maps to ±25px in frame space — acceptable for a reference-point picker.

### Deferred to Implementation

- **Exact tmpfile location for preview JPEG**: Use Python `tempfile.mkstemp` with a `.jpg` suffix; caller is responsible for cleanup on app quit or next preview run.
- **Window height adjustment for preview panel**: Current window is 780×700px. Implementer should determine if the window needs `minHeight` increase or if CSS scroll handles the added content.
- **Loading spinner / timeout for preview IPC**: If the first frame is large (14 MB JPEG), detection may take 1–2 s. Implementer should add a brief "Analizando…" loading state.

## High-Level Technical Design

> *This illustrates the intended approach and is directional guidance for review, not implementation specification. The implementing agent should treat it as context, not code to reproduce.*

### Anchor fix — before vs after

```
── Current 8mm path ──────────────────────────────────────────────────
candidates = _best_contour(binary, roi_w, top_n=2, ...)   # 0, 1 or 2 results
if len == 2:  return MIDPOINT of (pt_top, pt_bot)   ← anchors inconsistently
if len == 1:  return that centroid                  ← different y-space!
if len == 0:  return None

── Fixed 8mm path ─────────────────────────────────────────────────────
candidates = _best_contour(binary, roi_w, top_n=2, ...)   # same scan
if len >= 1:  return candidate with LOWEST cy (topmost)   ← always same space
if len == 0:  return None
```

### Preview flow

```
[Folder dropped]
      │
      ▼
setInputFolder(path)
  │  auto-detects first frame path
  │
  ▼
window.api.previewFrame({ framePath, roi, threshold, filmFormat })
  │  IPC → main.js 'preview-frame' handler
  │  spawns: python3 stabilizer_cli.py --mode preview
  │                                    --frame-path <path>
  │                                    --preview-out <tmpfile>
  │                                    --roi N --threshold N --film-format X
  │  Python: detect_perforation() → _annotate_roi_preview() → save JPEG
  │  stdout: {"type":"preview","detected":true,"cx":412,"cy":634,"previewPath":"/tmp/..."}
  │
  ▼
Renderer receives { detected, cx, cy, previewPath }
  previewAnchor = detected ? { x: cx, y: cy } : null
  <img src="file://{previewPath}">  (annotated ROI JPEG)
  status label: "Referencia detectada en (412, 634)" or "No detectado"

[User clicks preview image]
  │  compute frame coords from click + image scale factor
  ▼
  previewAnchor = { x: clickX_frame, y: clickY_frame }
  overlay dot redraws at click position

[User clicks Estabilizar]
  startProcess({ ..., manualAnchorX: previewAnchor?.x, manualAnchorY: previewAnchor?.y })
  CLI receives --manual-anchor-x 412 --manual-anchor-y 634
  stabilize_folder() uses these as target_x/target_y, skips median
```

## Implementation Units

- [ ] **Unit 1: Fix 8mm to always use topmost single-perf anchor**

  **Goal:** Eliminate the midpoint-vs-centroid inconsistency by always returning `min(candidates, key=cy)` in the 8mm path of `detect_perforation()`.

  **Requirements:** R1, R2

  **Dependencies:** None

  **Files:**
  - Modify: `src/perforation_stabilizer_app.py`
  - Modify: `tests/test_detection.py` (update or create)

  **Approach:**
  - In the `8mm`/`super16` branch of `detect_perforation()`, replace the `if len == 2 / if len == 1` branching with a single `if len >= 1` block that selects `min(candidates, key=lambda p: p[1])` and returns that point
  - The `top_n=2` call to `_best_contour()` stays unchanged — we still want up to 2 candidates to maximise recall; we just no longer average them
  - Update the docstring on `detect_perforation()` to document the new 8mm behaviour: "returns the topmost qualifying perforation centroid"
  - `super16` shares the same code path — this change affects it too; document this in the code comment

  **Patterns to follow:**
  - Existing `sorted(candidates, key=lambda p: p[1])` at `src/perforation_stabilizer_app.py` line 245 — same comparator, `min()` instead of index `[0]` after sort

  **Test scenarios:**
  - Happy path — 2 perfs detected: synthetic binary with blobs at cy=500 and cy=2500 → returns the blob at cy=500, NOT their midpoint cy=1500
  - Happy path — 1 perf detected: only one blob qualifies → returns that centroid (same as before)
  - Consistency check: two frames, frame A has 2 perfs (top at cy=500), frame B has 1 perf (top at cy=510) → both return anchor near cy=500..510, delta < 15px (no large jump)
  - Regression — super8 unaffected: `detect_perforation()` called with `film_format='super8'` returns same result before and after this change

  **Verification:**
  - Running the 257 test frames in `EXPORT TEST FRAMES/` produces a tight cluster of anchor y-values with no bimodal distribution (former midpoints at ~y=1500 vs single-perf at ~y=600)
  - Failed-detection count does not increase compared to the current code

---

- [ ] **Unit 2: Add annotated preview image generator in Python backend**

  **Goal:** New `_annotate_roi_preview()` function that produces an annotated ROI-crop JPEG for a detected (or failed) anchor — suitable for display in the UI preview panel.

  **Requirements:** R3

  **Dependencies:** Unit 1

  **Files:**
  - Modify: `src/perforation_stabilizer_app.py`

  **Approach:**
  - Add module-level function `_annotate_roi_preview(roi_bgr, anchor, rejections, frame_name)` → `np.ndarray`
  - The function draws on a copy of `roi_bgr`:
    - ROI boundary rectangle (outer edge of the strip) in a neutral color to communicate the search area
    - If `anchor` is not None: a crosshair (horizontal + vertical lines) at `(anchor[0], anchor[1])` in green, with a small filled circle at the intersection and a "DETECTADO" label
    - If `anchor` is None: all rejection bounding rects in red with reason labels (same as `_save_debug_frame`) and a "NO DETECTADO" overlay
    - Source frame filename as a label in the top-left corner (same as `_save_debug_frame`)
  - Returns the annotated BGR image (does not write to disk — caller handles saving)
  - Font scaling follows the existing `h / 3000.0` pattern in `_save_debug_frame`

  **Patterns to follow:**
  - `_save_debug_frame()` at `src/perforation_stabilizer_app.py:121–169` — same drawing primitives, font scaling, and error-resilience approach

  **Test scenarios:**
  - Happy path — detected: call with a synthetic ROI array and a valid anchor → returned image has same dimensions as input, is a valid numpy array, contains non-zero pixels near the anchor coordinates (smoke test)
  - Failed detection: call with `anchor=None` and one rejection → image contains red bounding rect pixels (smoke test)
  - Test expectation: output image dtype and shape match the input `roi_bgr` — no accidental resize or channel change

  **Verification:**
  - The annotated image can be loaded by `cv2.imread` after being saved to disk by the caller
  - Crosshair is visually centred on the anchor in the saved file (manual spot-check)

---

- [ ] **Unit 3: Add `--mode preview` and `--manual-anchor-x/y` to CLI**

  **Goal:** Expose preview-frame detection and manual-anchor override through `stabilizer_cli.py` so the Electron process can invoke both.

  **Requirements:** R3, R4, R6

  **Dependencies:** Unit 2

  **Files:**
  - Modify: `src/stabilizer_cli.py`
  - Modify: `src/perforation_stabilizer_app.py` (`stabilize_folder` signature)

  **Approach:**

  *Preview mode:*
  - Add `--mode` arg with choices `['batch', 'preview']`, default `'batch'`
  - Add `--frame-path` arg (path to a single JPEG/PNG) — required when `--mode preview`
  - Add `--preview-out` arg (output path for annotated JPEG) — required when `--mode preview`
  - In `preview` mode: load the frame with `cv2.imread`, call `detect_perforation()` with current `--roi`/`--threshold`/`--film-format` values, call `_annotate_roi_preview()`, save result to `--preview-out` at JPEG quality 85, emit one JSON line to stdout: `{"type":"preview","detected":bool,"cx":N_or_null,"cy":N_or_null,"previewPath":"..."}`
  - Collect rejections in preview mode (pass `debug_dir` / use `collect_rejections=True` path) so `_annotate_roi_preview` can show them when detection fails

  *Manual anchor override:*
  - Add `--manual-anchor-x` and `--manual-anchor-y` args (float, default `None`) to the batch mode arg list
  - Pass as `manual_anchor=(x, y)` to `stabilize_folder()` when both are provided
  - In `stabilize_folder()`: add `manual_anchor=None` keyword param; if not None, use `manual_anchor[0]` / `manual_anchor[1]` as `target_x/target_y` instead of computing the median — add a log line: `"Usando referencia manual: x=N, y=N"`

  **Patterns to follow:**
  - Existing `add_argument` calls in `src/stabilizer_cli.py`
  - `stabilize_folder()` keyword param additions following the pattern of `debug_dir=None`, `jpeg_quality=0`, etc.

  **Test scenarios:**
  - Preview mode — detected: invoke CLI with `--mode preview --frame-path <test_frame> --preview-out /tmp/out.jpg --film-format 8mm` → stdout contains valid JSON with `detected=true`, `cx` and `cy` are numeric, `/tmp/out.jpg` exists
  - Preview mode — bad path: `--frame-path /nonexistent.jpg` → stdout JSON with `detected=false`, no crash
  - Manual anchor — batch: `--manual-anchor-x 412 --manual-anchor-y 634` passed to a batch run → log contains "Usando referencia manual", `target_x=412.0`, `target_y=634.0` in the report (not median of detections)
  - Manual anchor absent: `--manual-anchor-x` and `--manual-anchor-y` both omitted → `stabilize_folder` uses median as before (no regression)

  **Verification:**
  - `python3 src/stabilizer_cli.py --mode preview --frame-path "EXPORT TEST FRAMES/REG8mm-0001.jpg" --preview-out /tmp/prev.jpg --film-format 8mm` exits 0 and produces a non-empty JPEG

---

- [ ] **Unit 4: Add `preview-frame` IPC handler and preload bridge**

  **Goal:** Expose preview-frame as a callable from the renderer via `window.api.previewFrame()`.

  **Requirements:** R3, R4

  **Dependencies:** Unit 3

  **Files:**
  - Modify: `electron/main.js`
  - Modify: `electron/preload.js`

  **Approach:**

  *main.js:*
  - Add `ipcMain.handle('preview-frame', async (event, opts) => { ... })` following the same packaged/dev binary branching as `'start-process'`
  - Build args: `['--mode', 'preview', '--frame-path', opts.framePath, '--preview-out', opts.previewOut, '--roi', ..., '--threshold', ..., '--film-format', ...]`
  - Spawn the process, collect all stdout, parse the single JSON line emitted in preview mode
  - Return the parsed object `{ detected, cx, cy, previewPath }` as the IPC result (no streaming needed — preview is a one-shot operation)
  - Handle spawn errors and non-zero exit codes by returning `{ detected: false, error: '...' }`
  - Generate the `previewOut` tmp path in main.js using Node's `os.tmpdir()` + a fixed filename like `preview_anchor.jpg`; caller does not need to manage it

  *preload.js:*
  - Add `previewFrame: (opts) => ipcRenderer.invoke('preview-frame', opts)` to the `contextBridge.exposeInMainWorld('api', {...})` object

  **Patterns to follow:**
  - `ipcMain.handle('start-process', ...)` at `electron/main.js:117–212` — same packaged/dev branching
  - Existing `invoke` methods in `electron/preload.js` (e.g., `openFolder`, `startProcess`)

  **Test scenarios:**
  - Integration: invoke `preview-frame` IPC with a valid frame path and `film-format: '8mm'` → returns object with `detected` bool and `previewPath` pointing to a file that exists on disk
  - Error path: invoke with a non-existent `framePath` → returns `{ detected: false }` without crashing the main process

  **Verification:**
  - In dev mode (`npm start`), dropping a folder triggers the IPC and the renderer receives a preview result within 3 s for a typical 14 MB frame

---

- [ ] **Unit 5: Add preview panel to Electron UI**

  **Goal:** Show the annotated first-frame ROI preview immediately after folder selection, display the detected anchor, allow click-to-override, and wire the manual anchor into batch processing.

  **Requirements:** R3, R4, R5, R6, R7

  **Dependencies:** Unit 4

  **Files:**
  - Modify: `electron/renderer/index.html`
  - Modify: `electron/renderer/renderer.js`
  - Modify: `electron/renderer/styles.css`

  **Approach:**

  *HTML — new `#previewSection` panel:*
  - Insert a `<section id="previewSection" hidden>` between the path rows and the advanced-params `<details>` block
  - Contains: a status label (`#previewStatus`), a container `#previewImgWrap` holding `<img id="previewImg">` (clickable), and two buttons: `#previewRefreshBtn` ("Actualizar") and `#previewResetBtn` ("Restablecer")
  - The `<img>` has `max-height: 240px; width: auto; cursor: crosshair; display: block`

  *JS — preview state and triggers:*
  - Add state: `let previewAnchor = null` (null = use auto-detected / computed median; `{x, y}` = manual override)
  - Add state: `let autoDetectedAnchor = null` (the last Python-detected anchor, used by Restablecer)
  - In `setInputFolder()`: after updating paths, call `triggerPreview()` (async, does not block UI)
  - `triggerPreview()`: set `#previewStatus` to "Analizando…", call `window.api.previewFrame({ framePath: firstFrame, roi, threshold, filmFormat })`, on result: load `previewPath` into `<img src="file://{previewPath}">`, update `#previewStatus`, store `autoDetectedAnchor`, show `#previewSection`
  - To find `firstFrame`: use `window.api.listFirstFrame(inputPath)` (new IPC, see below) OR derive it by knowing the folder — simpler: add a new `ipcMain.handle('list-first-frame', ...)` that returns the first file from `list_images()`-equivalent logic in Node using `fs.readdirSync` + sort + filter
  - Click handler on `#previewImg`: compute `scaleX = naturalWidth / displayWidth`, `scaleY = naturalHeight / displayHeight`; `frameX = clickOffsetX * scaleX`, `frameY = clickOffsetY * scaleY`; set `previewAnchor = {x: frameX, y: frameY}`; update status label; draw overlay dot (CSS `position:relative` container + `position:absolute` `#anchorDot` div)
  - `#previewRefreshBtn` click: clear `previewAnchor`, call `triggerPreview()` with current param values
  - `#previewResetBtn` click: set `previewAnchor = autoDetectedAnchor`, update overlay dot to auto-detected position, update status label
  - In `startProcess()`: add `manualAnchorX: previewAnchor?.x ?? null, manualAnchorY: previewAnchor?.y ?? null` to the opts object; `main.js` appends `--manual-anchor-x N --manual-anchor-y N` to args when both are non-null

  *CSS:*
  - `#previewSection`: subtle border/background consistent with the existing `.params-body` style, `border-radius`, `padding`
  - `#previewImgWrap`: `position: relative; display: inline-block`
  - `#anchorDot`: `position: absolute; width: 14px; height: 14px; border-radius: 50%; background: #e55; border: 2px solid #fff; transform: translate(-50%, -50%); pointer-events: none`

  **Patterns to follow:**
  - `browseInput()` / `browseOutput()` in `renderer.js` for the button handler pattern
  - Existing `addLog()` / `setProgress()` for non-blocking UI updates
  - `update-banner` in `renderer.js` for programmatic DOM element creation

  **Test scenarios:**
  - Happy path: drop a folder containing `REG8mm-*.jpg` files with `film-format: 8mm` → preview panel becomes visible within ~3 s, annotated image loads, status shows detected coordinates
  - No-detection frame: first frame produces no detection → status label says "No detectado", image shows red rejection boxes, user can still click to set anchor manually
  - Manual click: click on preview image → `#anchorDot` appears at click position, status updates to "Manual: (X, Y)", run button proceeds with manual anchor
  - Restablecer: after clicking to override, press Restablecer → dot returns to auto-detected position, `previewAnchor` set to `autoDetectedAnchor`
  - Batch with manual anchor: after setting manual anchor, clicking Estabilizar → spawned CLI receives `--manual-anchor-x N --manual-anchor-y N` args (verify via `#previewStatus` and log output)
  - Batch without manual anchor: if user has not clicked (previewAnchor is null) → no `--manual-anchor-x/y` flags in CLI args (median computed normally)

  **Verification:**
  - Full flow in dev: drop `EXPORT TEST FRAMES/`, select 8mm, see preview with anchor near top-left perf, run stabilization, confirm report shows the preview anchor coordinates as `target_x/target_y`

---

## System-Wide Impact

- **Unchanged invariants:** `super8` detection, the stabilization pass (warpAffine, interpolation, output writing), the stabilization report format, and all existing CLI args remain backward-compatible. `super16` continues using the midpoint anchor path.
- **Interaction graph:** `detect_perforation()` is called only from `stabilize_folder()` (batch) and the new preview mode handler. No other callers.
- **Error propagation:** Preview IPC failures (Python not found, frame unreadable) return `{ detected: false, error }` — they must NOT block the run button. The user can still run the batch without a preview result.
- **State lifecycle risks:** The tmp preview JPEG (`preview_anchor.jpg` in `os.tmpdir()`) is overwritten on each preview run. No stale data risk. If the file is not cleaned up on quit, it is a benign leftover in the OS temp directory.
- **API surface parity:** New `--manual-anchor-x/y` args are added to the CLI, making the feature accessible both via the UI and directly from the command line.
- **First-frame selection:** The preview only loads the lexicographically first image file. If the folder starts with a damaged/blank frame, the preview may show a failed detection even when the rest of the batch would succeed. Implementer note: this is an acceptable limitation — the user can click "Actualizar" or proceed without preview.

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| 14 MB first-frame JPEG takes >3 s to decode for preview | Add "Analizando…" loading state so UI does not appear frozen; consider scaling down before detection (implementer decision) |
| super16 now also uses topmost-perf anchor (shares the 8mm code path) | Unit 1 change affects super16 too. Document clearly. Diego has not reported super16 issues, so the change is benign but should be noted in the commit |
| Preview tmp file path collides between two open windows | This app is single-window. Not a real risk in practice. |
| Manual anchor set on 8mm frame used to stabilize super8 batch (user error) | No special handling needed — the anchor coordinates are in pixel space and will simply be an unusual target value; the output will be visually wrong but no crash |
| Window not tall enough to show preview panel without scrolling | Implementer should evaluate adding 100–150 px to `minHeight` in `createWindow()` |

## Documentation / Operational Notes

- No changes to `stabilization_report.txt` — `target_x/target_y` will naturally reflect the manual anchor when set
- Diego should be told: "el punto de referencia ahora siempre usa la perforación de arriba" so he understands the behaviour change for 8mm
- When the manual anchor is used, the report `target_x/target_y` values will equal the clicked coordinates, not the median of detections — this is the expected behaviour

## Sources & References

- Diego Fabriccio feedback: WhatsApp messages 2026-04-05
- Reference image: @benheck sprocket detection with detection-area overlay and "FOUND" annotation (X/Twitter, Mar 2026)
- Previous plan: `docs/plans/2026-04-05-001-fix-8mm-detection-and-debug-frames-plan.md`
- Related code: `src/perforation_stabilizer_app.py:217–256` (8mm detection path), `src/stabilizer_cli.py`, `electron/main.js:117–212`, `electron/preload.js:6–38`
- Test data: `EXPORT TEST FRAMES/` (257 source frames) — error frames REG8mm-0029, 0146, 0152, 0158, 0161, 0217, 0221, 0222, 0228
