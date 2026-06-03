# feat: Preview zoom, rectangle template selection, and stabilization cropping fix

```yaml
status: active
type: feat
created: 2026-04-14
origin: user request (conversation) + docs/plans/2026-04-14-001-refactor-remove-film-formats-user-anchor-plan.md
depth: standard
```

## Problem Frame

The current preview workflow has three user-facing problems:

1. **Slow preview** -- selecting a folder triggers a Python subprocess (`stabilizer_cli.py --mode preview`) that cold-starts PyInstaller, reads the full-resolution image with OpenCV, re-encodes it as JPEG, and writes to `/tmp`. This takes several seconds.

2. **No zoom + fixed template size** -- the preview shows the first frame at `max-height: 220px` with no zoom. The user clicks a single point and the backend uses a hardcoded 60px radius patch. The user has no control over what region the template matcher uses, and can't inspect fine detail to place the anchor precisely.

3. **Cropping on stabilization (MOST IMPORTANT)** -- when the anchor is near the frame edge (e.g., a perforation hole near the top), the system uses `target_x, target_y = anchor` directly as the fixed position. Frames where the perforation drifts away from that position get large translations, pushing content off-screen. The user sees the entire sequence cropped to a small visible area. The fix: compute the target position from the median of all detected positions, so translations are minimized and no content is lost.

## Requirements

### R1: Instant preview (eliminate Python subprocess)
- Load the first frame directly via `file://` protocol in an `<img>` tag
- Remove the `preview-frame` IPC handler and `run_preview()` CLI mode
- CSP already allows `img-src 'self' file:` (confirmed in `electron/renderer/index.html:7`)

### R2: Preview zoom
- Mouse wheel zooms in/out on the preview image (CSS `transform: scale()`)
- Zoom range: 1x to 5x (or similar reasonable bounds)
- Zoomed image is scrollable (container with `overflow: auto`)
- Coordinate mapping (click position to frame coordinates) must account for zoom level and scroll offset

### R3: Rectangle template selection
- User clicks a corner point (the anchor) then drags to define a rectangle
- The rectangle replaces the hardcoded `patch_radius=60` -- its dimensions become the template size
- Visual feedback: rectangle overlay drawn during drag, persists after mouseup
- The anchor dot becomes the anchor corner of the rectangle
- Rectangle dimensions passed through IPC and CLI to the Python backend
- Backend uses the rectangle dimensions instead of `patch_radius` in `_build_perforation_template()`

### R4: Median-based stabilization target (cropping fix)
- After detecting anchor positions in all frames (Phase 2 detection loop), compute `target_x = median(detected_x)` and `target_y = median(detected_y)` instead of using the raw anchor coordinates
- This minimizes the maximum translation applied to any frame, keeping content centered
- The anchor still defines WHAT to track; the median defines WHERE to lock it

## Scope Boundaries

**In scope:**
- All four requirements above
- Updating tests for changed function signatures
- Updating CLI args for rectangle dimensions

**Out of scope:**
- Multi-point anchoring or advanced motion models
- Preview of stabilized output
- Undo/redo for anchor placement
- Film format detection (removed in prior refactor)
- Smooth radius changes (existing `smooth_radius` parameter is NOT wired after the refactor -- this is a known dead parameter, but fixing it is separate work)

## Implementation Units

### Unit 1: Instant preview (R1)

**Goal:** Eliminate the Python subprocess for preview loading. Load the first frame directly as a `file://` URL.

**Files:**
- `electron/renderer/renderer.js` -- rewrite `triggerPreview()` to use `listFirstFrame` + direct `file://` URL on `previewImg.src`
- `electron/main.js` -- remove `preview-frame` IPC handler (lines 224-266)
- `electron/preload.js` -- remove `previewFrame` from the contextBridge API
- `src/stabilizer_cli.py` -- remove `run_preview()` function and `--frame-path`/`--preview-out` args; remove `preview` from `--mode` choices

**Approach:**
- `triggerPreview()` already calls `window.api.listFirstFrame(input)` which returns the full path. Instead of passing that to `previewFrame()`, set `previewImg.src = 'file://' + firstFrame + '?t=' + Date.now()` directly.
- The preview will load at full resolution; the browser handles downscaling via the existing `max-height: 220px` CSS.

**Patterns to follow:** The existing `listFirstFrame` IPC handler (`electron/main.js:270-283`) is pure Node.js with no Python -- this is the pattern we want for preview too.

**Test scenarios:**
- Preview loads immediately when folder is selected (manual/visual)
- Preview shows the correct first frame from the folder
- Cache-busting query param prevents stale images when switching folders

**Verification:** Selecting a folder shows the preview image with no visible delay (sub-100ms).

---

### Unit 2: Preview zoom (R2)

**Goal:** Add wheel-to-zoom on the preview image with scrollable container.

**Files:**
- `electron/renderer/renderer.js` -- add wheel event handler for zoom; update coordinate mapping in click handler
- `electron/renderer/styles.css` -- adjust `.preview-img-wrap` for `overflow: auto` and scrollable behavior; adjust `.preview-img` to remove `max-height` and use `transform-origin: 0 0` with `transform: scale()`
- `electron/renderer/index.html` -- no structural changes needed

**Approach:**
- Track a `zoomLevel` state variable (default 1, range 1-5).
- On `wheel` event over `.preview-img-wrap`: adjust `zoomLevel` by delta, clamp to range, set `previewImg.style.transform = \`scale(${zoomLevel})\``.
- Set `transform-origin: 0 0` so scaling expands rightward/downward from the top-left, making scroll position predictable.
- The `.preview-img-wrap` container gets `overflow: auto` and a fixed `max-height` so it becomes scrollable when zoomed.
- The natural image dimensions times `zoomLevel` give the scrollable area.
- **Coordinate mapping update:** The click handler currently uses `previewImg.naturalWidth / previewImg.offsetWidth` for scale. With zoom, the visual-to-frame mapping becomes:
  ```
  frameX = (e.offsetX / zoomLevel) * (naturalWidth / displayWidth)
  ```
  But since `transform: scale()` changes `offsetWidth` reported by the browser, we need to compute from the container's scroll position + click position relative to the wrapper, divided by zoom, then scaled to natural dimensions. The exact formula will be resolved during implementation.

**Test scenarios:**
- Wheel up zooms in, wheel down zooms out
- Zoom is clamped between 1x and 5x
- Scrollbars appear when zoomed past the container bounds
- Clicking on the zoomed image maps to the correct frame coordinates
- Zoom resets to 1x when a new folder is loaded

**Verification:** User can zoom into perforation detail and place anchor/rectangle with precision.

---

### Unit 3: Rectangle template selection (R3)

**Goal:** Replace single-click anchor with click-corner-then-drag-rectangle interaction. Pass rectangle dimensions to Python backend.

**Files:**
- `electron/renderer/renderer.js` -- replace click handler with mousedown/mousemove/mouseup; track rectangle state; update `startProcess()` to pass `rectWidth`/`rectHeight`
- `electron/renderer/styles.css` -- add `.selection-rect` styles (border, semi-transparent fill)
- `electron/renderer/index.html` -- add `<div class="selection-rect" id="selectionRect" hidden></div>` inside `.preview-img-wrap`
- `electron/preload.js` -- no changes needed (rectangle dims are additional fields in the existing `startProcess` opts object)
- `electron/main.js` -- pass `--rect-width` and `--rect-height` CLI args to the Python subprocess
- `src/stabilizer_cli.py` -- add `--rect-width` and `--rect-height` args; pass to `stabilize_folder()`
- `src/perforation_stabilizer_app.py` -- change `_build_perforation_template()` to accept `rect_width` and `rect_height` instead of `patch_radius`; update `stabilize_folder()` signature

**Approach:**
- **Interaction flow:**
  1. `mousedown` on preview image: record anchor corner position (frame coords). Show anchor dot.
  2. `mousemove` (while button held): draw rectangle from anchor to current position. The rectangle is a `<div>` absolutely positioned inside `.preview-img-wrap`.
  3. `mouseup`: finalize rectangle. Store `previewAnchor = { x, y }` (the mousedown corner) and `previewRect = { width, height }` (rectangle dimensions in frame coords).
  4. Enable the Run button only when both anchor and rectangle are set.

- **Backend changes to `_build_perforation_template()`:**
  - Replace `patch_radius=60` parameter with `rect_width=None, rect_height=None`
  - If rect dimensions provided, use them directly: `x0 = int(cx)`, `y0 = int(cy)`, `x1 = int(cx + rect_width)`, `y1 = int(cy + rect_height)` (anchor is top-left corner)
  - If not provided (CLI direct usage), fall back to a default 120x120 patch centered on anchor
  - Clamp to frame bounds as before

- **`stabilize_folder()` signature change:**
  - Add `rect_width=None, rect_height=None` parameters
  - Pass through to `_build_perforation_template()`

**Patterns to follow:** The existing `anchorX`/`anchorY` IPC pass-through pattern in `electron/main.js:129-130` and `stabilizer_cli.py:56`.

**Test scenarios:**
- `_build_perforation_template()` with explicit rect dimensions produces a template of that size
- `_build_perforation_template()` with rect dimensions exceeding frame bounds clamps correctly
- `_build_perforation_template()` without rect dimensions falls back to default size
- `stabilize_folder()` with rect dimensions produces correct output
- Rectangle interaction: mousedown sets anchor, drag shows rectangle, mouseup finalizes (manual/visual)
- Run button disabled until rectangle is drawn
- CLI accepts `--rect-width` and `--rect-height` and passes them through

**Verification:** User can draw a rectangle around a perforation on the zoomed preview, and the template matcher uses exactly that region.

---

### Unit 4: Median-based stabilization target -- cropping fix (R4)

**Goal:** Change the stabilization target from the raw anchor position to the median of all detected positions, minimizing translation magnitude and preventing content loss.

**Files:**
- `src/perforation_stabilizer_app.py` -- in `stabilize_folder()`, compute `target_x`/`target_y` from median of detected positions instead of anchor coordinates (lines 284-286)

**Approach:**
- Currently (lines 284-286):
  ```python
  target_x = float(anchor[0])
  target_y = float(anchor[1])
  ```
- After the detection loop completes and `points` list is populated, compute:
  ```python
  valid_xs = [p[0] for p in points if p is not None]
  valid_ys = [p[1] for p in points if p is not None]
  target_x = float(np.median(valid_xs))
  target_y = float(np.median(valid_ys))
  ```
- Move `target_x`/`target_y` assignment from line 284 to after the detection loop (after line 336).
- The median minimizes the L1 distance to all detected positions, meaning the maximum shift applied to any frame is minimized.
- Log the computed target position for transparency.

**Why median over mean:** Median is robust to outliers (e.g., a few frames with bad detections that were interpolated). Mean would be pulled by extreme values.

**Test scenarios:**
- `test_stabilize_identical_frames_zero_drift` -- target should equal detected position (median of identical values = that value). This test currently checks `target_x ~ anchor[0]`; after the change, `target_x ~ detected_x` which equals `anchor[0]` for identical frames. Test should still pass.
- New test: frames with known drift (anchor at different positions) should produce a target equal to the median of those positions
- New test: single-frame input should produce target equal to that frame's detected position
- Verify that output frames retain full content (no cropping) when anchor is near the frame edge

**Verification:** Processing a sequence where the perforation is near the top edge produces output frames with the full image content visible, not cropped.

## Dependencies and Sequencing

```
Unit 1 (instant preview) ──┐
                            ├── Unit 2 (zoom) ── Unit 3 (rectangle selection)
                            │
Unit 4 (cropping fix) ──────┘ (independent, can be done in parallel)
```

- **Unit 1** should be done first -- it removes the Python preview subprocess, simplifying the preview pipeline before adding zoom.
- **Unit 2** builds on Unit 1's direct image loading -- zoom needs the image to already be loaded without subprocess delay.
- **Unit 3** builds on Unit 2 -- rectangle drawing needs to work correctly with zoom coordinate mapping.
- **Unit 4** is fully independent of the preview changes. It only touches the Python backend stabilization logic. Can be done in parallel with Units 1-3.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Large images (6000x4000) may render slowly at full resolution via `file://` | Slow initial load | Browser handles progressive rendering; `max-height` CSS constrains display. If needed, add `loading="eager"` or consider a thumbnail IPC later |
| Coordinate mapping bugs with zoom + scroll + rectangle | Incorrect template extraction | Thorough manual testing at multiple zoom levels; unit test coordinate math if extractable |
| Median target changes existing test expectations | Test failures | `test_stabilize_identical_frames_zero_drift` should still pass (median of identical = same value); update `target_x`/`target_y` assertions if needed |
| Rectangle too small to be a useful template | Poor matching | Enforce minimum rectangle size (e.g., 20x20 px in frame coords) before enabling Run |

## Test Files

- `tests/test_detection.py` -- update `TestBuildTemplate` for new `rect_width`/`rect_height` params; add median target test to `TestAnchorWorkflow`
