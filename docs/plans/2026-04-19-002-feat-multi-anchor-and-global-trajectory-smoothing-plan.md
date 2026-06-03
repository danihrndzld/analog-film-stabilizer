---
title: "feat: Multi-anchor tracking + global trajectory smoothing with splice detection"
type: feat
status: active
date: 2026-04-19
origin: docs/brainstorms/2026-04-19-multi-anchor-and-global-trajectory-smoothing-requirements.md
---

# Multi-Anchor Tracking + Global Trajectory Smoothing

## Overview

Replace the single-anchor per-frame translation pipeline with a two-anchor rigid-transform pipeline (translation + rotation) plus a global trajectory smoothing pass that segments at detected film splices. The two anchors are instanced copies of the existing tracking machinery; rotation is reintroduced via a closed-form rigid fit between the detected anchor pair and their reference positions; the full per-frame transform series is smoothed aggressively in a second pass before warp, with robust outlier replacement and splice-boundary-aware windowing.

## Problem Frame

Current stabilization (post-2026-04-14 refactor) has two structural weaknesses on Diego's 3500–3800-frame batches: a single anchor has no rotation lever arm and is a single point of failure, and per-frame detected positions are consumed with only local (neighbor-interpolation) noise handling. See origin document Problem Frame for full context.

## Requirements Trace

Mapped verbatim from `docs/brainstorms/2026-04-19-multi-anchor-and-global-trajectory-smoothing-requirements.md`.

- R1–R4: two-anchor UI contract (mandatory, ordered, reset, min-separation)
- R5–R7: per-anchor tracking + frame-level rigid transform
- R8–R12: global trajectory smoothing (aggressive, gap-fill, outlier replacement, hidden constant)
- R13–R15: splice detection and segmented smoothing
- R16–R17: reporting and debug output extensions

Success criteria from origin: no catastrophic per-frame jumps on `EXPORT TEST FRAMES/`; no visible rotational drift over ≥100 frames; synthetic regressions green; new report fields present.

## Scope Boundaries

Carried from origin document:
- Exactly 2 anchors (not 1, not 3, not 1–N).
- Both-anchors-required per frame; no partial-anchor fallback.
- No user-facing smoothing knob.
- No auto-suggested second anchor.
- No draggable repositioning; reset-and-reclick only.
- Breaking CLI contract: `--anchor-x/--anchor-y` replaced by paired anchor args.
- Rigid transform only (no shear/scale).
- No new detection algorithm — reuse existing contextual template + top-K NCC + motion predictor.

## Context & Research

### Relevant Code and Patterns

- `src/perforation_stabilizer_app.py:34-93` — `_detect_perf_bbox`. Per-anchor helper, already takes explicit anchor tuple; reusable as-is.
- `src/perforation_stabilizer_app.py:96-146` — `_build_perforation_template`. Per-anchor helper; reusable as-is (call once per anchor).
- `src/perforation_stabilizer_app.py:281-311` — `_MotionPredictor`. One instance per anchor.
- `src/perforation_stabilizer_app.py:387-455` — `_detect_perf_spacing`. Invoked once from anchor 1; result shared for both anchors' ambiguity/plausibility gates.
- `src/perforation_stabilizer_app.py:458-537` — `_locate_anchor_in_frame`. Per-frame per-anchor detection; invoked twice per frame with distinct templates/predictors.
- `src/perforation_stabilizer_app.py:540-800` — `stabilize_folder`. The integration site; pipeline restructured into Pass 1 (detect both anchors) → Pass 2 (smooth + segment) → Pass 3 (warp).
- `src/stabilizer_cli.py` — argparse surface; `--anchor-x/--anchor-y` to be replaced.
- `electron/main.js` — IPC `start-process` / `preview-frame` handlers forwarding anchor args to CLI.
- `electron/renderer/renderer.js` — preview click-to-anchor handler and `previewAnchor` state; extends to `previewAnchor1` + `previewAnchor2` with a step state.
- `tests/test_detection.py` — `TestAnchorWorkflow` and related classes; pattern: synthetic frames via `make_frame(perf_y_fracs)`.

### Institutional Learnings

- `feedback_build_dmgs.md` — every code change to Electron/Python backend requires a full DMG rebuild and opening the .app to verify.
- `feedback_codesign.md` — `codesign --force --deep --sign -` on both .app builds before any release.
- Prior plan `docs/plans/2026-04-18-001-refactor-robust-perforation-tracking-plan.md` introduced the per-anchor tracking primitives used here; its patterns (auto-scaled template, top-K with motion-plausibility gate, disjoint counters for ambiguous/motion-rejected/failures) are directly reusable.

### External References

None required. Savitzky-Golay smoothing is in `scipy.signal.savgol_filter` (scipy is already a transitive dependency of opencv-python / numpy via the uv lockfile — verify during Unit 2 implementation). Rigid two-point fit is closed-form; no library needed.

## Key Technical Decisions

- **Per-anchor independent tracking, shared perf_spacing.** Each anchor gets its own template, its own `_MotionPredictor`, and runs through `_locate_anchor_in_frame` independently. `perf_spacing` is detected once from anchor 1's ROI and shared; the spacing is a film-scale property, not anchor-specific.
- **Closed-form rigid fit, N=2.** Given reference positions `(a1_ref, a2_ref)` and detected `(a1, a2)`, translation = centroid delta, rotation = `atan2(cross, dot)` of the two lever-arm vectors. No iterative solver; ~10 lines of NumPy.
- **Both-anchors-required (strict R6).** A frame's rigid transform exists only when both anchors succeed that frame. Frames where either anchor is ambiguous / motion-rejected / fails are marked `detected=False`; their `(tx, ty, θ)` entries are NaN going into smoothing.
- **Smoothing algorithm: Savitzky-Golay.** `scipy.signal.savgol_filter` on each of the three series (`tx`, `ty`, `θ`) independently. Window length and polynomial order are the two constants tuned on real footage; starting points: window=51, polyorder=3 — aggressive by origin-doc design, revisit during Unit 6 dogfooding.
- **Outlier rejection via residual-from-initial-fit + MAD.** Compute an initial savgol fit, compute per-frame residuals, flag frames where `|residual| > 3.5 · MAD(residuals)` on any of the three axes. Mark them as NaN and refit. Single iteration is sufficient; no full iterative reweighting.
- **NaN handling in savgol.** `savgol_filter` does not accept NaN inputs; fill NaN gaps by linear interpolation before the first fit (cheap and produces a reasonable seed), then reintroduce NaN only in the "failed and outlier" index set for the residual pass. Final output: the post-outlier-refit savgol series, which is by construction gap-free and smooth.
- **Splice detection signal: dual-anchor NCC collapse OR transform jump.** A splice boundary is declared at frame `i` when either (a) both anchors' best-candidate NCC < 0.25 on frame `i`, OR (b) `|tx[i] - tx[i-1]| > 2·perf_spacing` or `|ty[i] - ty[i-1]| > 2·perf_spacing` or `|θ[i] - θ[i-1]| > 2°`. Minimum segment length 30 frames to avoid over-segmenting through damaged regions.
- **Segmented smoothing.** Savgol is applied independently to each segment; windows at segment boundaries are clipped/shrunk via savgol's `mode='nearest'` rather than zero-padded. For segments shorter than the smoothing window, fall back to the median per series.
- **Minimum anchor separation.** `min(frame_w, frame_h) × 0.25`. On a 4056×3040 scan this is 760 px — enough lever arm that 1-pixel per-anchor noise yields < 0.08° angular noise, comfortably below visible drift.
- **CLI contract.** Replace `--anchor-x`/`--anchor-y` with `--anchor1-x`/`--anchor1-y`/`--anchor2-x`/`--anchor2-y`. All four required in batch mode. Preview mode unchanged. This is a documented breaking change; the Electron app is the only production caller.
- **Rotation applied in warp step via full affine matrix.** Replace the translation-only `cv2.warpAffine` matrix with the full 2×3 rigid matrix from the smoothed per-frame transform.
- **Report keys, additive only.** Add `ambiguous_frames_a1`, `ambiguous_frames_a2`, `motion_rejected_frames_a1`, `motion_rejected_frames_a2`, `failed_frames_both_required`, `outlier_frames_replaced`, `splice_count`, `splice_indices`, `anchor1_ref`, `anchor2_ref`. Existing keys (`total_frames`, `target_x`, `target_y`, `output_width`, etc.) are preserved where semantically meaningful; `target_x`/`target_y` correspond to anchor 1's reference for backward-compatible log inspection.

## Open Questions

### Resolved During Planning

- **Min anchor separation:** 25% of `min(frame_w, frame_h)`. Gives ≥750 px lever arm on 4K scans.
- **Rigid-fit solver:** closed-form N=2 (centroid delta + atan2 of lever arms). No SVD.
- **Smoothing algorithm:** Savitzky-Golay (window=51, polyorder=3 as starting point; tuned in Unit 6).
- **Outlier threshold:** 3.5 × MAD on residuals from initial savgol fit, applied independently to each of tx/ty/θ.
- **Splice detection:** dual-anchor NCC-collapse OR inter-frame transform jump; min segment length 30.
- **CLI shape:** `--anchor1-x/--anchor1-y/--anchor2-x/--anchor2-y`, all required; old flags removed.
- **Compute cost:** 2× Pass 1 cost (template matching dominates). On 3800 frames at ~30ms/frame/anchor this is ~4 minutes for detection, acceptable.

### Deferred to Implementation

- Final savgol window/polyorder values — will emerge from Unit 6 dogfooding.
- Final splice thresholds (NCC cutoff, jump multiplier, min segment length) — also Unit 6.
- Exact location of the savgol/MAD code (own module `src/trajectory_smoothing.py` vs. inline in the stabilizer module) — implementer's call; prefer a new module if the helper set grows past ~60 LOC.
- Scipy availability: scipy is assumed present via transitive deps. If `uv sync` does not pull it in, the implementer should add it explicitly to `pyproject.toml`.

## High-Level Technical Design

> *This illustrates the intended approach and is directional guidance for review, not implementation specification.*

```text
Frame 0 (reference):
  anchor1 = (x1, y1)  ──► template1, predictor1
  anchor2 = (x2, y2)  ──► template2, predictor2
  perf_spacing ◄── _detect_perf_spacing(first_frame, anchor1)
  validate: distance(anchor1, anchor2) ≥ min_separation

Pass 1 (per-frame detection):
  for each frame i:
    a1 ◄── _locate_anchor_in_frame(frame, template1, predictor1, ...)
    a2 ◄── _locate_anchor_in_frame(frame, template2, predictor2, ...)
    detected[i] = a1.ok AND a2.ok
    if detected[i]:
      tx[i], ty[i], θ[i] ◄── rigid_fit_2pt((a1_ref,a2_ref), (a1.pt,a2.pt))
    else:
      tx[i], ty[i], θ[i] = NaN, NaN, NaN

Pass 2 (global smoothing + splice segmentation):
  splices ◄── detect_splices(ncc_a1, ncc_a2, tx, ty, θ, perf_spacing)
  for each segment between splices:
    # initial gap-fill via linear interp
    # fit savgol; compute residuals
    # flag outliers via MAD; refit savgol with outliers masked
    # write smoothed (tx, ty, θ) back over segment
  result: gap-free, smooth per-frame rigid transforms

Pass 3 (warp):
  for each frame i:
    M = [[cos θ[i], -sin θ[i], tx[i]],
         [sin θ[i],  cos θ[i], ty[i]]]
    warpAffine(frame, M, ...)
```

## Implementation Units

- [ ] **Unit 1: Rigid-fit helper + trajectory smoothing module**

**Goal:** Add pure functions that (a) compute a closed-form 2-point rigid transform and (b) apply segmented, outlier-robust Savitzky-Golay smoothing to a per-frame transform series.

**Requirements:** R7, R8, R9, R10, R11, R13, R14.

**Dependencies:** None.

**Files:**
- Create: `src/trajectory_smoothing.py`
- Test: `tests/test_trajectory_smoothing.py`

**Approach:**
- `rigid_fit_2pt(ref_pts, obs_pts) -> (tx, ty, theta)`. `ref_pts` and `obs_pts` each a pair of `(x, y)`. Translation = `mean(obs) - mean(ref)` (but adjusted so the rigid transform maps `ref → obs` — verify sign convention during implementation). Rotation = `atan2(cross, dot)` of the two lever-arm vectors. Return degrees or radians consistently — pick radians internally and convert only at report time.
- `detect_splices(ncc_a1, ncc_a2, tx, ty, theta, perf_spacing, *, ncc_threshold, jump_mult, min_segment) -> list[int]`. Returns frame indices at which segmentation boundaries start.
- `smooth_trajectory(tx, ty, theta, splices, *, window, polyorder, mad_multiplier) -> (tx_s, ty_s, theta_s, outlier_mask)`. NaN-safe; per-segment savgol; one-pass MAD outlier refit per series per segment. Segments shorter than `window` fall back to per-series median.

**Patterns to follow:**
- Tiny-helper + dataclass-free style from `src/perforation_stabilizer_app.py` (pure functions, namedtuples where useful, numpy arrays in/out).

**Test scenarios:**
- Happy path (rigid fit): exact translation `(dx, dy)`, no rotation — reproduced to float32 precision.
- Happy path (rigid fit): pure rotation about centroid of the anchors — reproduced to <1e-6 rad.
- Happy path (rigid fit): compound translation+rotation — both components reproduced.
- Edge case (rigid fit): coincident anchors (zero separation) — return is well-defined or raises a descriptive error; caller guards against this via R4.
- Happy path (smoothing): clean sinusoidal trajectory — savgol output within 1% of ground truth.
- Happy path (smoothing): trajectory with 5% NaN gaps — output is gap-free and matches the underlying signal.
- Edge case (smoothing): single injected outlier spike — flagged in `outlier_mask`, replaced by smoothed value, neighbors unaffected.
- Edge case (smoothing): segment shorter than savgol window — falls back to median, no crash.
- Happy path (splice): synthetic trajectory with a 3·perf_spacing step at frame 200 — splice detected at index 200.
- Edge case (splice): gradual drift without step — no splices reported.
- Edge case (splice): NCC-collapse signal alone (no transform jump) — splice reported.
- Integration: end-to-end `detect_splices → smooth_trajectory` on a multi-segment synthetic trajectory — smoothing within each segment unaffected by jumps in other segments.

**Verification:**
- `uv run pytest tests/test_trajectory_smoothing.py -v` green.
- `ruff check src/trajectory_smoothing.py` green.

---

- [ ] **Unit 2: Two-anchor tracking + pipeline restructure in `stabilize_folder`**

**Goal:** Replace the single-anchor detection loop in `stabilize_folder` with a dual-anchor Pass 1 that feeds the Unit 1 smoothing module, and replace the translation-only warp with a full rigid-transform warp.

**Requirements:** R5, R6, R7, R8, R10, R15, R16, R17.

**Dependencies:** Unit 1.

**Files:**
- Modify: `src/perforation_stabilizer_app.py`
- Test: `tests/test_detection.py` (new class `TestTwoAnchorStabilization`; existing `TestAnchorWorkflow` updated to new signature)

**Approach:**
- Change `stabilize_folder` signature: replace `anchor` (single tuple) with `anchor1` and `anchor2` (both required tuples). Raise `ValueError` if either is None.
- Validate `distance(anchor1, anchor2) ≥ 0.25 × min(frame_w, frame_h)` on the first frame; raise if violated.
- Build two templates (`template1`, `anchor_in_tpl1`, `template2`, `anchor_in_tpl2`) via `_build_perforation_template`. Detect `perf_spacing` once from anchor1.
- Instantiate two `_MotionPredictor`s.
- Pass 1 loop: for each frame, call `_locate_anchor_in_frame` twice; collect per-anchor NCC of best candidate for splice signal; compute `(tx, ty, θ)` via `rigid_fit_2pt` when both anchors succeed, else NaN.
- Pass 2: call `detect_splices` + `smooth_trajectory` from Unit 1.
- Pass 3: build per-frame 2×3 rigid matrix from smoothed `(tx[i], ty[i], θ[i])`; `cv2.warpAffine` with it.
- Report: add all new keys from Key Decisions. Preserve existing keys.
- Debug frames: draw both anchors' top-K candidates, both predictions, in distinct colors. Save on any failure (either anchor's).

**Patterns to follow:**
- Existing `_locate_anchor_in_frame` + outcome struct pattern.
- Existing `cv2.warpAffine` call site (just expand the matrix).
- Existing progress_cb / log_cb contract (unchanged).

**Test scenarios:**
- Happy path: 5 identical synthetic frames with both anchors at known positions — 5 outputs, `(tx, ty, θ) ≈ (0, 0, 0)` across all frames.
- Happy path: synthetic frames translated by `(dx, dy)` — output frames align both anchors to their reference positions (verify via cross-correlation peak at origin).
- Happy path: synthetic frames with known rotation applied — output frames recover rotation within 0.05°.
- Edge case: anchors too close (below min separation) on first frame — raises `ValueError`.
- Edge case: anchor1 off-frame after refactor — raises the existing contextual-template extraction error.
- Error path: `anchor1=None` or `anchor2=None` — raises `ValueError`.
- Integration: 20-frame synthetic batch where 3 frames have one anchor failing — those 3 frames contribute NaN; final output has 20 smooth-filled frames with no catastrophic jumps.
- Integration: 40-frame batch with a synthetic splice (hard translation jump at frame 20) — `splice_count ≥ 1`; smoothing does not bleed across it.
- Integration: report file contains all new keys and numeric values are well-formed.

**Verification:**
- `uv run pytest tests/test_detection.py -v` green.
- `ruff check src/ && ruff format --check src/` green.
- Synthetic regression: previously-green `TestAnchorWorkflow` scenarios still pass after being ported to the new signature.

---

- [ ] **Unit 3: CLI — replace single-anchor args with paired anchor args**

**Goal:** Update `stabilizer_cli.py` batch mode to require `--anchor1-x/--anchor1-y/--anchor2-x/--anchor2-y`. Preview mode unchanged.

**Requirements:** R1 (enforced via CLI refusal), CLI contract change noted in scope boundaries.

**Dependencies:** Unit 2.

**Files:**
- Modify: `src/stabilizer_cli.py`

**Approach:**
- Remove `--anchor-x/--anchor-y` from argparse.
- Add `--anchor1-x/--anchor1-y/--anchor2-x/--anchor2-y` (all required for batch mode). Keep `--quality`, `--debug-frames`, `--border-mode`.
- In `run_batch`: pass `anchor1=(args.anchor1_x, args.anchor1_y)`, `anchor2=(args.anchor2_x, args.anchor2_y)` to `stabilize_folder`.
- Progress/summary JSON output stays structurally compatible; new summary fields flow through from the report.

**Patterns to follow:**
- Existing argparse structure in `src/stabilizer_cli.py`.
- Existing JSON-lines stdout protocol — unchanged.

**Test scenarios:**
- Happy path: `python src/stabilizer_cli.py --input X --output Y --anchor1-x 100 --anchor1-y 200 --anchor2-x 100 --anchor2-y 900` calls `stabilize_folder` with correct anchor tuples (verify by mocking or tiny synthetic batch).
- Error path: missing any one of the four anchor args → argparse exits with non-zero.
- Happy path: preview mode unchanged — still works with `--frame-path` + `--preview-out`.

**Verification:**
- `python3 src/stabilizer_cli.py --help` shows the four new args, no `--anchor-x`.
- A manual smoke run against a tiny local frame folder produces stabilized output with non-empty report.

---

- [ ] **Unit 4: Electron main process IPC forwarding**

**Goal:** Forward the four anchor coordinates from IPC to the CLI in both packaged and dev branches of `start-process`.

**Requirements:** Pipeline parity with Unit 3.

**Dependencies:** Unit 3.

**Files:**
- Modify: `electron/main.js`

**Approach:**
- In both branches of the `start-process` handler, replace `--anchor-x/--anchor-y` with `--anchor1-x/--anchor1-y/--anchor2-x/--anchor2-y`, sourcing from the IPC payload's new `anchor1X/anchor1Y/anchor2X/anchor2Y` fields.
- `preview-frame` handler unchanged (it never passed anchor args; still doesn't).
- Preserve all other args (`--quality`, `--debug-frames`, `--border-mode`).

**Patterns to follow:**
- Existing handler structure in `electron/main.js`; the same two-branch packaged/dev split.

**Test scenarios:**
- Test expectation: none — IPC wiring is verified by running `cd electron && npm start` and exercising the flow in Unit 5. Failure surfaces as a CLI argparse error visible in the UI log.

**Verification:**
- `grep -n "anchor-x\b\|anchor-y\b" electron/main.js` returns no matches (no stale single-anchor flags).
- Manual dev-mode run reaches Unit 5 happy path without IPC errors.

---

- [ ] **Unit 5: Electron renderer — two-guided-clicks UX, reset, min-separation validation**

**Goal:** Replace the single-anchor preview interaction with a two-step guided flow, a reset control, and a client-side min-separation check.

**Requirements:** R1, R2, R3, R4.

**Dependencies:** Unit 4.

**Files:**
- Modify: `electron/renderer/renderer.js`
- Modify: `electron/renderer/index.html`
- Modify: `electron/renderer/styles.css`

**Approach:**
- Renderer state: replace `previewAnchor` with `{ step: 1|2|'done', anchor1: {x,y} | null, anchor2: {x,y} | null }`.
- `previewImg` click handler: if `step === 1`, record anchor1, advance to step 2, update status to "Haz clic en la segunda referencia"; if `step === 2`, validate min-separation against anchor1; if valid, record anchor2, advance to `done`, enable "Estabilizar"; if invalid, flash a warning and stay in step 2.
- Render both anchor dots on the preview with distinct labels/colors ("1" and "2").
- "Reset anchors" button (replaces or supplements the existing reset control): clears both anchors, returns state to step 1, disables "Estabilizar".
- Compute min-separation from the preview's natural dimensions (`naturalWidth`, `naturalHeight` of the loaded preview image): `threshold = 0.25 * min(naturalWidth, naturalHeight)`. This matches the backend check.
- `startProcess()` invocation: send `anchor1X/anchor1Y/anchor2X/anchor2Y` over IPC.
- Initial status text after preview loads: "Haz clic en la primera referencia".

**Patterns to follow:**
- Existing click-to-anchor coordinate mapping (`display coord → frame coord` via naturalWidth/offsetWidth scaling) in `electron/renderer/renderer.js`.
- Existing preview status element update pattern.

**Test scenarios:**
- Test expectation: none — UI changes are verified manually via `cd electron && npm start`. Behavioral checks below serve as the manual verification script.

**Verification (manual):**
- App launches with no console errors.
- After selecting a folder, preview shows and status reads "Haz clic en la primera referencia".
- First click places dot labelled "1", status updates to "Haz clic en la segunda referencia", Estabilizar remains disabled.
- Second click placed near first (< min separation): warning shown, still in step 2.
- Second click at valid separation: dot labelled "2" placed, Estabilizar enables.
- Reset clears both dots and returns status to step-1 prompt.
- Running stabilization end-to-end produces the expected `_ESTABILIZADO` folder with a report containing the new keys.

---

- [ ] **Unit 6: Dogfood on `EXPORT TEST FRAMES/`; tune constants; update CLAUDE.md; rebuild DMGs**

**Goal:** Execute the pipeline end-to-end on Diego's real batch, tune savgol window/polyorder and splice thresholds to hit the origin-document success criteria, update architecture docs, and produce signed DMGs.

**Requirements:** All origin success criteria.

**Dependencies:** Units 1–5.

**Files:**
- Tune constants in `src/trajectory_smoothing.py` and/or `src/perforation_stabilizer_app.py` based on results.
- Modify: `CLAUDE.md` (Architecture → Python backend section; describe the two-anchor + rigid + smoothed pipeline).
- Optional: add a `docs/solutions/` entry capturing the smoothing-plus-splice pattern.

**Approach:**
- Process `EXPORT TEST FRAMES/` through the Electron app.
- Inspect output sequence in DaVinci Resolve (Diego's reference tool) for: catastrophic per-frame jumps, rotational drift over ≥100-frame stretches, smoothing lag visible as "sliding" motion, ringing near suspected splices.
- Iterate savgol window (initial 51, try 31 and 71), polyorder (initial 3), splice NCC threshold (initial 0.25), jump multiplier (initial 2·perf_spacing), min segment length (initial 30).
- Re-run `uv run pytest tests/` and `ruff check src/ && ruff format --check src/` after tuning.
- Rebuild DMGs via `scripts/build-local.sh`; ad-hoc codesign per `feedback_codesign.md`; open the .app per `feedback_build_dmgs.md`.

**Execution note:** Iterative — expect 3–5 tuning passes.

**Test scenarios:**
- Test expectation: none — this unit is empirical tuning and documentation, not new behavior. Existing unit tests remain the regression guard.

**Verification:**
- All three origin success criteria satisfied on Diego's batch.
- `uv run pytest tests/` and ruff checks green.
- Freshly-built `.app` launches, processes a sample folder, and shows the new report keys in the stabilization report.
- `CLAUDE.md` no longer describes the single-anchor pipeline.

## System-Wide Impact

- **Interaction graph:** `electron/renderer/renderer.js` → IPC → `electron/main.js` → spawn → `src/stabilizer_cli.py` → `stabilize_folder` → `src/trajectory_smoothing.py`. Every layer except the JSON-lines progress protocol changes shape.
- **Error propagation:** Anchor validation failures (missing, too close) raise `ValueError` in Python → CLI emits `{"type":"error"}` → Electron displays in UI. Chain preserved.
- **State lifecycle risks:** Two motion predictors with independent contamination policies; ensure each resets per `stabilize_folder` call (no module-level state).
- **API surface parity:** CLI is the only programmatic interface; its contract is breaking. Electron is the sole shipping caller and is updated in the same change.
- **Integration coverage:** The per-anchor tracking + rigid fit + smoothing + splice chain is only truly tested end-to-end on real footage (Unit 6). Synthetic tests cover each link but not the full 3800-frame regime.
- **Unchanged invariants:** Output folder naming (`_ESTABILIZADO`), progress protocol JSON shape, file output formats (JPEG/PNG per `jpeg_quality`), border-mode handling, debug-frame existence contract, ruff/ruff-format conventions.

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| Aggressive smoothing erases real scanner motion, producing a "sliding" look | Unit 6 visual inspection in DaVinci; fall back to moderate window if flagged. Smoothing strength is a single constant, easy to revert. |
| Splice detector over-fires on damaged-film regions (rapid transform variation) | Min segment length 30; dual-signal gate (NCC collapse OR transform jump); empirical threshold tuning in Unit 6. |
| 2× detection cost exceeds the user's patience | Still sub-10-minute on 3800 frames at realistic per-frame times; parallelization available as a later unit if needed. |
| Second anchor placement is confusing for Diego | Guided ordered prompts; labelled dots; reset returns to step 1. Revisit UX after first real session. |
| Scipy not transitively available via uv lockfile | If import fails, add scipy to `pyproject.toml`; scipy wheels are small and universally available. |
| Rotation matrix sign convention bug on first build | Unit 1 test scenarios include pure-rotation and translation+rotation synthetic cases; will surface sign errors immediately. |
| CLI breakage silently affects scripts outside the Electron app | Documented breaking change; no known external scripts; error message names the four required args clearly. |
| `target_x`/`target_y` in reports now ambiguous (two anchors, one reference) | `target_x`/`target_y` continue to refer to anchor1; new keys `anchor1_ref`/`anchor2_ref` disambiguate. Log lines updated. |

## Documentation / Operational Notes

- Update `CLAUDE.md` architecture section to describe the two-anchor + rigid + smoothed + segmented pipeline.
- Consider a `docs/solutions/` entry: failure mode (single-point-of-failure translation only; no rotation signal); cause (one anchor); resolution (two anchors + rigid fit + global smoothing + splice segmentation).
- Rebuild DMGs + ad-hoc codesign + open `.app` after Unit 6 (per `feedback_build_dmgs.md`, `feedback_codesign.md`).
- No release notes required beyond Diego; document the breaking CLI contract change in the next tag's release body if/when cut.

## Sources & References

- **Origin document:** `docs/brainstorms/2026-04-19-multi-anchor-and-global-trajectory-smoothing-requirements.md`
- Related code: `src/perforation_stabilizer_app.py`, `src/stabilizer_cli.py`, `electron/main.js`, `electron/renderer/renderer.js`, `tests/test_detection.py`
- Prior plans: `docs/plans/2026-04-14-001-refactor-remove-film-formats-user-anchor-plan.md`, `docs/plans/2026-04-18-001-refactor-robust-perforation-tracking-plan.md`
- Test batch: `EXPORT TEST FRAMES/` (Diego Fabriccio, Regular 8mm, 3500–3800 frames)
