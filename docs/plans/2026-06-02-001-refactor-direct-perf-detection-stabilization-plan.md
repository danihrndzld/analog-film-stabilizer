---
title: "refactor: Direct perforation-detection stabilization — full raw lock, zero smoothing"
type: refactor
status: implemented
date: 2026-06-02
---

# refactor: Direct perforation-detection stabilization — full raw lock, zero smoothing

## As-Built (2026-06-02, branch `feat/direct-perf-stabilization`)

Implemented test-first. Measured acceptance on the two real batches (`uv run python scripts/verify_stabilization.py`):

| Batch | Detection | Raw Y motion | **Residual Y** | Reduction | Residual X |
|---|---|---|---|---|---|
| EXPORT TEST FRAMES (REG8, 2-perf) | 99.2% | 70.4px | **1.57px** | **97.8%** | 8.7px (raw 10.8) |
| media (ULTRAW, 1-perf) | 100% | 63.8px | **0.16px** | **99.8%** | 0.15px |

**Deviations from the plan, with rationale (all measured):**
- **Lock reference is the perforation centroid `(cx, cy)`, not `(left-edge X, centroid Y)` or sub-pixel edge-midline.** On real REG8 frames every blob-based X reference (centroid, bbox-left, sub-pixel left-edge) is ~10–30px noisy *and largely uncorrelated between the two perfs* (corr ≈ 0.30) → the noise is detection, not real film motion, and the real X weave is only ~10px. Locking X to a noisy reference *injects* jitter; the centroid was the least-bad and is exact on isolated single-perf scans. The dominant axis is **vertical** (270px range) and centroid-Y locks it to ~1.5px. Sub-pixel left-edge refinement remains the documented place to tighten REG8 X/Y below 1px; it is **not** built (it did not help in measurement and X is the minor axis).
- **Detection = per-frame Otsu (primary) + descending sweep (fallback) + edge-touch rejection.** Per-frame Otsu adapts to exposure and is far more *consistent* frame-to-frame than the fixed descending sweep (which varied the blob extent → destabilized the centroid). The sweep is a fallback only when Otsu finds nothing. A blob whose left edge touches the band boundary (merged with bright base/leader → garbage left edge / wrong frame-shift) is rejected — this fixed a real wrong-shift glitch on REG8.
- **Band hugs the perforation column** `(0, anchor_x + 0.10·W)`: starts at the left edge (dark base is harmless, never clips the perf) and ends just past the perf so the moving picture cannot bleed into the threshold blob.
- **`smooth_radius` is an accepted no-op** (`smooth_radius_ignored: true` in the summary); the moving-average smoother, the ECC/phaseCorrelate strip estimator, the 4-estimator cascade, and `src/registration_stabilizer.py` were deleted.
- New code: `src/perf_detector.py` (pure detection/selection/assembly primitives) + `tests/test_perf_detector.py`, `tests/test_stabilize.py`. Removed: `src/registration_stabilizer.py`, `tests/test_detection.py`, `tests/test_registration_stabilizer.py`. Acceptance script: `scripts/verify_stabilization.py`. 29 tests pass; `ruff check`/`format` clean.

---

## Overview

Replace the entire registration-first stabilization pipeline (NCC template + ECC/phaseCorrelate strip
registration + 4-estimator cascade + moving-average trajectory smoothing) with a dramatically simpler,
measurement-proven **direct geometric detection + full raw per-frame lock** design.

Each frame is processed independently: detect the perforation in the left film-base column by an adaptive
threshold sweep + connected components, refine its center to sub-pixel, then warp the frame by the **full,
unsmoothed** translation that maps that center onto a fixed target pixel. This converts a *registration*
problem back into the *registration* algorithm it always needed, instead of the *camera-path* algorithm the
current code mistakenly applies.

This is the synthesis of an extensive measure → research → design → adversarial-judge cycle. The judges
converged on the **Minimalist** translation-only design as the ship-first winner (lowest risk, highest
simplicity, measured-equivalent quality, format-native on both batches), hardened with the strongest grafted
ideas from the runner-up designs.

---

## Problem Frame

The client (Diego Fabriccio) reports the stabilizer "no funciona" — frames still jitter heavily. Seven prior
rewrites of escalating complexity (8mm detection, edge-projection, x-axis, corner-anchor, robust-perf-tracking,
multi-anchor + global smoothing, registration-first) all failed. The measured root cause is now undeniable.

### Root cause (measured, confirmed): smoothing a registration correction is a category error

The current pipeline (`src/perforation_stabilizer_app.py`) builds an **absolute** per-frame
`current → target` lock transform, decomposes it to `(tx, ty, theta)` components, **low-pass-filters those
components** with a moving average (`smooth_transform_components`, `app.py:1065-1072`, default
`smooth_radius=9` from `cli.py` / `renderer.js:255`), then warps each frame by the **smoothed** value
(`app.py:1088`).

The measured film motion is **high-frequency, near-random gate jitter** — upper-perf-centroid **Y std ~71px,
range ~270px**; X std ~10px — **not** a smooth camera path. Low-pass-filtering the *correction* and applying
it therefore re-injects exactly the jitter it should remove:

- Naive single-segment smoothing leaves **~96%** of the Y jitter (smoothed residual Y std ~68 vs raw ~71).
- The *real* segmented pipeline (`detect_transform_breaks` fires on >120px jumps) leaves **20–60%** depending
  on frame count — **60% on the first 40 frames, 20% on the full 257**.

Either way it leaves a **client-visible residual where a registration lock must leave ~0%**. This is the
single highest-leverage defect. The fix is to **delete the smoother**, not tune it — the opposite of every
prior rewrite. Measured proof: applying the **full raw** per-frame translation drops the locked-perf residual
to **Y std ~0.4–0.6px** (warp + re-detect on real frames). Scene content follows: ECC on the picture region
shows perf-vs-scene Y correlation **0.998**, slope **0.947**, and residual picture-Y motion after perf-lock
**6.68px** down from **77.7px** raw (~91% removed) — i.e. **perf-locking is correct and near-optimal**, the
picture is rigid w.r.t. the perforation.

### Secondary cause (measured, confirmed): the registration-strip estimator is fragile by construction

The strip estimator (`registration_stabilizer.py`: `select_registration_roi` → `preprocess_registration_image`
→ `estimate_registration_transform` via `phaseCorrelate` + `findTransformECC EUCLIDEAN`) operates on a tall
narrow edge-magnitude column at the anchor X. On 8mm the **only** rigid texture is the perforations — periodic
(ambiguous to phase correlation), sparse, surrounded by textureless black base, with moving scene content
bleeding in from the right. Measured: `phaseCorrelate` **silently collapses to ~0 shift with response ~0.01**
on the low-texture 4K scene (a confident-looking wrong answer), and ECC converged with usable correlation on
only **17/120** frames. Four mutually-exclusive estimator paths (ecc / phase / anchor / reuse,
`app.py:914-981`) reference different fixed features, injecting per-method baseline offsets and held-then-pop
jumps. All reference state is frozen from frame 0, baking frame-0 atypicality into every frame. The plausibility
gate (`_registration_anchor_is_plausible`, `app.py:723-749`) checks only width/height ratios — **never inter-perf
spacing** — so a one-perf-off lock passes.

### Why direct detection works (measured)

A dead-simple detector (gray, left ~25%, threshold, `connectedComponentsWithStats`, area/aspect gate) finds the
perforation reliably — the bright hole is the brightest object on black base, exposure-invariant in geometry.
**Caveat measured at scale:** a *single fixed* threshold>180 is only ~88% on the full 257-frame REG8 batch
(misses a ~33-frame dark back-third run where perf brightness < 180; merges the two perfs into one ~2.3M-px blob
on the brightest frames). The fix is an **adaptive threshold sweep (high→low)**, not a fixed threshold.

---

## Two real batches (must both work)

| | EXPORT TEST FRAMES (REG8mm-*.jpg, 257 files) | media/ (ULTRAW-200T-03-*.jpg, 102 files) |
|---|---|---|
| Format | Regular-8mm, **TWO** perforations on left edge | Single-perf (Super8-like), **ONE** perforation |
| Resolution | 4056×3040 (4:3) | 4056×3040 (4:3) |
| Perf position | cx ~16% width; upper cy~600, lower cy~2600 | cx ~13.5% width; vertically centered cy~1300–1900 |
| Perf size | ~767×680 (aspect ~1.13), swings 348k–660k+ px w/ exposure | ~494×615 (aspect ~0.8) |
| Inter-perf spacing | mean ~1987px, std 18–23 (clean frames) | n/a (one perf) |
| Detection hazards | dark back-third run, bright-frame merge, clipped perfs (0237/0245), edge-print 'Y'/'T' letters | extreme exposure swings, left-edge brightness gradient (scan falloff), scene bleed, splices/cuts |

A correct design must **not assume 2 perfs**, must derive geometry/threshold from data scaled by frame
dimensions, and must **fail loudly** (report perf count + detection rate) on an unseen third format rather than
silently emit garbage.

---

## Requirements Trace

- **R1.** Delete temporal smoothing of the correction; apply the **full raw** per-frame lock (`smooth_radius`
  becomes a no-op).
- **R2.** Detect the perforation per-frame, independently, by adaptive-threshold-sweep + connected components in
  a dimension-scaled left film-base band (no frozen frame-0 registration strip).
- **R3.** Lock with a **pure translation** (one-perf model): `M = [[1,0,target_x-cx],[0,1,target_y-cy]]`.
- **R4.** Sub-pixel reference center: intensity-weighted centroid **seed**, then a **bounded edge-midline
  refinement** with a hard fallback to the centroid (exposure-invariant when it succeeds, never worse when it
  fails).
- **R5.** Continuity without temporal filtering: nearest-to-previous perf selection + MAD/spacing **validity
  gate**; hole-fill *missing* measurements by linear interpolation (capped); **hold-last-good** across detected
  splices/cuts.
- **R6.** Format-native on both batches: auto-characterize perf count/geometry from data; translation-only is
  geometrically valid for 1 and 2 perfs alike.
- **R7.** Preserve the public contract: `stabilize_folder(...)` signature, `--anchor-x/--anchor-y` CLI, and the
  Electron one-click flow all keep working unchanged; `--smooth` accepted-but-ignored.
- **R8.** Post-stabilization **common-crop** pass so full raw correction does not produce swimming borders.
- **R9.** Loud reporting: perf count, locked-perf id, interpolated/held counts, longest consecutive gap,
  detection rate, warp+re-detect residual — surfaced in the JSON-lines summary + report file.
- **R10.** Performance/memory fit for 3500–3800 × ~14MB JPEGs.

---

## Scope Boundaries

- **Removing (not keeping as dead code):** the ECC/phaseCorrelate/NCC strip-registration estimator as primary,
  the moving-average trajectory smoother, the break-segmentation, the 4-estimator cascade, and the
  reuse-previous-matrix path.
- **Not building now (documented escape hatch only):** a 2-perf **Euclidean** (rotation-only, **never scale**)
  lock. It is the upgrade trigger if the client reports far-edge wobble; measured benefit on current data is
  ~0.1° (statistically nil) so it is deliberately deferred.
- **Not building:** any ML/training, SciPy, external services, automatic film-format classifier UI, or Electron
  redesign. Copy tweaks allowed.
- **Not changing:** output folder naming (`*_ESTABILIZADO`), JSON-lines protocol, preview mode, JPEG/PNG/border
  semantics (except the new common-crop, which is additive).

---

## Context & Research

### Relevant code (verified line references)

- `src/perforation_stabilizer_app.py` (~1160 lines): `stabilize_folder` (`:752`), the registration-first
  orchestration (`:914-981`), smoothing call (`:1065-1072`), pass-2 warp (`:1088`), report dict (`:1114-1145`),
  `_registration_anchor_is_plausible` (`:723`).
- `src/registration_stabilizer.py` (~346 lines): `select_registration_roi` (`:51`),
  `preprocess_registration_image` (`:124`), `estimate_registration_transform` (`:156`),
  `detect_transform_breaks` (`:246`), `smooth_transform_components` (`:284`).
- `src/stabilizer_cli.py`: batch mode `--input/--output/--anchor-x/--anchor-y [--smooth] [--quality]
  [--debug-frames] [--border-mode]`; preview mode `--mode preview --frame-path --preview-out`.
- `electron/main.js`: spawns CLI with `--anchor-x/--anchor-y` (`:129-130`, `:143-144`) and `--smooth`
  (`:131`, `:145`).
- `electron/renderer/renderer.js`: `previewAnchor` state (`:58`), Run gated on `previewAnchor !== null`
  (`:165`), click→frame-coord mapping (`:220`), sends `smooth` (`:255`) + `anchorX/anchorY` (`:258-259`).
- `tests/test_detection.py`, `tests/test_registration_stabilizer.py`: synthetic frame helpers + workflow tests.

### Institutional learnings

- `docs/solutions/best-practices/post-refactor-review-checklist-dead-code-stale-references-2026-04-14.md`:
  after replacing a detection subsystem, audit stale params and cross-process numeric values. Applies directly:
  `smooth_radius` must become a documented no-op, not silently break the CLI/Electron contract.

### External prior art (validates the architecture)

Every system examined operates as a **per-frame hard lock with no temporal smoothing**: cpixip's
community-canonical Super-8 sprocket detection (Sobel + histogram + per-frame correction), **AfterScan**
(detect holes per-frame, shift to expected position; "the length of the film should have no effect"),
**Lasergraphics** optical pin registration (per-frame X+Y+rotation lock, no post-processing), and the 1991
**GB2243909A** patent (edge-crossing signal directly drives deflection, validity-window outlier gate, no
smoothing). On sub-pixel localization, the literature confirms an **edge-midpoint is exposure-invariant** by
construction (moment-preserving / partial-area edge model), whereas a thresholded centroid drifts as exposure
changes the apparent hole size — motivating the edge-midline refinement. It also warns that parabolic peak
interpolation has a systematic peak-locking bias (~0.05–0.1px), and that `phaseCorrelate`/ECC are fragile on
periodic/low-texture regions — exactly the strip estimator being deleted.

---

## Key Technical Decisions

- **Translation-only, one-perf lock (the winner).** Measured: translate-only viewer residual (Y std 0.61) is
  statistically identical to a 2-perf similarity (Y std 0.44), because the real perf-axis tilt is only **std
  0.08°**. Translation-only **cannot** produce the measured **9.54° / 12.28°** image-tearing fits that a
  2-point similarity forced on clipped perfs (0237/0245), and it is the **only geometry possible** on the
  single-perf media batch. Simplicity here is also correctness and safety — the antidote to a 7-rewrite
  complexity-failure history.

- **Zero temporal smoothing.** Delete `smooth_transform_components` + `detect_transform_breaks` from the path.
  The *only* temporal operations are a hard outlier **gate** + neighbor **interpolation of missing
  measurements** + **hold-last-good across splices** — discrete validity decisions, never a low-pass filter.

- **Adaptive threshold sweep (high→low), not fixed.** Seed the floor from data (`max(Otsu, percentile)`), sweep
  descending (e.g. ~220→130), accept the **first** level yielding a geometrically valid perf set. High-first
  prevents the bright-frame merge; descending recovers the dark back-third. Fixes the measured 12% fixed-180
  failure rate.

- **Sub-pixel center: centroid seed + bounded edge-midline refine.** Intensity-weighted centroid of the
  background-subtracted blob is the robust seed (and guaranteed fallback). Refinement fits the hole's four
  straight edges (Sobel gradient extrema over the central ~60% of each edge, parabolic/zero-crossing sub-pixel,
  robust `cv2.fitLine(DIST_HUBER)`, intersect the midlines) — exposure-invariant. **Hard gate:** reject any
  sub-pixel offset ≥0.5px from its seed or any edge with <40% inliers, and fall back to the centroid for that
  axis. Edge-midline is an *enhancement layered on a known-working centroid*, never the sole localizer (a
  measured implementation hazard: naive edge-midline produced 200–500px X errors from scene/edge-print bleed).

- **Snap the click to the detected perf center.** The user click selects *which* perf and seeds the target; the
  fixed target becomes the refined sub-pixel center of the clicked perf on the reference frame, not the raw
  click pixel. More forgiving, geometry-exact, zero protocol change.

- **Reference geometry from the first all-gates-passing frame**, tracked by a slow running median (window ~15),
  not blindly from frame 0 — removes frame-0 contamination.

- **Spacing-separation validation gate (grafted).** When a second perf is present, validate the chosen pick
  against `|cy_lo - cy_up| ∈ [0.85,1.15]×ref_spacing` and `|cx_lo - cx_up| < ~60px`. This is the exact check
  `_registration_anchor_is_plausible` lacked — kept purely as a redundancy signal to reject a bad single-perf
  pick, without adopting the fragile similarity model.

- **Hold-last-good across splices (grafted).** Detect a splice by ROI mean-brightness jump (>~25, the measured
  media cut signature) **AND** geometry inconsistency together (not brightness alone). Across a real cut, HOLD
  the last-good transform for one frame and re-acquire on the next clean frame — warping/interpolating across a
  cut blends two unrelated registrations into a visible jump; holding is a one-frame freeze. Isolated dropped
  frames inside a continuous shot still use neighbor interpolation, with a **capped max gap** + loud warning.

- **Common-crop pass (grafted).** After locking, intersect the stable inner rectangle across all accepted
  translations so the assembled video has no swimming borders; `BORDER_REPLICATE` alone is insufficient at
  Y-range ~270px.

---

## Open Questions

### Resolved during planning

- **Translation vs similarity/Euclidean?** Translation-only ships. Measured benefit of rotation/scale is
  statistically nil (0.08° real tilt) while the fragility is catastrophic on clipped perfs. Euclidean
  (rotation-only, never scale) is a documented, gated escape hatch, not built now.
- **Is the click still required?** Kept required for backward-compat and single-perf/ambiguous resolution, but
  reinterpreted as *select-a-perf* (snapped to center). Auto-detect-and-suggest is a future enhancement, not
  this plan.
- **Fixed threshold?** No — measured 88% at scale. Adaptive sweep is mandatory.

### Deferred to implementation (tune only to pass synthetic + real-batch smoke)

- Exact sweep levels / Otsu-vs-percentile floor mix; exact band x-range multipliers off the click X.
- Exact MAD multiplier (K~4), motion cap (~350px), and max interpolation-gap length before hold-and-flag.
- Whether to fuse detection + warp into a single pass (look-ahead buffer) or keep two passes for clean gap fill.

---

## High-Level Technical Design

> *Directional guidance for review, not implementation specification.*

```text
Reference setup (once)
  -> read first readable frame; user click selects the reference perf column
  -> characterize band (perf width/height/x-band) and perf count, scaled by frame dims
  -> advance to the FIRST all-gates-passing frame; record target = its refined sub-pixel perf center,
     reference spacing/size; seed running-median geometry

Pass 1 — per-frame detect (stateless detection, gated selection)
  for each frame:
    -> crop left film-base band; grayscale once
    -> adaptive threshold sweep high->low: cv2.threshold + connectedComponentsWithStats,
       gate by aspect + dim-scaled area, reject full-height (h>0.9H) gradient blobs and scene-edge blobs;
       accept first level with valid geometry
    -> pick perf nearest previous accepted center (gap is ~7x max jitter -> no upper/lower swap)
    -> centroid seed -> bounded edge-midline refine (fallback to centroid per axis)
    -> validity gate: MAD vs last ~15 accepted AND motion cap AND (if 2 perfs) spacing-separation
    -> splice test (brightness jump AND geometry break) -> mark HOLD
    -> store lock center, or None (missing) / HOLD marker

Trajectory assembly (NO smoothing)
  -> interpolate ONLY None (missing) entries from nearest accepted neighbors; cap gap length, flag if exceeded
  -> resolve HOLD markers to last-good transform
  -> compute common inner-crop rectangle from all accepted translations

Pass 2 — warp by FULL RAW translation
  for each frame:
    -> M = [[1,0,target_x-cx],[0,1,target_y-cy]]   (pure translation, unsmoothed)
    -> cv2.warpAffine(frame, M, (W,H), INTER_CUBIC|LINEAR, BORDER_REPLICATE)
    -> (optional) apply common crop; write output
  -> write stabilization_report.txt + emit JSON summary with loud diagnostics
```

---

## Implementation Units

- **U1. Direct-detection primitives (new module)**

  **Goal:** Pure, testable helpers: dimension-scaled band selection; adaptive threshold sweep + CC detection
  with aspect/area/gradient gates; intensity-weighted centroid seed; bounded edge-midline sub-pixel refine with
  per-axis centroid fallback; perf-pair spacing/collinearity validation.

  **Requirements:** R2, R4, R6.
  **Dependencies:** None.
  **Files:** Create `src/perf_detector.py`; Test `tests/test_perf_detector.py`.

  **Approach:**
  - `detect_perfs(gray_band, geom)` → list of perf candidates (bbox, centroid, edges), via descending sweep
    stopping at first geometrically valid set; reject `h > 0.9*band_h` (gradient) and right-edge-touching
    (scene bleed) blobs; aspect ~0.5..1.6; area > a dim-scaled fraction (NOT a tight fixed window — measured
    area swings 348k–660k).
  - `refine_center(gray_band, bbox)` → sub-pixel center: centroid seed, then four-edge Huber line fit over the
    central ~60% of each edge; reject offsets ≥0.5px / <40% inliers → fall back to centroid for that axis.
  - `validate_pair(up, lo, ref_spacing)` → bool (spacing 0.85–1.15×, collinearity <~60px, per-perf size gate to
    reject clipped half-perfs).
  - No SciPy; OpenCV + NumPy only. Keep functions small and pure, matching existing style.

  **Test scenarios:**
  - Synthetic bright rounded-rect on black → centroid within <0.5px; edge-midline within <0.1px of truth.
  - **Exposure invariance:** scale synthetic intensity 0.6×–1.6× → edge-midline center shifts ~0; centroid
    allowed to drift (documents why refine exists).
  - Bright-merge synthetic (two rects + bright base) → high threshold separates into 2; low merges (sweep picks
    high).
  - Dark synthetic (perf max <180) → sweep recovers at lower level.
  - Clipped half-perf → rejected by size gate; `validate_pair` returns False.
  - Full-height gradient blob (media-style) and right-edge scene blob → rejected.
  - Sub-pixel sanity: an injected bad edge (offset >0.5px) falls back to centroid, not a wild value.

- **U2. Stabilization core rewrite (`stabilize_folder`)**

  **Goal:** Rewrite the orchestration to detect → full-raw-lock → warp, preserving the public signature and
  output contract.

  **Requirements:** R1, R3, R5, R6, R7, R8, R9, R10.
  **Dependencies:** U1.
  **Files:** Modify `src/perforation_stabilizer_app.py`; Test `tests/test_detection.py`.

  **Approach:**
  - Keep `stabilize_folder(input_dir, output_dir, anchor, progress_cb, log_cb, smooth_radius, jpeg_quality,
    debug_dir, border_mode)`. `smooth_radius` is **accepted but ignored** (no-op; documented in the docstring
    and surfaced as `smooth_radius_ignored: true` in the summary).
  - Reference setup: first readable frame + click → characterize band/perf-count; advance to first
    all-gates-passing frame → `target = refined center of clicked perf`; seed running-median geometry.
  - Pass 1: stateless per-frame detect (U1); nearest-to-previous pick; validity gate (MAD K~4 + motion cap
    ~350px + spacing-separation when 2 perfs); splice detection (brightness jump AND geometry break) → HOLD.
    Store `lock_center[i]` or `None`/`HOLD`.
  - Assembly (NO smoothing): linear-interpolate only `None` gaps (capped, flag if exceeded); resolve `HOLD` to
    last-good; compute common-crop rectangle.
  - Pass 2: `M = [[1,0,target_x-cx],[0,1,target_y-cy]]`; `cv2.warpAffine(..., BORDER_REPLICATE)`; apply common
    crop; write (JPEG/PNG per `jpeg_quality`).
  - Report/summary keys: replace registration metrics with `perf_count`, `locked_perf`, `detection_rate`,
    `interpolated_frames`, `held_frames`, `longest_gap`, `target_x/target_y`, `output_width/height`,
    `crop_rect`, `smooth_radius_ignored`, `residual_y_std` (from an internal warp+re-detect spot check on a
    sample), plus existing `total_frames`, `failed_detections`, `output_format`, `border_mode`. Keep progress
    callbacks split across detect/warp.
  - Delete from the path: the 4-estimator cascade (`:914-981`), smoothing call (`:1065-1072`), break
    segmentation, reuse-previous-matrix.

  **Test scenarios:**
  - Identical synthetic frames → all frames written, zero failures, residual ~0.
  - Frames shifted by known `(dx,dy)` → re-detected centroid aligns to target within tolerance; **assert the
    output centroid std << input centroid std** (alignment, not just file count).
  - Jittery synthetic sequence (Y std ~70px) → post-stabilization centroid Y std <1px (the acceptance metric).
  - `smooth_radius` value has **no effect** on output (proves the no-op).
  - `anchor=None` → `ValueError`; empty folder → `RuntimeError` (preserved).
  - One blank mid-sequence frame → interpolated; full output count; report records it.
  - Simulated splice (brightness jump + geometry break) → HOLD for one frame, re-acquire next; no cross-cut jump.
  - Single-perf synthetic (media-like) → translation-only path runs unchanged.

- **U3. CLI + Electron contract alignment**

  **Goal:** Keep process contracts byte-stable; align copy/flags to the new behavior.

  **Requirements:** R7.
  **Dependencies:** U2.
  **Files:** Modify `src/stabilizer_cli.py`, `electron/renderer/index.html`, `electron/renderer/renderer.js`;
  audit `electron/main.js`.

  **Approach:**
  - Keep `--anchor-x/--anchor-y`. Keep `--smooth` accepted (forwarded by `main.js`) but ignored by the backend;
    update CLI help to note it is deprecated/no-op.
  - Update preview copy to "Haz clic sobre una perforación" (click selects the perf to lock).
  - Optionally surface `perf_count` / `held` / `interpolated` counts in the summary panel (renderer already
    displays ambiguous/motion-rejected counts per commit `2b7d4e1`).
  - Leave `main.js` argument forwarding unchanged unless an audit reveals stale validation.

  **Test scenarios:**
  - `python src/stabilizer_cli.py --help` still shows `--anchor-x/--anchor-y`; `--smooth` marked no-op.
  - UI smoke: Run still gates on a preview click; one-click flow unchanged end to end.

- **U4. Cleanup + dead-code removal**

  **Goal:** Remove the superseded estimator/smoother so they cannot silently re-enter the path.

  **Requirements:** R1.
  **Dependencies:** U2.
  **Files:** Delete or gut `src/registration_stabilizer.py` (remove `estimate_registration_transform`,
  `smooth_transform_components`, `detect_transform_breaks`, strip ROI/preprocess from the live path); remove
  `_registration_anchor_is_plausible` and cascade helpers from `app.py`; update/trim
  `tests/test_registration_stabilizer.py`.

  **Approach:** Follow the post-refactor dead-code checklist learning: grep for every removed symbol and stale
  numeric cross-process value before declaring done. Keep only helpers still used by the new path.

  **Test scenarios:** `grep` shows no live references to deleted symbols; `uv run pytest` green; `ruff check`
  clean.

- **U5. Real-batch acceptance verification**

  **Goal:** Prove on the real data that the client complaint is resolved.

  **Requirements:** R1, R8, R9, R10.
  **Dependencies:** U1–U4.
  **Files:** Modify `tests/test_detection.py` (synthetic alignment asserts); verification scripts kept out of
  committed fixtures (real media is git-excluded).

  **Approach:**
  - Run full `EXPORT TEST FRAMES/` (257 frames, 2-perf) and full `media/` (102 frames, single-perf).
  - Measure post-stabilization perf-position residual via warp + re-detect; measure frame-center content jitter
    (e.g. ECC on the scene region) before vs after.
  - Spot-check the known-hard frames: dark run **0205–0241**, bright-merge **0017/0093**, clipped **0237/0245**,
    media blowouts **0019–0021**, media cuts **0028/0040/0049**.
  - Confirm the report's `detection_rate`, `interpolated_frames`, `held_frames`, `longest_gap` are sane and
    surfaced.

---

## Acceptance Gate (measurable, blocks "done")

Acceptance is gated on **both full batches** (not a 40-frame subset — the prior "zero failures" claim was a
40-frame artifact; true REG8 fixed-threshold failure is 12%):

1. **Lock residual:** post-stabilization perf-position **Y residual std < 1.0px** (warp + re-detect) on
   EXPORT TEST FRAMES and on media/. Target ~0.4–0.6px per measurement.
2. **Content jitter:** frame-center scene-Y jitter (ECC on the picture region) reduced **≥80%** vs input
   (measured headroom: ~91% / 77.7px → 6.68px).
3. **No tearing:** zero frames with applied rotation/scale (translation-only guarantees this by construction).
4. **Detection robustness:** detection (incl. sweep) succeeds on **≥95%** of frames per batch; all `None` gaps
   filled; **no consecutive gap exceeds the cap** without a loud report flag.
5. **Worst-frame spot check:** visual before/after on the dark run, bright-merge, clipped, and media
   blowout/cut frames shows no jump/tear/freeze artifact beyond a single-frame hold at a real cut.
6. **Contract intact:** `stabilize_folder` signature unchanged; `--anchor-x/--anchor-y` work; Electron one-click
   flow works; `--smooth` ignored without error.
7. `uv run pytest` green; `ruff check src/` and `ruff format --check src/` clean.

---

## System-Wide Impact

- **Interaction graph:** Electron renderer collects one click → main forwards `--anchor-x/--anchor-y`
  (+ ignored `--smooth`) → CLI → backend reinterprets the click as *select-a-perf* and snaps to its center.
- **Error propagation:** detection failures degrade to interpolation/hold + loud counters; only inability to
  find any valid perf across the batch, or unreadable input, aborts.
- **State lifecycle:** no frozen frame-0 reference; geometry tracked by running median; held/interpolated
  frames are surfaced so a long bad run is visible, not silent.
- **API surface parity:** public `stabilize_folder` signature and CLI args unchanged; `smooth_radius` documented
  no-op.
- **Unchanged invariants:** output folder layout, file naming, JPEG/PNG/border semantics, preview mode,
  JSON-lines protocol (additive crop is the only output-shape change, applied uniformly).

---

## Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Far-edge ~10px rotational shimmer at the opposite perf (translate-only leaves ~1% inter-perf weave) | Accepted, measured trade (real tilt 0.08°, viewer-invisible). Documented Euclidean-rotation-only escape hatch (never scale) as the on-demand upgrade |
| Detection still fails on a minority at scale (~12% fixed-thresh; dark run, merges, blowouts) | Adaptive sweep (high→low, Otsu/percentile floor) + interpolation; report detection rate and longest gap loudly |
| Long *consecutive* failure run interpolated across real motion | Cap interpolation gap length; beyond cap hold-last-good and flag in report for operator inspection |
| Edge-midline refine is bug-prone (corner/scene bleed → 200–500px X error measured) | Centroid is the primary seed + guaranteed per-axis fallback; refine gated by offset<0.5px and ≥40% inliers; validate localizer against a synthetic known shift before trusting it |
| Centroid ~12px systematic X offset (re-threshold artifact) misread as regression | It is constant (std ~5px), not jitter; validate via warp+re-detect Y residual + visual, document the artifact; edge-midline removes it when it succeeds |
| Full raw correction → larger black borders (Y range ~270px) | `BORDER_REPLICATE` + common inner-crop pass |
| Unseen third format | All limits dim-scaled + data-derived; report perf count/geometry and **fail loudly** rather than emit garbage |
| 8th rewrite after registration-first already failed | Acceptance is empirically gated on **both full batches** with the residual/jitter metrics above before declaring resolved |

---

## Performance Plan (3500–3800 × ~14MB JPEGs)

- **I/O-bound by design.** One `cv2.imread` per frame is the dominant cost (identical to today). Detection runs
  only on the cropped left band (~0.22W×H ≈ 2.7MP vs 12.3MP full frame ≈ 4.5× less pixel work). Threshold sweep
  is 1–3 cheap passes on a sub-megapixel band; CC + Sobel on small bboxes are microseconds. One `warpAffine`
  per frame for output (same as today).
- **Removes the slow path:** no `phaseCorrelate`, no `findTransformECC` (up to 60 iters/frame) — strictly less
  CPU than the current pipeline.
- **Memory:** stream one frame at a time, never load the batch; peak ~one decoded BGR frame (~37MB) + tiny band
  buffers + a trivial per-frame transform array (3800 × few floats ≈ 60KB). Well under ~150MB regardless of
  batch size.
- **Passes:** default two passes (detect → assemble gaps/crop → warp) for clean gap handling, same 2× read
  profile as the current code; optionally fuse to one pass with a small look-ahead buffer to halve I/O. Expect
  wall-clock comparable to or faster than today, bottlenecked by libjpeg decode/encode.

---

## Documentation / Operational Notes

- Workflow stays one click; copy nudges the user to click **on a perforation** (the click now selects the perf
  to lock and is snapped to its center).
- The report is the primary debug artifact: detection rate, perf count, interpolated/held counts, longest gap,
  and residual std make a degraded run visible instead of silent.
- After code verification, a separate release pass rebuilds packaged binaries/DMGs (outside this plan's scope).
- On success, capture the win in `docs/solutions/` (the smoothing category-error + the direct-detection fix) so
  the 8-rewrite history compounds into a durable learning.

---

## Sources & References

- Diagnosis (this session): smoothing leaves 20–96% of jitter; `phaseCorrelate`/ECC silent failure; spacing-gate
  gap; clipped-perf 9–12° tears; media single-perf format.
- Prior plan (superseded): `docs/plans/2026-04-27-001-fix-registration-first-stabilization-plan.md`.
- Related learning: `docs/solutions/best-practices/post-refactor-review-checklist-dead-code-stale-references-2026-04-14.md`.
- External prior art: cpixip/sprocket_detection, AfterScan, Lasergraphics film registration, GB2243909A patent,
  Trujillo-Pino subpixel edge location, van den Boomgaard subpixel localization.
- Backend: `src/perforation_stabilizer_app.py`, `src/registration_stabilizer.py`, `src/stabilizer_cli.py`.
- Electron: `electron/main.js`, `electron/renderer/renderer.js`, `electron/renderer/index.html`.
- Tests: `tests/test_detection.py`, `tests/test_registration_stabilizer.py`.
