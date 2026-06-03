---
date: 2026-04-23
topic: stabilization-quality-rethink
focus: Radically improve stabilization output quality within the current 2-anchor + NCC + rigid + savgol architecture. Target two user-reported symptoms — residual jitter/drift and detection failures / wrong-spot picks.
---

# Ideation: Stabilization Quality Rethink (Tune-What-Exists)

## Codebase Context

**Project:** Electron + Python (OpenCV / NumPy / SciPy) app that stabilizes scanned analog film frames (~3500–3800 per batch) by locking two user-selected reference points to fixed positions. Output is an `_ESTABILIZADO` folder + `stabilization_report.txt`.

**Pipeline (post-2026-04-19 refactor):**
1. User clicks `anchor1`, `anchor2` on preview of frame 0 (min separation 25% of min frame dim).
2. `_build_perforation_template` auto-sizes a tall grayscale patch around each anchor (width ≈ 1.2 · perf_w, height ≈ 2.5 · perf_h) via Otsu bbox detection.
3. `_detect_perf_spacing` runs **once** from anchor 1's column on frame 0 to estimate inter-perforation pitch.
4. Per-frame per-anchor detection in `_locate_anchor_in_frame`:
   - Crop BGR ROI ± `search_radius` around motion predictor's prediction; gray only the ROI.
   - `cv2.matchTemplate(TM_CCOEFF_NORMED)` → top-K=5 peak extraction with parabolic sub-pixel refinement and NMS.
   - `_rank_candidates`: NCC × proximity (`exp(-d / perf_spacing)`) × dominance.
   - Ambiguity gate (runner-up ≥ 0.85 · top AND offset ≈ perf_spacing) → reuse predictor, don't update.
   - Motion plausibility gate (lone top > 0.5 · perf_spacing from predicted) → reject.
   - `min_confidence = 0.3` hardcoded.
5. `rigid_fit_2pt` — closed-form rigid transform, **requires both anchors** per frame; else `(tx, ty, θ) = NaN`.
6. `detect_splices` — segment boundaries on (dual NCC < 0.25) OR (|Δtx| > 2·spacing, |Δty| > 2·spacing, |Δθ| > 2°).
7. `smooth_trajectory` — per-segment Savitzky–Golay (window=51, polyorder=3) with one-shot 3.5·MAD outlier refit per axis.
8. `cv2.warpAffine` with full 2×3 rigid matrix; `BORDER_REPLICATE`.

**Key files:**
- `src/perforation_stabilizer_app.py` (910 LOC)
- `src/trajectory_smoothing.py` (273 LOC)
- `src/stabilizer_cli.py` (181 LOC)
- `electron/renderer/renderer.js` (two-anchor UX)

**Known weaknesses observed during the code scan (these motivate the survivors below):**
- Template and `perf_spacing` are frozen from frame 0; if frame 0 is atypical (splice, fade-in, dust, exposure outlier) the whole pipeline is silently biased.
- `min_confidence = 0.3` is a hardcoded scalar — over-rejects dense scans, under-rejects bright scans.
- NCC runs on raw grayscale; `TM_CCOEFF_NORMED` is only affine-illumination-invariant, not robust to real flicker / density drift.
- The smoothed trajectory — the pipeline's most information-dense output — is consumed only by the warp; it is never fed back into detection.
- `rigid_fit_2pt` is all-or-nothing: one weak anchor NaNs the whole frame even when the other is perfect, forcing long linear gap-fills that savgol smears into visible "glide-and-snap" stretches.
- Top-K=5 is computed per frame but only `ranked[0]` is consumed; runner-ups and their cross-frame consistency are thrown away.
- Sub-pixel parabolic refinement already computes a peak-curvature denominator — never surfaced as a confidence signal.
- Ambiguous and motion-rejected frames contribute NaN to smoothing; partial signals are wasted.
- `_detect_perf_bbox` exists at build time but is never used as a per-frame shape-sanity gate.
- NaN gaps are filled by linear interpolation before savgol; long consecutive-NaN runs produce straight-line rigid parameters that smooth into visibly unnatural motion.

**Leverage points:**
- Calibration of the four single-frame-derived constants (template, perf_spacing, min_confidence, target position) compounds into every downstream gate.
- Feeding the smoothed trajectory back into a second detection pass tightens the search window, collapses ambiguity, and rescues most motion-rejected frames.
- Relaxing "both-anchors-required" from binary to graceful-degradation recovers whole segments currently lost to NaN.

**Past learnings consulted:**
- `docs/ideation/2026-04-08-8mm-detection-improvements-ideation.md` — community consensus on edge/gradient NCC (cpixip, AfterScan); this informs survivor #4.
- `docs/ideation/2026-04-10-x-axis-stabilization-ideation.md` — prior work on eliminating EP-fallback cx jumps; the current pipeline has since replaced that path.
- `feedback_build_dmgs.md` / `feedback_codesign.md` — every code change requires a full DMG rebuild + codesign before ship.

**User-declared focus (via AskUserQuestion 2026-04-23):**
- Primary symptoms: **output jitters/drifts** AND **detection fails / picks wrong spot**.
- Ambition: **tune what exists** — keep template-matching + 2-anchor rigid + savgol. No ML retraining, no UX overhaul, no architectural replacement.

## Ranked Ideas

### 1. Two-Pass Detection with Smoothed Trajectory as Per-Frame Prior
**Description:** Run the pipeline once end-to-end. Then run a second detection pass where each frame's predicted anchor position comes from pass-1's *smoothed* `(tx, ty, θ)` curve, not the local `_MotionPredictor`. Shrink `search_radius` to ~1.5× residual-std around the smoothed prior, and re-rank top-K candidates against it. Iterate to fixed point (typically 2 iterations). Splices are detected upstream as "frames where no NCC peak falls near the smoothed prior," replacing the current post-hoc jump/NCC-collapse detector.
**Rationale:** The smoothed trajectory is the most information-dense signal the pipeline produces — today it dies at the warp step. Feeding it back rescues ambiguous frames (global prior disambiguates perf twins), rescues motion-rejected frames (tight search window), and collapses the residual jitter that comes from borderline detections surviving a loose local predictor.
**Downsides:** ~1.5–2× detection compute. Must guard against convergence to a wrong local minimum on real splices — mitigated by moving splice detection to the prior-disagreement signal.
**Confidence:** 88%
**Complexity:** Medium–High
**Status:** Unexplored

### 2. Calibration Phase 0 — Robust Bootstrap from the Batch, Not from Frame 0
**Description:** Before templating, run a fast subsample pass (every ~20th frame). Use it to:
- (a) Validate frame 0 isn't a statistical outlier (luminance histogram, perf-region contrast, measured spacing). If it is, swap to the nearest in-distribution frame as the template source while keeping the user's anchor position as the target.
- (b) Build a consensus template by median-aligning patches from the top-N highest-NCC frames.
- (c) Set `min_confidence = median(NCC) − 1.5·MAD` per anchor.
- (d) Set `perf_spacing = robust median` across confident frames.
**Rationale:** Four hardcoded / single-frame-derived constants (template, perf_spacing, min_confidence, target position) silently bias every downstream gate for 3800 frames. One calibration pass fixes all four at once — textbook compounding leverage.
**Downsides:** Adds ~3–5% compute. If the subsample itself is biased (e.g., first frames are all leader footage), calibration inherits the bias. Needs a fallback path when fewer than ~5 confident detections exist in the subsample.
**Confidence:** 85%
**Complexity:** Medium
**Status:** Unexplored

### 3. Anchor-Pair Consensus Layer (Scale Gate + Single-Anchor Fallback + Cross-Anchor Ambiguity Resolver)
**Description:** Three related changes that share a cross-check:
- (a) **Scale gate:** per frame, compare `||pos1 − pos2||` to reference separation; reject `rigid_fit_2pt` when it deviates > 0.3·perf_spacing (catches single-anchor perf swaps before they corrupt the transform).
- (b) **Cross-anchor ambiguity resolver:** when anchor A is ambiguous but anchor B is confident, predict A via B + known geometry and pick the top-K candidate nearest that prediction (instead of reusing local predictor).
- (c) **Single-anchor fallback:** when one anchor fails for ≥ 3 consecutive frames but the other is clean, emit a single-anchor translation-only transform with θ borrowed from the smoothed neighbor trajectory, tagged with inflated uncertainty so weighted savgol downweights it.
**Rationale:** Today the two anchors are tracked independently and their agreement is never checked. Relaxing "both-anchors-required" from binary to graceful-degradation recovers segments where one perf column is transiently occluded (shutter shadow, splice tape), and the scale gate is a free perf-swap detector.
**Downsides:** Single-anchor segments still carry rotational ambiguity (inherited from smoothed prior). The per-frame anchor-separation state is a small addition. Failure taxonomy grows from 4 outcomes to 5.
**Confidence:** 82%
**Complexity:** Medium
**Status:** Unexplored

### 4. Gradient / Edge-Space NCC
**Description:** Replace `cv2.matchTemplate` input from raw grayscale to Sobel or Scharr gradient-magnitude maps (both template and search ROI). Optionally keep a cheap grayscale pass as tiebreaker. Prior ideation (2026-04-08) flagged this as community gold standard (cpixip, AfterScan) for exposure-drift robustness.
**Rationale:** Perforations are defined by their edges; interior luminance varies with scanner exposure, dust, and emulsion fog. `TM_CCOEFF_NORMED` is only affine-illumination-invariant, which breaks under real flicker. Edge-space NCC collapses a whole class of "below-threshold" failures that are illumination, not geometry.
**Downsides:** Gradient-magnitude NCC scores live in a different range than grayscale NCC — `min_confidence` and the ambiguity ratio need re-tuning. Gradient noise on low-contrast frames can spike NCC on grain. Sobel adds a cheap convolution per ROI.
**Confidence:** 78%
**Complexity:** Medium
**Status:** Unexplored

### 5. Confidence-Weighted Savitzky–Golay Smoothing
**Description:** Replace uniform savgol with a locally-weighted polynomial fit. Per-frame weight = `NCC_a · NCC_b · peak_curvature` (curvature is the parabolic-refine denominator, already computed at `src/perforation_stabilizer_app.py:186-202` and currently discarded). Ambiguous / motion-rejected / interpolated-NaN frames contribute at reduced weight instead of being binary-rejected. Replace one-shot MAD flag with continuous weights.
**Rationale:** Today NCC is a binary accept/reject signal, then thrown away. A frame with NCC = 0.95 and a frame with NCC = 0.32 (just above threshold) pull the smoothed curve equally hard — the curve bends toward the uncertain one and operator sees residual jitter. Peak curvature captures sub-pixel uncertainty that NCC alone misses.
**Downsides:** `scipy.signal.savgol_filter` doesn't support weights natively. Need manual windowed weighted-polyfit via `np.polyfit(..., w=weights)`, which is moderately slower. Harder to reason about window shape near segment boundaries.
**Confidence:** 82%
**Complexity:** Medium
**Status:** Unexplored

### 6. Per-Frame Otsu Bbox Shape Sanity Gate
**Description:** After the top candidate is chosen each frame, re-run `_detect_perf_bbox` (already implemented at `src/perforation_stabilizer_app.py:36-95`) at the matched position and verify the bbox width/height/aspect is within ~20% of frame-0's perforation. Reject matches that pass NCC but fail shape — these are bright-rectangular imposters (splice tape, burnt highlight, sprocket shadow).
**Rationale:** NCC is shape-blind — any bright pattern resembling the template scores high. A false positive on a highlight currently survives ranking and contaminates the rigid fit. The Otsu bbox is already in the codebase and cheap.
**Downsides:** Otsu on a low-contrast or faded patch can itself fail, producing false rejections on valid but difficult frames. Needs a "can't measure" fallback (skip the gate rather than reject).
**Confidence:** 75%
**Complexity:** Low
**Status:** Unexplored

### 7. Arc-Length / Local-Poly NaN Fill Instead of Linear
**Description:** Before savgol, replace linear interpolation across NaN runs with either arc-length-along-neighboring-trajectory interpolation or a short local polynomial fit from the 5–10 surrounding valid frames. Isolated change to `_interp_nans` in `src/trajectory_smoothing.py:177-185`.
**Rationale:** Long NaN runs currently become dead-straight rigid-parameter segments that savgol smears into visible "glide-and-snap" stretches. Swapping the fill strategy preserves the natural curvature of scanner motion.
**Downsides:** Local polynomial can overshoot near sharp real motion changes. Arc-length is well-defined only when the trajectory has curvature; degenerates to linear when it doesn't.
**Confidence:** 80%
**Complexity:** Low
**Status:** Unexplored

## Rejection Summary

| # | Idea | Reason rejected |
|---|------|-----------------|
| R1 | Perf-lattice joint N-anchor detection | Violates user-declared "keep 2-anchor" constraint |
| R2 | Forward-backward detection pass | Redundant with #1 (smoothed prior is already bidirectional via savgol) |
| R3 | Top-K Viterbi / runner-up tracking | Overlaps with #1 which retroactively corrects via smoothed prior |
| R4 | Film-base exposure strip for normalization | Redundant with #4 (gradient NCC removes illumination sensitivity) |
| R5 | Velocity/acceleration outlier gate pre-fit | Covered by existing motion-plausibility gate + MAD refit |
| R6 | Per-frame perf_spacing drift measurement | Noisy per-frame; partially covered by #2 calibration + splice detection |
| R7 | Rolling template refresh mid-batch | Subsumed by #2 (consensus template) + #4 (illumination-invariance) |
| R8 | Content-adaptive savgol window from residual spectrum | Over-engineering; fixed window is adequate once #5 is weighted |
| R9 | Sub-pixel refine operator's click | Template shape-context absorbs click error; marginal value |
| R10 | Crop output to valid-region intersection | UX/output concern, not stabilization; out of scope |
| R11 | Stabilized preview reel before full batch | UX addition; user scoped ambition to "tune what exists" |
| R12 | Per-frame quality heatmap in report | Diagnostic, not corrective |
| R13 | Silent-failure transparency report | Diagnostic, not corrective |
| R14 | Auto-pick anchor frame (swap frame 0) | Subsumed by #2 frame-0 validation |
| R15 | Refit template from top-N (standalone) | Subsumed into #2 |
| R16 | Auto-calibrate min_confidence (standalone) | Subsumed into #2 |
| R17 | Robust median perf_spacing (standalone) | Subsumed into #2 |
| R18 | Weight anchors by NCC in the rigid fit | Weaker form of #3 + #5 combined |
| R19 | Inter-anchor distance as scale gate (standalone) | Merged into #3 |
| R20 | Single-anchor rigid fallback (standalone) | Merged into #3 |
| R21 | Augmented splice detection (standalone) | Falls out of #1 naturally (prior-disagreement signal) |
| R22 | Iterate detection and smoothing to fixed point | Core of #1; not a separate idea |
| R23 | NCC-weighted savgol (standalone variants) | All three frame-5 variants merged into #5 |
| R24 | Content-adaptive window from motion stationarity | Duplicate of R8 |
| R25 | Sub-pixel peak curvature as weight (standalone) | Merged as input to #5 |

## Session Log

- 2026-04-23: Initial ideation — scope clarified via AskUserQuestion (symptoms: jitter+detection; ambition: tune-what-exists). Dispatched 6 parallel sub-agents across default frames (user pain; unmet need; inversion/removal; assumption-breaking; leverage; edge cases). 48 raw candidates generated, deduped to 25 unique, 3 cross-cutting combinations synthesized by the orchestrator, then adversarially filtered in 2 passes to 7 survivors. Top 3 by compounding leverage: #1 two-pass smoothed prior, #2 calibration phase 0, #3 anchor-pair consensus.
