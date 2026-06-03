---
date: 2026-04-08
topic: 8mm-detection-improvements
focus: Reduce 8mm Regular detection failure rate using community-proven OpenCV techniques and deep internet research
---

# Ideation: 8mm Regular Detection & Stabilization Improvements

## Codebase Context

**Project:** Electron + Python (OpenCV/NumPy) app stabilizing scanned analog film frames (Super 8, 8mm Regular, Super 16) by detecting perforation holes and translating each frame to a fixed pixel position.

**Current 8mm detection pipeline:**
- Crops left-side ROI (22% of frame width)
- CLAHE → Otsu threshold on grayscale+blur, adaptive fallback if Otsu saturates
- Morphological open/close with 3x3 kernel
- findContours → filter: area ≥ 0.4% ROI area (resolution-scaled), solidity ≥ 0.80, aspect 0.25-1.20, fill ≥ 0.65, centroid-x within 70% ROI
- Single-pass full-ROI scan: top-2 contours by score, topmost used as anchor
- Reject single candidates where cy > 50% of frame height (bottom-only guard)
- IQR outlier filter on batch y-positions, linear interpolation for failures
- BORDER_REPLICATE on warpAffine output

**Test batch:** 257 frames, 40 failed detections (15.6%) on 8mm Regular.

**Key research sources (deep web research, 2026-04-10):**
- [cpixip/sprocket_detection](https://github.com/cpixip/sprocket_detection) — edge-projection algorithm, community gold standard
- [jareff-g/AfterScan](https://github.com/jareff-g/AfterScan) — Python/OpenCV, threshold sweep 254→120, positional scoring
- [laluha/scan8mmfilm-app](https://github.com/laluha/scan8mmfilm-app) — white-reference adaptive threshold, documents exactly this failure
- [Alexamder/rpitelecine](https://github.com/Alexamder/rpitelecine) — median strip profile, per-axis detection, scipy labeling fallback
- [arnean/PerfPan](https://github.com/arnean/PerfPan) — per-hole quality scoring, copy-on-limit fallback
- [Helm 2020 (Springer)](https://link.springer.com/chapter/10.1007/978-3-030-64556-4_12) — DeepLabV3 mIoU 0.951 on synthetic+real dataset
- [Kinograph forums](https://forums.kinograph.cc/t/simple-super-8-sprocket-registration/1683) — community discussion of cpixip vs contour approaches

**Root cause analysis (from research):**
The 15.6% failure rate on 8mm Regular is driven by:
1. Overexposed frames where the perf "dissolves" into bright film base — Otsu threshold finds no bimodal boundary
2. The dark horizontal frame separator sits adjacent to the perf and merges with it at lower thresholds → merged contour fails aspect/fill filters
3. Single false-positive contour from film content lands in the valid position zone, passes all filters, and is used as the anchor when the real perf is missed
4. Top perf position guard (reject single candidates with cy > 50%) is not tight enough — cy in 30-50% zone passes the guard but is almost certainly not the perf

---

## Ranked Ideas

### Prior Session — Implemented (2026-04-08)

#### ✅ 1. Resolution-Scaled Area Threshold
**Description:** `area >= roi_h * roi_w * 0.004` with floor 200. Scales automatically across 2K/4K/6K scans.
**Status:** Implemented

#### ✅ 4. CLAHE Before Thresholding
**Description:** Apply CLAHE (clipLimit=2.0, tileGridSize=8×8) to grayscale ROI before Otsu.
**Status:** Implemented

#### ✅ 5. Solidity Filter
**Description:** solidity >= 0.80 filter (contour area / convex hull area) in _best_contour().
**Status:** Implemented

#### ✅ 7. BORDER_REPLICATE Instead of Black Fill
**Description:** borderMode=BORDER_REPLICATE in warpAffine call.
**Status:** Implemented

---

### Prior Session — Unexplored (2026-04-08)

#### 2. Temporal Search Region Narrowing
**Description:** After detecting perf on frame N, constrain valid centroid-y on frame N+1 to +/-15% of ROI height around previous cy.
**Rationale:** Eliminates distant false positives; perforations don't jump between frames.
**Downsides:** Requires refactoring detection loop; needs fallback when constrained search returns nothing. Superseded by Kalman filter (#12) which achieves the same with a better model.
**Confidence:** 75%
**Complexity:** Medium
**Status:** Unexplored (consider merging into Kalman idea #12)

#### 3. Template Matching Fallback — UPGRADED: Edge-Based
**Description:** Extract perf template as **Canny edge maps** (not raw grayscale) from top-5 highest-confidence frames; run `cv2.matchTemplate(canny_roi, canny_template, TM_CCOEFF_NORMED)` on failed frames. Maintain a rolling EMA-updated template (α=0.9 old + 0.1 new crop). Match threshold ≥ 0.60.
**Rationale:** Edge-based matching is invariant to linear illumination changes — survives overexposure where raw grayscale matching fails. Research confirmed: cpixip, AfterScan, and community all prefer structural (edge/gradient) matching over intensity matching for exposure-variable film.
**Downsides:** Template quality depends on Canny threshold selection (~50/150 starting point). EMA update needs careful gating on confidence.
**Confidence:** 82%
**Complexity:** Low
**Status:** Unexplored (upgraded from raw-grayscale to edge-based)

#### 6. Warm-Start ROI Calibration
**Description:** Pre-pass on first 30-50 frames to auto-calibrate ROI bounds and area thresholds.
**Rationale:** Removes false positives from film content in ROI; adapts to scanner framing variation.
**Downsides:** Adds calibration pre-pass; fails if first 50 frames are damaged. Superseded partly by Kalman-constrained search (#12) and vertical band tightening (#11).
**Confidence:** 70%
**Complexity:** Medium
**Status:** Unexplored

---

### New — From Deep Research (2026-04-10)

#### 8. Row-Scan Edge Projection (cpixip approach)
**Description:** Compute `cv2.Sobel(roi_gray, cv2.CV_64F, 0, 1, ksize=3)` (horizontal edges) on the left ROI. Reduce to a 1D row-mean profile: `profile = np.mean(np.abs(sobel), axis=1)`. Apply Gaussian blur (σ≈25 samples) to smooth. Two-pass peak detection: scan inward from frame edges to find coarse bounds (50% of max), then refine from center outward (20% of max). Returns top/bottom edge y-positions → centroid. For 8mm Regular: run two passes on upper/lower ROI halves independently.
**Rationale:** Community gold standard (cpixip/sprocket_detection, Kinograph forums). Detects brightness *transitions*, not absolute bright regions. An overexposed frame where Otsu fails can still have a detectable gradient at the perf boundary. No binary thresholding required. This is the single most exposure-robust detection approach documented in the community.
**Downsides:** Requires the perf edges to be the dominant horizontal edges in the ROI (valid for most scans; fails with heavy horizontal scratches). The 2-pass 8mm Regular adaptation is untested in the literature. Tuning the peak threshold for different scanner setups may be needed.
**Confidence:** 88%
**Complexity:** Medium
**Status:** Implemented (brainstormed 2026-04-10 → docs/brainstorms/2026-04-10-edge-projection-detection-requirements.md → planned → implemented 2026-04-10; algorithm adapted to local-maxima pair finding to handle high-background-gradient frames)

#### 9. Film-Base White Reference Adaptive Threshold
**Description:** Sample a reference strip from the right edge of the ROI (columns `roi_w*0.85` to `roi_w`, full height) — a region where the perf is never present, only film base. Compute `ref_mean = np.mean(ref_strip_gray)`. Set `threshold = ref_mean * 0.85` (tunable factor) as the primary threshold, replacing or preceding the fixed 210. Apply per-frame. Fall through to Otsu if ref_mean < 100 (very dark film).
**Rationale:** Explicitly documented by laluha/scan8mmfilm-app as the fix for "old cameras that exposed the whole film, causing false light near holes." Per-frame exposure normalization without adaptive-threshold block artifacts. Also used by jank324/8mm-film-scanner. The most direct fix for overexposed-frame failures.
**Downsides:** Assumes the right edge of the ROI is always film base — valid for left-side perf scans, may not hold if film is very warped or ROI is too wide. The 0.85 factor may need calibration per scanner.
**Confidence:** 85%
**Complexity:** Low
**Status:** Unexplored

#### 10. Per-Hole Quality Validation Before Midpoint (8mm-specific)
**Description:** For 8mm Regular, validate the top-2 detected candidates individually before computing the anchor. Apply independent position bands: top candidate must have `cy < frame_h * 0.35`, bottom candidate must have `cy > frame_h * 0.55`. If only 1 candidate passes, use it as the anchor directly (not midpoint). Replace the current blanket "reject entire frame if single candidate with cy > 50%" with "use valid single candidate directly."
**Rationale:** Current single-candidate rejection discards frames that could still produce a valid anchor from the top perf alone. More importantly, if the bottom "perf" is actually a dust blob or frame separator artifact, the midpoint is polluted by definition. Per-hole validation (per Lasergraphics ScanStation, rpitelecine, PerfPan approaches) recovers these frames.
**Downsides:** Slightly changes anchor semantics (top-perf centroid vs. midpoint for some frames) — may cause a ~10-20px shift in target_y vs. previous runs with the same film. Needs testing to verify the position band constants (35%/55%) match Diego's scanner framing.
**Confidence:** 85%
**Complexity:** Low
**Status:** Unexplored

#### 11. Tighter Vertical Band Constraint for 8mm Top Perf
**Description:** Change the current single-candidate position guard from "reject if cy > frame_h * 0.50" to "reject if cy > frame_h * 0.30" for 8mm Regular. The top perforation on Regular 8 sits at the frame boundary — its centroid should appear in the top 25-30% of frame height. A candidate at cy = 40-45% of frame height is almost certainly frame content or the frame separator, not the top perf.
**Rationale:** The bottom-half guard (50%) is too permissive. 8mm Regular perfs per SMPTE geometry are positioned at the frame boundary, well above the midpoint. Research (laluha, rpitelecine, Kinograph discussions) confirms the top perf should be in the top ~30% of the scanned frame. Multiple false-positive classes (frame content, grain blobs, film separator) cluster in the 30-50% zone.
**Downsides:** If the scanner framing is loose (perf shifted further into frame center than typical), the 30% cutoff may reject real perfs. The constant is scanner-dependent — may need to be a tunable parameter rather than hardcoded.
**Confidence:** 88%
**Complexity:** Low
**Status:** Unexplored

#### 12. Kalman Filter with Constrained Detection Window
**Description:** Maintain a `cv2.KalmanFilter(4, 2)` (state: x, y, vx, vy; Q=1e-3, R=5e-2) updated per successfully detected frame. Before running contour detection on each frame, get the Kalman prediction `(pred_x, pred_y)` and crop the detection to a `±30px` search window around this prediction. On detection failure, use the Kalman prediction as the interpolated value instead of the current linear batch interpolation. Re-initialize the filter when a batch of 5+ consecutive failures occurs.
**Rationale:** Constraining the search window on "difficult" frames eliminates false positives from film grain and content in the full ROI. The Kalman velocity model produces better predictions for consecutive failures than linear interpolation from batch endpoints — it knows the perf was drifting at 1-2px/frame and extrapolates accordingly. Subsumes prior idea #2 (temporal narrowing) with a more principled model.
**Downsides:** Adds statefulness to the currently stateless per-frame detection pass. Requires careful initialization on frame 0 and divergence recovery (e.g., after a splice or very long cluster of failures). Medium implementation complexity.
**Confidence:** 82%
**Complexity:** Medium
**Status:** Unexplored

#### 13. minAreaRect Axis-Alignment Filter
**Description:** After contour filtering (area, solidity, aspect, fill), add: `rect = cv2.minAreaRect(contour); angle = rect[2]`. Reject any contour where `abs(angle) > 8 and abs(angle - 90) > 8`. Perforations are punched perpendicular to the film strip — always nearly horizontal. Scratch artifacts and grain clusters that pass other filters are often diagonal.
**Rationale:** Referenced by multiple community implementations. Low-effort addition eliminating an entire class of false positives (oblique scratches, diagonal film defects) that have the right area/solidity/aspect but are rotated. 5 lines of code.
**Downsides:** Very slight risk of rejecting real perfs on severely warped film (>8° warp is physically possible but rare). The 8° threshold is tunable.
**Confidence:** 85%
**Complexity:** Low
**Status:** Unexplored

---

## Rejection Summary

### From prior session (2026-04-08)
| # | Idea | Reason Rejected |
|---|------|-----------------|
| 1 | Adaptive threshold as primary | Current Otsu-first hierarchy is correct; adaptive fallback already exists |
| 2 | Larger morphological kernel | Marginal benefit, risk of merging adjacent contours |
| 3 | Dual-polarity threshold | Perfs are always bright holes — inverted polarity not a real failure mode |
| 4 | Multi-threshold voting | 3x cost, attacks wrong bottleneck |
| 5 | Per-batch exposure normalization | Too vague; Otsu already per-frame adaptive |
| 6 | Aspect-ratio-weighted scoring | Over-engineering when problem is total rejection |
| 7 | Hu moment tiebreaker | Rotation-invariant metric irrelevant for axis-aligned rectangles |
| 8 | Hull vertex count | Redundant with solidity, noisier metric |
| 9 | Perimeter-sq/area | Duplicates solidity, less intuitive |
| 10 | Canny + rectangularity | Full pipeline rewrite for uncertain benefit |
| 11 | EMA position prior | Duplicates temporal narrowing with more complexity |
| 12 | Optical flow guard | Expensive; Kalman-constrained search (#12) achieves same goal cheaper |
| 13 | RANSAC sliding window | Over-engineering; IQR already in codebase |
| 14 | Continuous confidence score | Too vague without downstream consumer |
| 15 | Spline gap filling | Better to reduce failures than improve guessing |
| 16 | Partial-perf edge recovery | Rare edge case |
| 17 | Per-format geometry profile | User already selects format |
| 18-19 | ROI auto-tuning variants | Subsumed by warm-start calibration (#6) |
| 20 | Affine rotation correction | Requires 2 reliable points — the problem we're solving |
| 21-23 | Trajectory/Gaussian/per-axis smoothing | Don't apply — fixed median anchor, not trajectory tracking |
| 24 | Auto-crop | Not detection-related; trivial in DaVinci Resolve |
| 25 | Two-stage feature stabilization | Different product entirely |
| 26 | Weighted median anchor | IQR outlier rejection already adequate |

### From deep research session (2026-04-10)
| # | Idea | Reason Rejected |
|---|------|-----------------|
| R1 | Real-time rolling offset sanitizer | Addresses output smoothness not detection rate; premature while failure rate is 15.6% |
| R2 | AfterScan threshold sweep (254→120) | 27x per-frame attempts; less principled than white reference threshold which directly models the overexposure failure |
| R3 | Frame-separator exclusion strip | Separator position detection is itself unreliable; row-scan approach (#8) naturally avoids the merge problem |
| R4 | Conditional CLAHE | Marginal gain; clipLimit=2.0 is already mild; adds branching for little benefit |
| R5 | YOLOv8-nano fine-tuned | Valid but requires annotation effort; hold in reserve if Tier 1 improvements don't reach <5% |
| R6 | Green channel extraction | Marginal over CLAHE-normalized grayscale; extra code path |
| R7 | Per-axis independent detection | Over-engineering; horizontal axis much less critical than vertical |
| R8 | ECC fallback (findTransformECC) | ~100ms per failed frame = 6+ minutes added overhead at 15% failure on 3800 frames |
| R9 | SIFT/ORB feature matching | Drift accumulation over 3500+ frames disqualifies as primary; covered by edge template matching (#3) as fallback |
| R10 | FFT periodicity detection | Not applicable per-frame (N=1-2 perfs); only useful for full-strip scan mode |
| R11 | DeepLabV3 segmentation | Correct long-term direction but requires synthetic dataset generation; complexity disproportionate to remaining failures |

---

## Session Log
- 2026-04-08: Initial ideation — 33 candidates generated (5 frames), 7 survived adversarial filtering
- 2026-04-08: Brainstorming ideas 1, 4, 5, 7 (quick wins) — all 4 implemented in codebase
- 2026-04-10: Deep web research — 4 parallel research agents, 12 new candidates generated, 6 new survivors added (ideas 8-13). Ideas 2 and 6 retained as lower-confidence. Idea 3 upgraded to edge-based. Test batch: 40/257 failures (15.6%).
- 2026-04-10: Implemented ideas 9 (white reference threshold, ref_mean>190 guard), 10+11 (per-hole zone validation + 30% vertical band), 13 (minAreaRect angle filter). Net effective bad frames unchanged at 42 (41 explicit + 1 IQR) vs 42 original (40 + 2 IQR) — false positives correctly reclassified as failures.
- 2026-04-10: Brainstormed idea 8 (row-scan edge projection) → docs/brainstorms/2026-04-10-edge-projection-detection-requirements.md
- 2026-04-10: Implemented idea 8 (edge projection as primary detector). Algorithm adapted from rise/fall threshold approach to local-maxima pair finding — the original approach failed because film-content gradient keeps background level at 18-22 (never drops to thresh_lo). Two gradient peaks (top/bottom perf boundary, ~700px apart) are found via local maxima with min_perf_h≥15% filter. Result: 0/257 failures (down from 41, 100% detection rate). target_y=634px (vs 644.7 baseline; shift expected since 41 more genuine detections now contribute to median).
