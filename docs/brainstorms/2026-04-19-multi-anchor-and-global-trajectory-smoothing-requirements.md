---
date: 2026-04-19
topic: multi-anchor-and-global-trajectory-smoothing
---

# Multi-Anchor Tracking + Global Trajectory Smoothing

## Problem Frame

The current pipeline (post-2026-04-14 refactor) locks stabilization to a single user-clicked anchor tracked per-frame by NCC template matching. Two structural weaknesses drive the stabilization failures Diego is seeing on 3500–3800-frame batches:

1. **Single-point-of-failure anchor.** If the template locks onto a neighbor perforation, loses NCC to exposure drift, or hits a damaged frame, that frame's translation is either wrong or interpolated. One bad detection = one bad frame, and rotational drift cannot be corrected with a single point at all (which is why rotation correction was removed on 2026-04-14).
2. **Purely local noise handling.** Detected positions are consumed frame-by-frame. Noise that survives the motion-plausibility gate passes straight into the warp. Failed/ambiguous frames are filled by linear interpolation between immediate neighbors — which itself may be noisy or land across a splice.

The fix is two complementary ideas deployed together:

- **Multi-anchor tracking:** the user clicks two reference points on the first frame; each is tracked independently; the pair yields a rigid transform (translation + rotation) per frame and each anchor serves as redundancy for the other.
- **Global trajectory smoothing:** after the per-frame detection pass, the full `(x[i], y[i], θ[i])` series is cleaned in one global pass — robust outlier rejection, aggressive smoothing, splice-segmented windows — before the second-pass warp.

## User Flow

```mermaid
flowchart TB
    A[User drops folder] --> B[Preview of frame 1 shown]
    B --> C["Status: 'Click reference 1'"]
    C --> D[User clicks point 1 — dot labelled 1]
    D --> E["Status: 'Click reference 2'"]
    E --> F[User clicks point 2 — dot labelled 2]
    F --> G{Both anchors set?}
    G -->|yes| H[Estabilizar enabled]
    G -->|reset| C
    H --> I[Pass 1: per-frame detection of both anchors]
    I --> J[Pass 2: global trajectory smoothing + splice segmentation]
    J --> K[Pass 3: rigid-transform warp per frame]
    K --> L[Write frames + report]
```

## Requirements

**Anchor selection (UI & input contract)**
- R1. The preview workflow requires exactly **two** reference points before stabilization can start. The "Estabilizar" button is disabled until both are set.
- R2. Anchor placement is guided and ordered: the UI prompts "Click reference 1", then after that click, prompts "Click reference 2". Dots on the preview are labelled **1** and **2**.
- R3. A single "Reset anchors" control clears both points and returns the prompt to the initial state. There is no per-anchor drag/reposition — to change a point, the user resets and re-clicks.
- R4. The two anchors must be separated by a minimum pixel distance on the first frame (enough to give a usable rotation lever arm). If the user's second click is too close to the first, the UI rejects it with a helpful message and waits for another click.

**Per-frame detection**
- R5. Each of the two anchors is tracked independently per frame using the existing contextual-template + top-K NCC + motion-predictor pipeline. Each anchor has its own template, its own motion predictor, and its own ambiguity/motion-rejection state.
- R6. A frame is considered **detected** only when **both** anchors succeed on that frame. If either anchor is ambiguous, motion-rejected, below confidence, or its template-match fails, the frame is marked as failed and its position is filled by the global smoothing pass in R10. Partial recovery from a single valid anchor is explicitly not done (see Key Decisions).
- R7. For each detected frame, a rigid transform (translation + rotation) is computed from the observed vs. reference positions of the two anchors. No shear/scale — strictly 2-DOF-translation + 1-DOF-rotation.

**Global trajectory smoothing**
- R8. After the per-frame detection pass, the full series of rigid-transform parameters across all frames is processed in a single global smoothing pass before the warp pass.
- R9. Smoothing is **aggressive** by design: the output trajectory is forced to be very smooth, on the premise that the scanner's true frame-to-frame motion is small and almost all apparent jitter in the detected positions is noise.
- R10. Frames flagged as failed in R6 have their transform parameters produced by the smoothed fit — not by naive linear interpolation between neighbors.
- R11. Robust outlier rejection (e.g., MAD threshold on residuals of an initial fit) identifies per-frame transform parameters that disagree with their neighborhood and replaces them with the smoothed value even when the frame was marked "detected."
- R12. Smoothing strength is a **hidden constant** — not exposed to the user. It is to be tuned empirically on Diego's `EXPORT TEST FRAMES/` batch and pinned in code.

**Splice / discontinuity handling**
- R13. The system detects film splices / trajectory discontinuities — characterized by a large, sustained jump in the per-frame rigid transform or by both anchors collapsing NCC on the same frame — and segments the batch at those boundaries.
- R14. The global smoothing window is **restarted** at each detected splice boundary. Smoothing does not bleed across a splice.
- R15. Splice count and splice-frame indices are recorded in the stabilization report.

**Reporting**
- R16. `stabilization_report.txt` adds: per-anchor detection counts (anchor 1 / anchor 2 / both), failed-frame count, outlier-replaced frame count, splice count, and the reference positions of both anchors.
- R17. Debug frames (when `debug_dir` is set) show both anchor candidates (top-K each) and the predicted position for each — not just one anchor.

## Success Criteria

- Diego's 3500–3800-frame batch (`EXPORT TEST FRAMES/`) runs end-to-end and produces a visibly stabilized output sequence with **no catastrophic per-frame jumps** (≥ half-a-perforation-spacing) — verified by watching the output sequence in DaVinci Resolve.
- Rotational drift across ≥100 consecutive frames is no longer visible by eye (was the original motivator for rotation correction before it was removed).
- Zero regressions on existing synthetic test batches: previously-stabilized synthetic sequences with both anchors at known positions still produce pixel-identical-within-tolerance output.
- Report surfaces the new metrics (R16) so future debugging is self-serve.

## Scope Boundaries

- **Exactly 2 anchors.** Not 1, not 3, not 1–N. A later iteration may extend if proven valuable.
- **Strict "both required" semantics (R6).** Partial-recovery from one good anchor is explicitly excluded even when the other anchor fails that frame — frames like this rely on the global smoother to fill them.
- **No user-facing smoothing knob.** One tuned constant ships.
- **No auto-suggested second anchor.** User places both points manually.
- **No draggable anchor repositioning.** Reset-and-reclick is the only edit flow.
- **No backward-compatibility with the current single-anchor CLI contract.** `--anchor-x/--anchor-y` is replaced by paired args for anchor 1 and anchor 2 (both required). The Electron UI is the primary caller; CLI scripts (if any) must adapt. This is a breaking change.
- **No shear/scale.** Rigid transform only.
- **No new detection algorithm.** Tracking reuses the existing contextual-template + top-K NCC + motion-predictor machinery, instanced twice.

## Key Decisions

- **Both-anchors-required (R6) over partial recovery.** Chosen deliberately: cleaner semantics, removes the need for a "which anchor do I trust this frame" heuristic, and the global smoother (R10) already handles the resulting gaps well. The cost — losing frames where exactly one anchor could have rescued — is acceptable because aggressive smoothing fills them indistinguishably.
- **Rotation restored.** Two anchors produce a meaningful lever arm for rotation with far less noise than the single-anchor ECC approach that was removed on 2026-04-14. Rotation drift was the original motivator; restoring it is the point of going multi-anchor.
- **Aggressive smoothing over fidelity-preserving smoothing.** Scanner frame-to-frame motion is genuinely small, so smoothing an almost-constant-plus-noise signal toward smoothness is cheap to do and rarely wrong. If it turns out to erase real motion on some rolls, revisit.
- **Smoothing window is a hidden constant.** No user knob in v1. Add a preset dropdown only if empirical tuning fails to find a one-size-fits-all value.
- **Splice detection in scope.** Without it, aggressive smoothing across a splice produces visible ringing in neighboring frames — would be a visible regression vs. the current linear interpolation behavior.
- **Reset is whole-state, not per-anchor.** Simpler UI, zero ambiguity about which dot gets cleared.

## Dependencies / Assumptions

- The existing tracking machinery (`_build_perforation_template`, `_detect_perf_spacing`, `_template_match_candidates`, `_MotionPredictor`, `_rank_candidates`, `_locate_anchor_in_frame`) is instanced-per-anchor without structural changes — **assumption to verify during planning**.
- The minimum anchor-separation constraint (R4) must be chosen so that rotation estimation noise is tolerable. Concrete value is an empirical tune — deferred to planning.
- Splice detection threshold — chosen empirically on Diego's footage — assumed tunable from the same batch used for smoothing strength.
- The Electron UI's preview click-to-anchor plumbing (established in the 2026-04-14 refactor) extends naturally to a two-click ordered flow without major redesign — **assumption to verify during planning**.

## Outstanding Questions

### Resolve Before Planning
*(none — all product decisions are closed)*

### Deferred to Planning
- [Affects R4][Technical] What is the minimum anchor separation threshold? Needs tuning on real frames.
- [Affects R7][Technical] Least-squares rigid-transform solver vs. closed-form two-point rigid fit — pick during planning.
- [Affects R8, R9, R10][Needs research] Concrete smoothing algorithm: Savitzky-Golay, L1 trend filter, robust spline, or Kalman-smoother. Pick the simplest that meets R9 on test footage.
- [Affects R11][Technical] Robust-outlier threshold (e.g., MAD multiplier); tune empirically.
- [Affects R13, R14][Technical] Concrete splice-detection signal (trajectory-delta threshold? joint-NCC-collapse threshold? both?) and minimum-segment length to avoid over-segmenting damaged regions.
- [Affects R5, R17][Technical] Memory / compute cost of running the tracking pipeline twice per frame on 4056×3040 scans — likely fine but worth a sanity check during planning.
- [Affects all][Technical] CLI argument shape for the new two-anchor contract (e.g., `--anchor1-x/--anchor1-y --anchor2-x/--anchor2-y`).

## Next Steps
→ `/ce:plan` for structured implementation planning
