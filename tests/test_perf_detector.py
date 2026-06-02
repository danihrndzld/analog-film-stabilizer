"""Tests for direct perforation detection (src/perf_detector.py).

The detector localizes the bright perforation hole(s) on the dark film base
using an adaptive threshold sweep + connected components, returns a sub-pixel
centroid, and validates perforation pairs by spacing/collinearity.

Synthetic frames mimic the real Regular-8mm scans: bright rounded rectangles
on a near-black film base, with the (moving) photographed scene to the right.
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from perf_detector import (
    Perforation,
    choose_perf,
    detect_perforations,
    interpolate_centers,
    lock_reference,
    validate_pair,
)


def _perf(cx, cy):
    return Perforation(cx=cx, cy=cy, x=int(cx) - 45, y=int(cy) - 40, w=90, h=80, area=7200)

# ── Synthetic film-band helpers ────────────────────────────────────────────────

FRAME_H = 900
FRAME_W = 1200
PERF_W = 90
PERF_H = 80
PERF_CX = 190  # perforation column, ~16% of width (matches real REG8mm geometry)
BAND_X1 = 380  # film-base band right edge (left ~32%); scene lives to the right


def make_gray(
    perf_ys,
    *,
    frame_h=FRAME_H,
    frame_w=FRAME_W,
    perf_w=PERF_W,
    perf_h=PERF_H,
    cx=PERF_CX,
    bright=235,
    base=12,
    scene=True,
):
    """Grayscale film frame: bright perfs on dark base, optional bright scene.

    ``perf_ys`` are the vertical centers (px) of the perforation rectangles.
    """
    gray = np.full((frame_h, frame_w), base, dtype=np.uint8)
    if scene:
        # Busy mid-bright scene content to the right of the film base — must
        # never be mistaken for a perforation.
        rng = np.random.default_rng(0)
        gray[:, BAND_X1 + 40 :] = rng.integers(
            60, 200, size=(frame_h, frame_w - BAND_X1 - 40), dtype=np.uint8
        )
    for cy in perf_ys:
        x1, y1 = cx - perf_w // 2, int(cy) - perf_h // 2
        x2, y2 = cx + perf_w // 2, int(cy) + perf_h // 2
        cv2.rectangle(gray, (x1, y1), (x2, y2), bright, -1)
    return gray


# ── Detection ──────────────────────────────────────────────────────────────────


def test_detects_single_perforation_centroid():
    """One perforation → one detection with sub-pixel centroid at its center."""
    gray = make_gray([450])
    perfs = detect_perforations(gray, x_band=(0, BAND_X1), min_area=2000)
    assert len(perfs) == 1
    p = perfs[0]
    assert abs(p.cx - PERF_CX) < 1.0, f"cx={p.cx}"
    assert abs(p.cy - 450) < 1.0, f"cy={p.cy}"


def test_detects_two_perforations_sorted_by_y():
    """Two perforations → both detected, returned top-to-bottom."""
    gray = make_gray([250, 650])
    perfs = detect_perforations(gray, x_band=(0, BAND_X1), min_area=2000)
    assert len(perfs) == 2
    assert perfs[0].cy < perfs[1].cy
    assert abs(perfs[0].cy - 250) < 1.0
    assert abs(perfs[1].cy - 650) < 1.0


def test_rejects_thin_bright_line_by_aspect():
    """A wide, thin bright streak (edge-print/scratch) is not a perforation."""
    gray = make_gray([450])
    # Bright horizontal streak: area passes (300x15=4500) but aspect ~20:1.
    cv2.rectangle(gray, (40, 800), (340, 815), 240, -1)
    perfs = detect_perforations(gray, x_band=(0, BAND_X1), min_area=2000)
    assert len(perfs) == 1
    assert abs(perfs[0].cy - 450) < 1.0, "streak must be rejected, real perf kept"


def test_sweep_separates_perfs_bridged_by_bright_base():
    """On a bright frame, a low threshold merges the two perfs into one tall
    blob; the high→low sweep must pick a level that keeps them separate."""
    gray = make_gray([250, 650], base=12)
    # Mid-bright vertical bridge in the perf column (simulates a bright frame
    # where the inter-perf film base lightens), connecting the two perfs.
    cv2.rectangle(gray, (PERF_CX - 30, 250), (PERF_CX + 30, 650), 150, -1)
    # Re-stamp the bright perfs on top.
    for cy in (250, 650):
        cv2.rectangle(
            gray,
            (PERF_CX - PERF_W // 2, cy - PERF_H // 2),
            (PERF_CX + PERF_W // 2, cy + PERF_H // 2),
            235,
            -1,
        )
    perfs = detect_perforations(gray, x_band=(0, BAND_X1), min_area=2000)
    assert len(perfs) == 2, f"sweep failed to separate perfs: {perfs}"
    assert abs(perfs[0].cy - 250) < 2.0 and abs(perfs[1].cy - 650) < 2.0


def test_sweep_recovers_dim_perforation():
    """A dim perforation (max brightness ~150) is still found by descending
    the sweep below a high starting floor."""
    gray = make_gray([450], bright=150)
    perfs = detect_perforations(gray, x_band=(0, BAND_X1), min_area=2000)
    assert len(perfs) == 1
    assert abs(perfs[0].cy - 450) < 1.0


def test_rejects_full_height_blob():
    """A blown-out frame whose whole band is bright (one full-height blob with
    a non-thin aspect) is rejected — detection fails loudly, not silently wrong."""
    gray = np.full((FRAME_H, FRAME_W), 12, dtype=np.uint8)
    # Fill the entire film-base band bright, full height (aspect ~0.42 > 0.4).
    cv2.rectangle(gray, (0, 0), (BAND_X1, FRAME_H), 240, -1)
    perfs = detect_perforations(gray, x_band=(0, BAND_X1), min_area=2000)
    assert perfs == [], f"full-height blowout must not be read as a perf: {perfs}"


def test_rejects_blob_touching_band_left_edge():
    """A perf-shaped blob whose left edge reaches the band's left boundary is
    contaminated/merged (its left edge is no longer the film-base→hole
    transition) and must be rejected — locking its garbage left-edge X is what
    produced the wrong frame-shift on real REG8 footage."""
    gray = np.full((FRAME_H, FRAME_W), 12, dtype=np.uint8)
    # Valid aspect (220x150 ≈ 1.5) and area, but its left edge is at x=0.
    cv2.rectangle(gray, (0, 400), (220, 550), 235, -1)
    perfs = detect_perforations(gray, x_band=(0, BAND_X1), min_area=2000)
    assert perfs == [], f"edge-touching blob must be rejected: {perfs}"


def test_keeps_normal_perf_not_touching_edges():
    """A clean perforation with dark base on both sides is kept."""
    gray = make_gray([450])
    perfs = detect_perforations(gray, x_band=(0, BAND_X1), min_area=2000)
    assert len(perfs) == 1 and perfs[0].x > 2


# ── Pair validation (2-perf redundancy gate) ───────────────────────────────────


def test_validate_pair_accepts_correct_spacing_and_alignment():
    gray = make_gray([300, 700])  # spacing 400
    up, lo = detect_perforations(gray, x_band=(0, BAND_X1), min_area=2000)
    assert validate_pair(up, lo, ref_spacing=400)


def test_validate_pair_rejects_wrong_spacing():
    up = Perforation(cx=190, cy=300, x=145, y=260, w=90, h=80, area=7200)
    lo = Perforation(cx=190, cy=520, x=145, y=480, w=90, h=80, area=7200)  # spacing 220
    assert not validate_pair(up, lo, ref_spacing=400)


def test_validate_pair_rejects_horizontal_misalignment():
    # Lower "perf" is actually a scene blob far to the right → not collinear.
    up = Perforation(cx=190, cy=300, x=145, y=260, w=90, h=80, area=7200)
    lo = Perforation(cx=360, cy=700, x=315, y=660, w=90, h=80, area=7200)
    assert not validate_pair(up, lo, ref_spacing=400)


# ── Continuity: choose_perf (motion-cap, swap prevention) ──────────────────────


def test_choose_perf_picks_nearest_to_prediction():
    perfs = [_perf(190, 600), _perf(185, 2600)]  # upper + lower
    chosen = choose_perf(perfs, predicted=(190, 610), motion_cap=350)
    assert chosen is not None and abs(chosen.cy - 600) < 1


def test_choose_perf_rejects_swap_beyond_motion_cap():
    """Frame where only the LOWER perf was detected while tracking the upper:
    the 2000px jump exceeds the cap → return None (missing), never swap."""
    perfs = [_perf(185, 2600)]  # only lower detected this frame
    chosen = choose_perf(perfs, predicted=(190, 600), motion_cap=350)
    assert chosen is None, "must not jump to the far perforation"


def test_choose_perf_accepts_jitter_within_cap():
    perfs = [_perf(190, 740)]  # 140px from prediction — real gate weave
    chosen = choose_perf(perfs, predicted=(190, 600), motion_cap=350)
    assert chosen is not None and abs(chosen.cy - 740) < 1


def test_choose_perf_empty_returns_none():
    assert choose_perf([], predicted=(190, 600), motion_cap=350) is None


def test_lock_reference_is_the_perforation_centroid():
    """Lock reference is the sub-pixel perforation centroid (cx, cy)."""
    p = Perforation(cx=660.0, cy=600.0, x=300, y=265, w=720, h=670, area=400000)
    assert lock_reference(p) == (660.0, 600.0)


# ── Trajectory: interpolate_centers (fill missing, cap, hold) ──────────────────


def test_interpolate_fills_isolated_gap():
    centers = [(100.0, 200.0), None, (100.0, 240.0)]
    filled, held = interpolate_centers(centers, max_gap=5)
    assert filled[1] == (100.0, 220.0)  # linear midpoint
    assert held == []


def test_interpolate_holds_long_gap_and_flags():
    centers = [(100.0, 200.0), None, None, None, (100.0, 600.0)]
    filled, held = interpolate_centers(centers, max_gap=2)
    # Gap of 3 > max_gap=2 → hold last-good rather than interpolate across it.
    assert all(filled[i] == (100.0, 200.0) for i in (1, 2, 3))
    assert held == [1, 2, 3]


def test_interpolate_leading_gap_uses_first_known():
    centers = [None, None, (100.0, 300.0)]
    filled, held = interpolate_centers(centers, max_gap=5)
    assert filled[0] == (100.0, 300.0) and filled[1] == (100.0, 300.0)
