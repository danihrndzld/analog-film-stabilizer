"""Integration tests for the direct-detection stabilization pipeline.

The acceptance metric: a jittery synthetic sequence, after stabilization, has a
locked-perforation position standard deviation well under 1px. The current
smoothing pipeline leaves most of the jitter — these tests drive its replacement.
"""

import os
import sys
import tempfile

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from perforation_stabilizer_app import stabilize_folder

FRAME_H = 900
FRAME_W = 1200
PERF_CX = 190
PERF_CY = 450
PERF_W = 90
PERF_H = 80


def _base_frame():
    """Black film base, one bright perforation, fixed scene texture on the right."""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    cv2.rectangle(
        frame,
        (PERF_CX - PERF_W // 2, PERF_CY - PERF_H // 2),
        (PERF_CX + PERF_W // 2, PERF_CY + PERF_H // 2),
        (235, 235, 235),
        -1,
    )
    rng = np.random.default_rng(7)
    frame[:, 470:] = rng.integers(40, 210, size=(FRAME_H, FRAME_W - 470, 3), dtype=np.uint8)
    return frame


def _shift(frame, dx, dy):
    return cv2.warpAffine(
        frame, np.float32([[1, 0, dx], [0, 1, dy]]), (FRAME_W, FRAME_H),
        borderMode=cv2.BORDER_CONSTANT,
    )


def _write_jitter_sequence(inp, shifts):
    base = _base_frame()
    for i, (dx, dy) in enumerate(shifts):
        cv2.imwrite(os.path.join(inp, f"f_{i:03d}.jpg"), _shift(base, dx, dy),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])


def _perf_centroid(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = gray[:, : int(FRAME_W * 0.32)]  # film-base band only
    ys, xs = np.where(gray > 180)
    if len(xs) == 0:
        return None
    return (float(np.mean(xs)), float(np.mean(ys)))


def _random_shifts(n=24, amp_y=70, amp_x=12, seed=3):
    rng = np.random.default_rng(seed)
    return [
        (float(rng.integers(-amp_x, amp_x + 1)), float(rng.integers(-amp_y, amp_y + 1)))
        for _ in range(n)
    ]


def test_jittery_sequence_locks_perforation_subpixel():
    """THE acceptance metric: post-stabilization perf-position Y std < 1px."""
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        shifts = _random_shifts()
        shifts[0] = (0.0, 0.0)  # reference frame unshifted
        _write_jitter_sequence(inp, shifts)

        anchor = (float(PERF_CX), float(PERF_CY))
        stabilize_folder(inp, out, anchor=anchor, jpeg_quality=0)

        centroids = []
        for i in range(len(shifts)):
            img = cv2.imread(os.path.join(out, f"f_{i:03d}.png"))
            assert img is not None
            c = _perf_centroid(img)
            assert c is not None
            centroids.append(c)
        ys = np.array([c[1] for c in centroids])
        xs = np.array([c[0] for c in centroids])
        assert ys.std() < 1.0, f"Y jitter not removed: std={ys.std():.2f}"
        assert xs.std() < 1.0, f"X jitter not removed: std={xs.std():.2f}"


def test_smooth_radius_is_a_noop():
    """smooth_radius must not change the output — it is accepted but ignored."""
    shifts = _random_shifts(n=8)
    shifts[0] = (0.0, 0.0)

    def run(radius):
        with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
            _write_jitter_sequence(inp, shifts)
            stabilize_folder(
                inp, out, anchor=(float(PERF_CX), float(PERF_CY)),
                smooth_radius=radius, jpeg_quality=0,
            )
            return cv2.imread(os.path.join(out, "f_003.png"))

    a, b = run(0), run(15)
    assert np.array_equal(a, b), "smooth_radius changed the output (should be ignored)"


def test_raises_without_anchor():
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        _write_jitter_sequence(inp, [(0.0, 0.0)])
        with pytest.raises(ValueError, match="anchor"):
            stabilize_folder(inp, out, anchor=None)


def test_raises_non_finite_anchor():
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        _write_jitter_sequence(inp, [(0.0, 0.0)])
        with pytest.raises(ValueError, match="anchor coordinates"):
            stabilize_folder(inp, out, anchor=(float("nan"), 450.0))


def test_empty_folder_raises():
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        with pytest.raises(RuntimeError, match="imágenes"):
            stabilize_folder(inp, out, anchor=(190.0, 450.0))


def test_outputs_one_image_per_input():
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        _write_jitter_sequence(inp, _random_shifts(n=6))
        stabilize_folder(inp, out, anchor=(float(PERF_CX), float(PERF_CY)), jpeg_quality=0)
        assert len([f for f in os.listdir(out) if f.endswith(".png")]) == 6


def test_report_has_direct_detection_metrics():
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        _write_jitter_sequence(inp, _random_shifts(n=6))
        summary = stabilize_folder(
            inp, out, anchor=(float(PERF_CX), float(PERF_CY)), jpeg_quality=0
        )
        for key in (
            "detection_rate", "perf_count", "interpolated_frames", "held_frames",
            "longest_gap", "target_x", "target_y", "smooth_radius_ignored",
        ):
            assert key in summary, f"missing report key: {key}"
        assert summary["smooth_radius_ignored"] is True
        with open(os.path.join(out, "stabilization_report.txt")) as f:
            assert "detection_rate" in f.read()


def test_blank_mid_frame_is_interpolated_full_output():
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        base = _base_frame()
        for i in range(5):
            cv2.imwrite(os.path.join(inp, f"f_{i:03d}.jpg"), _shift(base, 0, i * 4),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        # frame 2 is blank → detection misses it
        cv2.imwrite(os.path.join(inp, "f_002.jpg"),
                    np.zeros((FRAME_H, FRAME_W, 3), np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        summary = stabilize_folder(
            inp, out, anchor=(float(PERF_CX), float(PERF_CY)), jpeg_quality=0
        )
        assert len([f for f in os.listdir(out) if f.endswith(".png")]) == 5
        assert summary["failed_detections"] >= 1


def test_two_perf_dropped_frame_does_not_swap():
    """When only the far perforation is visible on a frame, the track must not
    jump to it (2000px-class swap); that frame is treated as missing."""
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        def two_perf(dy=0):
            fr = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
            for cy in (200, 600):  # spacing 400
                cv2.rectangle(fr, (PERF_CX - 45, cy - 40 + dy), (PERF_CX + 45, cy + 40 + dy),
                              (235, 235, 235), -1)
            return fr
        for i in range(5):
            cv2.imwrite(os.path.join(inp, f"f_{i:03d}.jpg"), two_perf(dy=i * 3),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        # frame 3: erase the UPPER perf → only the lower (400px away) is detectable
        fr = two_perf(dy=9)
        cv2.rectangle(fr, (PERF_CX - 60, 140), (PERF_CX + 60, 270), (0, 0, 0), -1)
        cv2.imwrite(os.path.join(inp, "f_003.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        summary = stabilize_folder(
            inp, out, anchor=(float(PERF_CX), 200.0), jpeg_quality=0
        )
        assert summary["perf_count"] == 2
        # The dropped upper-perf frame must be counted missing, not swapped to lower.
        assert summary["failed_detections"] >= 1


def test_single_perf_sequence_locks():
    """media-style single-perforation sequence stabilizes with no swap risk."""
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        shifts = _random_shifts(n=10, amp_y=50)
        shifts[0] = (0.0, 0.0)
        _write_jitter_sequence(inp, shifts)  # _base_frame has exactly one perf
        summary = stabilize_folder(
            inp, out, anchor=(float(PERF_CX), float(PERF_CY)), jpeg_quality=0
        )
        assert summary["perf_count"] == 1
        centroids = [
            _perf_centroid(cv2.imread(os.path.join(out, f"f_{i:03d}.png")))
            for i in range(len(shifts))
        ]
        ys = np.array([c[1] for c in centroids])
        assert ys.std() < 1.0
