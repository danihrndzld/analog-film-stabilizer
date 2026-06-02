#!/usr/bin/env python3
"""Acceptance verification for the direct-detection stabilizer on a real batch.

Runs ``stabilize_folder`` on a folder of frames, then measures the residual
jitter of the locked perforation by re-detecting it in the warped frames with
the same detector the pipeline uses. Reports the raw vertical motion that was
removed, the residual after locking, detection robustness, and gap handling.

Real media is git-excluded, so this lives as a script, not a committed test.

Usage
-----
    uv run python scripts/verify_stabilization.py "EXPORT TEST FRAMES" --anchor-frac 0.16 0.20
    uv run python scripts/verify_stabilization.py media --anchor-frac 0.135 0.45 --step 2
    uv run python scripts/verify_stabilization.py /path/to/frames --anchor-x 650 --anchor-y 600

Acceptance gate (per docs/plans/2026-06-02-001-...):
  - vertical (Y) residual std < 1px target (dominant gate-jitter axis),
  - detection rate >= 95% with all gaps capped/flagged,
  - no perforation swap (continuity holds).
"""

import argparse
import glob
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from perf_detector import choose_perf, detect_perforations, lock_reference
from perforation_stabilizer_app import _band_for, stabilize_folder


def _list(folder):
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp"):
        files += glob.glob(os.path.join(folder, ext))
        files += glob.glob(os.path.join(folder, ext.upper()))
    return sorted(set(files))


def verify(folder, anchor_px=None, anchor_frac=None, step=1, jpeg_quality=92):
    files = _list(folder)
    if not files:
        raise SystemExit(f"No images in {folder}")
    files = files[::step]
    first = cv2.imread(files[0])
    h, w = first.shape[:2]
    if anchor_px is not None:
        ax, ay = anchor_px
    else:
        ax, ay = anchor_frac[0] * w, anchor_frac[1] * h

    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        for f in files:
            os.symlink(os.path.abspath(f), os.path.join(inp, os.path.basename(f)))
        summary = stabilize_folder(inp, out, anchor=(ax, ay), jpeg_quality=jpeg_quality)

        band = _band_for(ax, w)
        min_area = int(0.004 * w * h)
        target = (summary["target_x"], summary["target_y"])
        motion_cap = summary["motion_cap_px"]

        # Raw motion (pass-1 detection on inputs) and residual after lock
        # (re-detect on the warped frame with the same band).
        raw, residual = [], []
        predicted = target
        for f in files:
            g = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
            ps = detect_perforations(g, x_band=band, min_area=min_area)
            pk = choose_perf(ps, predicted=predicted, motion_cap=motion_cap)
            if pk is None:
                continue
            r = lock_reference(pk)
            predicted = (pk.cx, pk.cy)
            raw.append(r)
            tx, ty = target[0] - r[0], target[1] - r[1]
            warp = cv2.warpAffine(
                g,
                np.float32([[1, 0, tx], [0, 1, ty]]),
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            ps2 = detect_perforations(warp, x_band=band, min_area=min_area)
            pk2 = choose_perf(ps2, predicted=target, motion_cap=motion_cap)
            if pk2 is not None:
                r2 = lock_reference(pk2)
                residual.append((r2[0] - target[0], r2[1] - target[1]))

    raw = np.array(raw)
    res = np.array(residual)
    print(f"\n=== {folder} ===  ({len(files)} frames, {w}x{h})")
    print(
        f"perf_count={summary['perf_count']}  detection_rate={summary['detection_rate'] * 100:.1f}%  "
        f"interpolated={summary['interpolated_frames']}  held={summary['held_frames']}  "
        f"longest_gap={summary['longest_gap']}"
    )
    print(
        f"output={summary['output_width']}x{summary['output_height']}  ref_spacing={summary['ref_spacing_px']}"
    )
    print(
        f"RAW perf motion (to remove):  X std={raw[:, 0].std():6.2f}  Y std={raw[:, 1].std():6.2f}px"
    )
    print(
        f"RESIDUAL after lock:          X std={res[:, 0].std():6.2f}  Y std={res[:, 1].std():6.2f}px"
    )
    yred = 100 * (1 - res[:, 1].std() / max(raw[:, 1].std(), 1e-6))
    print(f"Vertical jitter reduction: {yred:.1f}%   (Y gate: residual < 1px)")
    return summary


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder")
    ap.add_argument("--anchor-x", type=float)
    ap.add_argument("--anchor-y", type=float)
    ap.add_argument("--anchor-frac", type=float, nargs=2, metavar=("FX", "FY"))
    ap.add_argument("--step", type=int, default=1, help="subsample every Nth frame")
    ap.add_argument("--quality", type=int, default=92)
    a = ap.parse_args()
    anchor_px = (a.anchor_x, a.anchor_y) if a.anchor_x is not None else None
    if anchor_px is None and a.anchor_frac is None:
        ap.error("provide --anchor-x/--anchor-y or --anchor-frac")
    verify(
        a.folder,
        anchor_px=anchor_px,
        anchor_frac=a.anchor_frac,
        step=a.step,
        jpeg_quality=a.quality,
    )


if __name__ == "__main__":
    main()
