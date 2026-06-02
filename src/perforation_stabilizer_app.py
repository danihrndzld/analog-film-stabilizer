"""Analog film stabilization by direct perforation detection.

Per frame, independently: detect the perforation hole in the left film-base
band, take its sub-pixel centroid, and warp the frame by the **full, unsmoothed**
translation that pins that centroid to a fixed target pixel. The perforation is
the only rigid reference on the film; locking it exactly removes gate jitter.

This is a *registration* problem, not a *camera-path* problem: there is no
intentional motion to preserve, so there is no temporal smoothing. The only
temporal operations are discrete validity decisions — a motion-cap continuity
gate and interpolation of missing measurements.
"""

import glob
import os

import cv2
import numpy as np

from perf_detector import (
    choose_perf,
    detect_perforations,
    interpolate_centers,
    lock_reference,
    validate_pair,
)

VALID_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp")

_BORDER_MODES = {
    "replicate": cv2.BORDER_REPLICATE,
    "constant": cv2.BORDER_CONSTANT,
    "reflect": cv2.BORDER_REFLECT_101,
}


def list_images(folder):
    files = set()
    for ext in VALID_EXTS:
        files.update(glob.glob(os.path.join(folder, ext)))
        files.update(glob.glob(os.path.join(folder, ext.upper())))
    return sorted(files)


def _band_for(anchor_x, w):
    """Horizontal film-base band around the clicked perforation column.

    Starts at the frame's left edge (the film base left of the perforation is
    dark and harmless) so the perforation's left edge — the stable X reference —
    is never clipped by the band boundary. Ends just past the perforation column
    to exclude the picture area, whose moving content must never be matched and
    whose brightness would otherwise bleed into the threshold blob.
    """
    x1 = min(w, int(anchor_x + 0.10 * w))
    return (0, x1)


def compute_common_crop(centers, target, w, h):
    """Inner rectangle valid across every full-raw translation (no swimming borders).

    For a translation ``(tx, ty) = target - center`` the output column range with
    real source pixels is ``[max(0, tx), w + min(0, tx)]`` (similarly for rows).
    The common crop is the intersection over all frames.

    Returns ``(x0, y0, x1, y1)`` clamped to a non-empty rectangle.
    """
    tx0, ty0, tx1, ty1 = 0.0, 0.0, float(w), float(h)
    for cx, cy in centers:
        tx = target[0] - cx
        ty = target[1] - cy
        tx0 = max(tx0, max(0.0, tx))
        tx1 = min(tx1, w + min(0.0, tx))
        ty0 = max(ty0, max(0.0, ty))
        ty1 = min(ty1, h + min(0.0, ty))
    x0, y0 = int(np.floor(tx0)), int(np.floor(ty0))
    x1, y1 = int(np.ceil(tx1)), int(np.ceil(ty1))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return (0, 0, w, h)
    return (x0, y0, x1, y1)


def stabilize_folder(
    input_dir,
    output_dir,
    anchor,
    progress_cb=None,
    log_cb=None,
    smooth_radius=9,
    jpeg_quality=0,
    debug_dir=None,
    border_mode="replicate",
):
    """Stabilize a folder of frames by locking the perforation to a fixed pixel.

    Parameters
    ----------
    input_dir, output_dir : str
        Input frame folder and output folder.
    anchor : tuple(float, float)
        User click selecting *which* perforation to lock. Snapped to the
        detected sub-pixel perforation center on the reference frame; that center
        becomes the fixed target for every frame.
    progress_cb, log_cb : callable or None
        Progress (0..1) and log-message callbacks.
    smooth_radius : int
        Accepted for backward-compatibility but **ignored** — this is a
        registration lock, not a smoothed camera path. Surfaced in the summary
        as ``smooth_radius_ignored``.
    jpeg_quality : int
        JPEG quality 1-100, or 0 for PNG lossless.
    debug_dir : str or None
        Folder for debug images on missed/held frames.
    border_mode : str
        Border fill for warpAffine: 'replicate', 'constant', 'reflect'.
    """
    if anchor is None:
        raise ValueError("Se requiere un punto de referencia (anchor).")
    ax, ay = float(anchor[0]), float(anchor[1])
    if not (np.isfinite(ax) and np.isfinite(ay)):
        raise ValueError("anchor coordinates must be finite.")

    files = list_images(input_dir)
    if not files:
        raise RuntimeError("No encontré imágenes dentro de la carpeta.")

    os.makedirs(output_dir, exist_ok=True)
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    total = len(files)

    def log(msg):
        if log_cb:
            log_cb(msg)

    log(f"Encontré {total} imágenes.")

    # ── Reference setup: snap the click to a detected perforation center ──────
    first = None
    for f in files:
        first = cv2.imread(f)
        if first is not None:
            break
    if first is None:
        raise RuntimeError("No pude abrir ningún frame de la carpeta.")

    h, w = first.shape[:2]
    if not (0 <= ax < w and 0 <= ay < h):
        raise ValueError("anchor coordinates must be inside the frame.")

    band = _band_for(ax, w)
    min_area = int(0.004 * w * h)

    ref_perfs = detect_perforations(
        cv2.cvtColor(first, cv2.COLOR_BGR2GRAY), x_band=band, min_area=min_area
    )
    ref_pick = choose_perf(ref_perfs, predicted=(ax, ay), motion_cap=0.15 * h)
    if ref_pick is None:
        raise RuntimeError(
            "No detecté una perforación cerca del punto seleccionado en el primer frame."
        )
    target = lock_reference(ref_pick)

    ref_spacing = None
    perf_count = len(ref_perfs)
    if perf_count >= 2:
        others = sorted(
            (p for p in ref_perfs if p is not ref_pick),
            key=lambda p: abs(p.cy - ref_pick.cy),
        )
        cand = others[0]
        spacing = abs(cand.cy - ref_pick.cy)
        if validate_pair(ref_pick, cand, ref_spacing=spacing):
            ref_spacing = spacing

    motion_cap = 0.5 * ref_spacing if ref_spacing else max(150.0, 0.15 * h)

    log(
        f"Perforación de referencia en ({target[0]:.1f}, {target[1]:.1f}); "
        f"perfs={perf_count}, espaciado={ref_spacing if ref_spacing else 'n/a'}, "
        f"banda x={band[0]}:{band[1]}, motion_cap={motion_cap:.0f}px."
    )
    if int(smooth_radius or 0) != 0:
        log("Nota: smooth_radius se ignora (la estabilización es un anclaje exacto).")

    # ── Pass 1: detect the perforation in every frame ─────────────────────────
    log("Fase 1: detectando perforación por frame...")
    centers = []
    predicted = (ref_pick.cx, ref_pick.cy)  # selection tracks the centroid
    missed = 0
    for i, f in enumerate(files, 1):
        frame = cv2.imread(f)
        if frame is None:
            centers.append(None)
            missed += 1
            log(f"No pude abrir: {os.path.basename(f)}")
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            perfs = detect_perforations(gray, x_band=band, min_area=min_area)
            pick = choose_perf(perfs, predicted=predicted, motion_cap=motion_cap)
            if pick is None:
                centers.append(None)
                missed += 1
            else:
                # Lock on the sub-pixel perforation centroid (see lock_reference).
                centers.append(lock_reference(pick))
                predicted = (pick.cx, pick.cy)
        if progress_cb:
            progress_cb(i / (total * 2))

    detection_rate = (total - missed) / total if total else 0.0
    log(f"Detección: {total - missed}/{total} frames ({detection_rate * 100:.1f}%).")

    # ── Assembly: fill missing measurements (no smoothing) ────────────────────
    max_gap = max(5, total // 100)
    filled, held = interpolate_centers(centers, max_gap=max_gap)
    longest_gap = _longest_run([c is None for c in centers])
    if held:
        log(
            f"Aviso: {len(held)} frames sostenidos sobre un corte largo "
            f"(>{max_gap} frames sin detección); revisar el reporte."
        )

    crop = compute_common_crop(filled, target, w, h)

    # ── Pass 2: warp by the FULL RAW translation, then common-crop ────────────
    log("Fase 2: anclando y guardando...")
    cv_border = _BORDER_MODES.get(border_mode, cv2.BORDER_REPLICATE)
    cx0, cy0, cx1, cy1 = crop
    out_w, out_h = cx1 - cx0, cy1 - cy0

    for i, f in enumerate(files, 1):
        frame = cv2.imread(f)
        if frame is not None:
            cx, cy = filled[i - 1]
            M = np.float32([[1, 0, target[0] - cx], [0, 1, target[1] - cy]])
            stabilized = cv2.warpAffine(
                frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv_border
            )
            stabilized = stabilized[cy0:cy1, cx0:cx1]

            basename = os.path.basename(f)
            if jpeg_quality == 0:
                basename = os.path.splitext(basename)[0] + ".png"
                cv2.imwrite(os.path.join(output_dir, basename), stabilized)
            else:
                cv2.imwrite(
                    os.path.join(output_dir, basename),
                    stabilized,
                    [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)],
                )

            if debug_dir and centers[i - 1] is None:
                _write_debug(debug_dir, f, frame, band, filled[i - 1])
        if progress_cb:
            progress_cb((total + i) / (total * 2))

    interpolated = sum(1 for c in centers if c is None) - len(held)
    summary = {
        "total_frames": total,
        "perf_count": perf_count,
        "detection_rate": round(detection_rate, 4),
        "failed_detections": missed,
        "interpolated_frames": interpolated,
        "held_frames": len(held),
        "longest_gap": longest_gap,
        "ref_spacing_px": round(float(ref_spacing), 1) if ref_spacing else None,
        "motion_cap_px": round(float(motion_cap), 1),
        "target_x": round(target[0], 3),
        "target_y": round(target[1], 3),
        "crop_rect": {"x0": cx0, "y0": cy0, "x1": cx1, "y1": cy1},
        "output_width": out_w,
        "output_height": out_h,
        "output_format": "png (lossless)"
        if jpeg_quality == 0
        else f"jpeg q{jpeg_quality}",
        "border_mode": border_mode,
        "smooth_radius_ignored": True,
    }

    with open(
        os.path.join(output_dir, "stabilization_report.txt"), "w", encoding="utf-8"
    ) as fh:
        fh.write("PERFORATION STABILIZATION REPORT\n")
        fh.write("================================\n")
        for k, v in summary.items():
            fh.write(f"{k}: {v}\n")

    log("Listo.")
    log(f"Frames: {total} | Detección: {detection_rate * 100:.1f}%")
    log(f"Tamaño de salida: {out_w}×{out_h} px")
    return summary


def _longest_run(flags):
    """Longest run of True in a boolean list."""
    best = run = 0
    for v in flags:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def _write_debug(debug_dir, src_path, frame, band, center):
    try:
        dbg = frame.copy()
        cv2.rectangle(
            dbg, (band[0], 0), (band[1] - 1, frame.shape[0] - 1), (255, 0, 255), 3
        )
        cv2.drawMarker(
            dbg,
            (int(center[0]), int(center[1])),
            (0, 255, 255),
            cv2.MARKER_CROSS,
            40,
            3,
        )
        cv2.putText(
            dbg,
            "missed -> interpolated/held",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 0, 255),
            2,
        )
        name = os.path.splitext(os.path.basename(src_path))[0] + "_debug.jpg"
        cv2.imwrite(os.path.join(debug_dir, name), dbg, [cv2.IMWRITE_JPEG_QUALITY, 80])
    except Exception:
        pass
