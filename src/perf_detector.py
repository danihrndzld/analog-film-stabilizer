"""Direct geometric perforation detection for analog film stabilization.

The perforation hole is the brightest object on the dark film base. We localize
it by an adaptive threshold sweep + connected components, then take a sub-pixel
intensity-weighted centroid. This is exposure-invariant in geometry and far more
robust on sparse, periodic 8mm perforations than image-registration of a strip.

Pure functions only (OpenCV + NumPy). No temporal state lives here.
"""

from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class Perforation:
    """A detected perforation. ``cx, cy`` are sub-pixel, in full-frame coords."""

    cx: float
    cy: float
    x: int
    y: int
    w: int
    h: int
    area: int


# Fallback descending sweep, only used when the per-frame Otsu level yields no
# valid perforation. High-first separates perfs bridged by a bright film base on
# over-exposed frames; descending recovers dim perfs on dark frames.
DEFAULT_SWEEP = (230, 210, 190, 170, 150, 130, 110)

# Otsu can collapse to a near-zero threshold on a frame with no bright object
# (e.g. a blank/blown frame); floor it so we never threshold the dark base in.
_OTSU_FLOOR = 60

# Reject blobs whose bbox touches a band boundary (merged/bled, see _detect_at_level).
_EDGE_MARGIN = 2


def _detect_at_level(band, level, x0, min_area, aspect_range, max_height_frac):
    """Connected-components detection at one brightness threshold."""
    band_h = band.shape[0]
    _, binary = cv2.threshold(band, level, 255, cv2.THRESH_BINARY)
    n, _, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    perfs = []
    for i in range(1, n):
        bx, by, bw, bh, area = stats[i]
        if bw * bh < min_area:
            continue
        if bh > max_height_frac * band_h:
            # Full-height blob = scan falloff / blown-out base, not a perf.
            continue
        if bx <= _EDGE_MARGIN:
            # Left edge touches the band boundary: the blob merged leftward with
            # bright base/leader, so its left edge (our X lock reference) is
            # garbage. (Right-edge bleed into the picture is harmless — we lock
            # the left edge and the centroid Y, neither of which it corrupts.)
            continue
        aspect = bw / max(bh, 1)
        if aspect < aspect_range[0] or aspect > aspect_range[1]:
            continue
        ccx, ccy = centroids[i]
        perfs.append(
            Perforation(
                cx=float(ccx + x0),
                cy=float(ccy),
                x=int(bx + x0),
                y=int(by),
                w=int(bw),
                h=int(bh),
                area=int(area),
            )
        )
    perfs.sort(key=lambda p: p.cy)
    return perfs


def detect_perforations(
    gray,
    *,
    x_band=None,
    min_area=2000,
    threshold=None,
    aspect_range=(0.4, 2.5),
    sweep_levels=DEFAULT_SWEEP,
    max_height_frac=0.9,
):
    """Detect bright perforation holes in a grayscale frame.

    Parameters
    ----------
    gray : np.ndarray
        Grayscale (2D, uint8) frame.
    x_band : tuple(int, int) or None
        ``(x0, x1)`` horizontal band to search (the film-base column). Restricts
        detection to the perforation side so scene content cannot be matched.
        ``None`` searches the full width.
    min_area : int
        Minimum bounding-box area (px) for a blob to count as a perforation.
    threshold : int or None
        Force a single brightness threshold. ``None`` runs the adaptive sweep.
    aspect_range : tuple(float, float)
        Accepted bounding-box width/height ratio.
    sweep_levels : sequence[int]
        Thresholds tried high→low; the first level yielding ≥1 geometrically
        valid perforation wins.

    Returns
    -------
    list[Perforation]
        Detections sorted by vertical position (cy ascending).
    """
    h, w = gray.shape[:2]
    if x_band is None:
        x0, x1 = 0, w
    else:
        x0 = max(0, int(x_band[0]))
        x1 = min(w, int(x_band[1]))
    band = gray[:, x0:x1]

    if threshold is not None:
        levels = [int(threshold)]
    else:
        # Per-frame Otsu first: it adapts to exposure, isolating the perforation
        # from the base on both bright and dark frames, so the centroid is
        # consistent frame-to-frame. The descending sweep is only a fallback for
        # frames where Otsu finds no valid perforation.
        otsu, _ = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        levels = [max(_OTSU_FLOOR, int(otsu)), *sweep_levels]

    for level in levels:
        perfs = _detect_at_level(
            band, level, x0, min_area, aspect_range, max_height_frac
        )
        if perfs:
            return perfs
    return []


def lock_reference(perf):
    """The sub-pixel point used to lock the frame: the perforation centroid.

    Centroid Y is exposure-/clip-robust (the full-height band never clips the
    perforation vertically) and locks the dominant vertical gate jitter to ~1px.
    Centroid X is locked too — exact on isolated single-perforation scans, and
    on wide Regular-8 perforations a few-px residual remains because the hole's
    right side abuts the moving picture; that residual is the documented place to
    add sub-pixel left-edge refinement, and X is the minor axis (the dominant
    jitter is vertical). Kept as a named seam so that refinement has one home.
    """
    return (float(perf.cx), float(perf.cy))


def choose_perf(perfs, predicted, *, motion_cap):
    """Pick the perforation continuous with the tracked position.

    Returns the detection nearest ``predicted``, unless even the nearest is
    farther than ``motion_cap`` — in which case it returns ``None`` (treat the
    frame as a missed detection). This is the swap guard: real gate jitter is
    well under ``motion_cap`` while the gap to a neighbouring perforation is many
    times larger, so a one-perf-detected frame can never drag the track onto the
    wrong perforation.
    """
    if not perfs:
        return None
    px, py = predicted
    nearest = min(perfs, key=lambda p: (p.cx - px) ** 2 + (p.cy - py) ** 2)
    dist = ((nearest.cx - px) ** 2 + (nearest.cy - py) ** 2) ** 0.5
    if dist > motion_cap:
        return None
    return nearest


def interpolate_centers(centers, *, max_gap):
    """Fill ``None`` gaps in a list of (x, y) lock centers — no smoothing.

    Isolated missing measurements (run length ≤ ``max_gap``) are linearly
    interpolated between the surrounding known centers. A longer run is *held*
    at the last known center (rather than interpolated across, which would blend
    two unrelated registrations) and its indices are reported so the operator
    can inspect it. Leading/trailing gaps copy the nearest known center.

    Returns
    -------
    (filled, held) : (list[tuple(float, float)], list[int])
        ``filled`` has no ``None`` entries; ``held`` lists indices that were
        held across an over-long gap.
    """
    n = len(centers)
    filled = list(centers)
    held = []
    known = [i for i, c in enumerate(centers) if c is not None]
    if not known:
        raise ValueError("no valid perforation centers to assemble a trajectory")

    # Leading / trailing gaps: copy nearest known.
    for i in range(0, known[0]):
        filled[i] = centers[known[0]]
    for i in range(known[-1] + 1, n):
        filled[i] = centers[known[-1]]

    # Interior gaps between consecutive known indices.
    for a, b in zip(known[:-1], known[1:], strict=True):
        gap = b - a - 1
        if gap <= 0:
            continue
        (ax, ay), (bx, by) = centers[a], centers[b]
        if gap <= max_gap:
            for k in range(1, gap + 1):
                t = k / (gap + 1)
                filled[a + k] = (ax + (bx - ax) * t, ay + (by - ay) * t)
        else:
            for k in range(1, gap + 1):
                filled[a + k] = centers[a]
                held.append(a + k)
    return filled, held


def validate_pair(up, lo, ref_spacing, *, spacing_tol=0.15, max_dx=60.0):
    """True when two perforations form a plausible vertical pair.

    Redundancy gate (the check ``_registration_anchor_is_plausible`` lacked):
    the vertical gap must be within ``spacing_tol`` of the reference spacing and
    the two centers must be roughly column-aligned (``|Δcx| < max_dx``). Used to
    reject a bad single-perf pick without adopting a fragile similarity model.
    """
    if ref_spacing is None or ref_spacing <= 0:
        return False
    spacing = abs(lo.cy - up.cy)
    lo_b, hi_b = (1.0 - spacing_tol) * ref_spacing, (1.0 + spacing_tol) * ref_spacing
    if not (lo_b <= spacing <= hi_b):
        return False
    return abs(lo.cx - up.cx) < max_dx
