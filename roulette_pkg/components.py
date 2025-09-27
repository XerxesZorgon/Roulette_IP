import numpy as np
from typing import Tuple, List, Dict, Callable, Optional
from skimage import morphology, measure

# ---------- morphology ----------

def morph_link(
    mask: np.ndarray,
    ksize: int = 3,
    *,
    close_iters: int = 1,
    dilate_iters: int = 1,
    ensure_bool: bool = True,
) -> np.ndarray:
    """Bridges small gaps in a binary mask to link nearby components.

    This function is useful for connecting broken segments of an edge map, which often
    result from noisy gradients or non-ideal lighting. It performs binary closing
    to fill small holes and gaps, followed by binary dilation to thicken the result,
    ensuring components that should be connected are.

    Args:
        mask: The input binary mask (can be bool or integer type).
        ksize: The diameter of the disk-shaped structuring element used for morphology.
        close_iters: The number of binary closing iterations to perform.
        dilate_iters: The number of binary dilation iterations to perform.
        ensure_bool: If True, the input mask is explicitly converted to boolean type
            to ensure consistent behavior. Recommended to leave as True.

    Returns:
        A boolean numpy array representing the linked mask.
    """
    m = mask.astype(bool) if ensure_bool else mask
    fp = morphology.disk(max(1, ksize // 2))

    out = m
    for _ in range(max(0, close_iters)):
        out = morphology.binary_closing(out, footprint=fp)
    for _ in range(max(0, dilate_iters)):
        out = morphology.binary_dilation(out, footprint=fp)

    return out


# ---------- connected components ----------

def _minimal_circular_span_deg(theta: np.ndarray) -> float:
    """Calculates the minimal continuous arc that covers a set of angles.

    This is a robust way to measure the angular "length" of a set of points on a
    circle, correctly handling the wrap-around point at -π/π. It works by finding
    the largest gap between sorted angles and taking the complement.

    Args:
        theta: An array of angles in radians. The wrapping (e.g., 0 to 2π or -π to π)
            does not matter.

    Returns:
        The minimal angular span in degrees, in the range [0, 360].
    """
    if theta.size == 0:
        return 0.0
    # map to [-pi, pi), sort
    th = (theta + np.pi) % (2 * np.pi) - np.pi
    th.sort()
    # cyclic gaps, largest gap -> complement is minimal span
    diffs = np.diff(np.r_[th, th[0] + 2 * np.pi])
    max_gap = diffs.max() if diffs.size else 2 * np.pi
    span = 2 * np.pi - max_gap
    return float(np.degrees(span))


def connected_arc_components(
    mask: np.ndarray,
    center_xy: Tuple[float, float],
    min_pixels: int = 50,
    min_span_deg: float = 6.0,
    *,
    rmin_frac: Optional[float] = None,
    rmax_frac: Optional[float] = None,
) -> Tuple[np.ndarray, List[Dict], Callable[[int], np.ndarray]]:
    """Finds and filters connected components in a mask to identify meaningful arcs.

    This function performs connected components analysis on a binary mask and then
    filters the resulting components based on geometric criteria to isolate those
    that are likely to be part of a circular or elliptical ring. It computes
    various statistics for each component, such as area, angular span, and radial
    distribution.

    Args:
        mask: A binary input mask (boolean or integer type).
        center_xy: The (x, y) coordinates of the center point, used for calculating
            radial and angular properties.
        min_pixels: The minimum number of pixels a component must have to be considered.
        min_span_deg: The minimum angular span (in degrees) a component must cover.
        rmin_frac: If provided, components with a median radius smaller than this
            fraction of the image's half-minimum dimension are discarded.
        rmax_frac: If provided, components with a median radius larger than this
            fraction of the image's half-minimum dimension are discarded.

    Returns:
        A tuple containing:
        - labels (np.ndarray): An image where each connected component is assigned a
          unique integer label.
        - selected (List[Dict]): A list of dictionaries, one for each component that
          passed the filtering criteria. Each dictionary contains detailed stats.
        - comp_pts (Callable[[int], np.ndarray]): A function that takes a component
          label and returns an (N, 2) array of its (x, y) pixel coordinates.
          This provides efficient O(1) access to component points.
    """
    cx, cy = center_xy
    H, W = mask.shape[:2]
    half_min = 0.5 * min(H, W)

    # Ensure boolean for stable morphology/labeling semantics
    m = mask.astype(bool)
    labels = measure.label(m, connectivity=2)
    regions = measure.regionprops(labels)

    # Pre-compute per-label points for O(1) retrieval
    pts_map: Dict[int, np.ndarray] = {}
    selected: List[Dict] = []

    # Optional radial thresholds in pixels
    rmin_px = None if rmin_frac is None else float(rmin_frac * half_min)
    rmax_px = None if rmax_frac is None else float(rmax_frac * half_min)

    for region in regions:
        if region.area < min_pixels:
            continue

        # region.coords -> (row, col); convert to (x, y)
        P = region.coords[:, ::-1]
        if P.shape[0] < 10:
            continue

        # Radial stats
        dx = P[:, 0] - cx
        dy = P[:, 1] - cy
        r = np.hypot(dx, dy)

        # Optional radial band filter
        if (rmin_px is not None and np.median(r) < rmin_px) or (rmax_px is not None and np.median(r) > rmax_px):
            continue

        # Angular span (robust to wrapping)
        theta = np.arctan2(dy, dx)
        span_deg = _minimal_circular_span_deg(theta)
        if span_deg < min_span_deg:
            continue

        lbl = int(region.label)
        pts_map[lbl] = P

        selected.append(dict(
            lbl=lbl,
            area=int(region.area),
            span_deg=float(span_deg),
            r_med=float(np.median(r)),
            r_mean=float(np.mean(r)),
            r_min=float(np.min(r)),
            r_max=float(np.max(r)),
        ))

    def comp_pts(lbl: int) -> np.ndarray:
        """Return (x,y) pixels for the component label."""
        return pts_map.get(lbl, np.empty((0, 2), dtype=int))

    return labels, selected, comp_pts
