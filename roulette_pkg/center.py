import numpy as np
from typing import Tuple
from skimage import transform, filters, feature, measure

def estimate_center(gray: np.ndarray,
                    *,
                    rmin_frac: float = 0.05,
                    rmax_frac: float = 0.45,
                    sigma_canny: float = 1.4,
                    low_high=(0.05, 0.15)) -> Tuple[float, float]:
    """
    Estimate center via Circular Hough on Canny edges, with robust Otsu fallback.

    Returns (cx, cy) in pixel coordinates (x=col, y=row).
    """
    h, w = gray.shape[:2]

    # Gentle blur then Canny
    g = filters.gaussian(gray, sigma=sigma_canny, preserve_range=True)
    e = feature.canny(g.astype(float, copy=False),
                      sigma=1.0, low_threshold=low_high[0], high_threshold=low_high[1])

    # Radii band from image size (fractions of half-min dimension)
    half_min = 0.5 * min(h, w)
    rmin = max(5, int(rmin_frac * half_min))
    rmax = max(rmin + 2, int(rmax_frac * half_min))
    radii = np.arange(rmin, rmax, 2)

    # Hough on edges
    if radii.size > 0:
        hough_res = transform.hough_circle(e, radii)
        accums, cx_h, cy_h, rad_h = transform.hough_circle_peaks(hough_res, radii, total_num_peaks=5)
        if len(cx_h) > 0:
            d2 = (cx_h - w / 2.0) ** 2 + (cy_h - h / 2.0) ** 2
            i = int(np.argmin(d2))
            return float(cx_h[i]), float(cy_h[i])

    # Fallback: Otsu threshold; try both polarities
    gb = filters.gaussian(gray, sigma=2.0, preserve_range=True)
    t = filters.threshold_otsu(gb)
    th_pos = (gb > t).astype(np.uint8)
    th_neg = (gb < t).astype(np.uint8)

    def _centroid(th):
        M = measure.moments(th)
        if M[0, 0] == 0:
            return None
        cx = M[1, 0] / M[0, 0]
        cy = M[0, 1] / M[0, 0]
        return (float(cx), float(cy)), M[0, 0]

    cpos = _centroid(th_pos)
    cneg = _centroid(th_neg)
    if cpos and cneg:
        return cpos[0] if cpos[1] >= cneg[1] else cneg[0]
    if cpos:
        return cpos[0]
    if cneg:
        return cneg[0]

    # Last resort: image center
    return w / 2.0, h / 2.0
