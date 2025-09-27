from typing import Tuple, List, Dict
import numpy as np
from scipy.stats import trim_mean
from scipy.signal import find_peaks
from skimage import filters

from transforms import warp_polar
from fits import fit_ellipse_fitz

def _refine_peak(prof, p, window=5):
    start = max(0, p - window)
    end = min(len(prof), p + window + 1)
    x = np.arange(start, end)
    y = prof[start:end]
    if len(x) < 3:
        return float(p)
    try:
        a, b, _ = np.polyfit(x, y, 2)
    except np.linalg.LinAlgError:
        return float(p)
    if abs(a) < 1e-6:
        return float(p)
    refined_p = -b / (2 * a)
    # end is exclusive; accept strictly inside the window
    if start <= refined_p < end:
        return float(refined_p)
    return float(p)

def find_ellipses_from_polar_ridges(
    gray_img: np.ndarray,
    center: Tuple[float, float],
    **kwargs
) -> Tuple[List[Dict], Dict]:
    rmin_frac = kwargs.get("rmin_frac", 0.05)
    rmax_frac = kwargs.get("rmax_frac", 0.95)
    polar_height = kwargs.get("polar_height", 400)
    polar_width  = kwargs.get("polar_width", 720)
    trim_frac    = kwargs.get("trim_frac", 0.1)
    prominence   = kwargs.get("prominence", 0.05)
    peak_width   = kwargs.get("peak_width", 3)
    peak_dist    = kwargs.get("peak_dist", 10)
    refine_window= kwargs.get("refine_window", 5)
    per_angle_win= kwargs.get("per_angle_win", 5)   # +/- rows around global peak to search per angle

    h, w = gray_img.shape[:2]
    half_min = 0.5 * min(h, w)
    min_r = rmin_frac * half_min
    max_r = rmax_frac * half_min

    # 1) Polar unwrap (linear), and keep r_coords & angle
    polar_img, r_coords, angle = warp_polar(
        gray_img, center,
        output_shape=(polar_height, polar_width),
        radius=(min_r, max_r),
        scaling="linear"
    )

    # 2) Vertical derivative (emphasize radial transitions)
    sobel_r = filters.sobel_v(polar_img.astype(float, copy=False))

    # 3) Robust 1D profile over angles to find candidate ring rows
    profile = trim_mean(np.abs(sobel_r), trim_frac, axis=1)
    if profile.max() > 0:
        profile = profile / profile.max()
    peaks, _ = find_peaks(profile, prominence=prominence, width=peak_width, distance=peak_dist)
    refined_peaks = [_refine_peak(profile, int(p), window=refine_window) for p in peaks]

    ellipses: List[Dict] = []
    debug_data = dict(polar_img=polar_img, sobel_r=sobel_r, profile=profile,
                      peaks=peaks, refined_peaks=refined_peaks)

    # 4) Build real (x,y) samples for each candidate ring by refining per angle
    H, W = sobel_r.shape
    row_idx = np.arange(H)

    for peak_y in refined_peaks:
        # narrow per-angle search band
        lo = max(0, int(np.floor(peak_y - per_angle_win)))
        hi = min(H, int(np.ceil(peak_y + per_angle_win + 1)))

        xy_list = []
        for j in range(W):  # for each angle column
            col = np.abs(sobel_r[lo:hi, j])
            if col.size < 3 or np.all(col == 0):
                continue
            # local row of strongest ridge near global peak
            k = int(np.argmax(col)) + lo

            # sub-pixel refine by quadratic fit around k (clamp edges)
            k0 = max(1, k - 1)
            k2 = min(H - 2, k + 1)
            ys = row_idx[k0:k2+1]
            vs = np.abs(sobel_r[ys, j])
            try:
                a, b, _ = np.polyfit(ys.astype(float), vs.astype(float), 2)
                if abs(a) > 1e-9:
                    k_ref = float(-b / (2*a))
                    if k0 <= k_ref <= k2:
                        ky = k_ref
                    else:
                        ky = float(k)
                else:
                    ky = float(k)
            except np.linalg.LinAlgError:
                ky = float(k)

            # map refined row -> radius via r_coords (linear interp)
            ky_clamped = np.clip(ky, 0.0, H - 1.0)
            i0 = int(np.floor(ky_clamped))
            t  = ky_clamped - i0
            if i0 >= H - 1:
                r = float(r_coords[-1])
            else:
                r = float((1 - t) * r_coords[i0] + t * r_coords[i0 + 1])

            th = float(angle[j])
            x = r * np.cos(th) + center[0]
            y = r * np.sin(th) + center[1]
            xy_list.append((x, y))

        if len(xy_list) < 20:
            continue

        P = np.asarray(xy_list, dtype=float)
        res = fit_ellipse_fitz(P)
        if res:
            cx, cy, a, b, ang = res
            ellipses.append(dict(cx=cx, cy=cy, a=a, b=b, angle_deg=ang, n_points=len(P)))

    return ellipses, debug_data
