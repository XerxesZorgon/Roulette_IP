import numpy as np, math
from typing import Tuple, List, Dict, Callable, Optional

# --- Robust Circle Fitting ---

def pratt_circle(pts: np.ndarray) -> Tuple[float, float, float]:
    """Performs a numerically stable algebraic circle fit using the Pratt method.

    This method is generally robust, especially for fitting circles to partial arcs,
    as it minimizes an algebraic distance rather than a geometric one. It is faster
    than iterative or RANSAC-based methods.

    Args:
        pts: An (N, 2) numpy array of (x, y) coordinates.

    Returns:
        A tuple (cx, cy, r) representing the center and radius of the fitted circle.
    """
    x = pts[:,0].astype(np.float64); y = pts[:,1].astype(np.float64)
    xm, ym = x.mean(), y.mean()
    u, v = x - xm, y - ym
    Suu, Svv, Suv = np.sum(u*u), np.sum(v*v), np.sum(u*v)
    Suuu, Svvv = np.sum(u*u*u), np.sum(v*v*v)
    Suvv, Svuu = np.sum(u*v*v), np.sum(v*u*u)
    A = np.array([[Suu, Suv],[Suv, Svv]], float)
    b = 0.5*np.array([Suuu + Suvv, Svvv + Svuu], float)
    # Prefer lstsq over solve to avoid hard failures on near-singular A
    uc, vc = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = uc + xm, vc + ym
    r = math.sqrt(max(1e-9, uc*uc + vc*vc + (Suu + Svv)/len(pts)))
    return float(cx), float(cy), float(r)

def fit_circle_ransac(points: np.ndarray, max_trials=200, residual_thresh=1.0, *,
                      relative=False, random_state: int | None = 42):
    """Performs a robust circle fit using the RANSAC algorithm.

    RANSAC (Random Sample Consensus) is highly effective at fitting a model to data
    that contains a significant number of outliers. It works by repeatedly selecting
    a random subset of points, fitting a circle to them, and then finding the fit
    that is supported by the largest number of inlier points.

    Args:
        points: An (N, 2) numpy array of (x, y) coordinates.
        max_trials: The maximum number of RANSAC iterations to perform.
        residual_thresh: The threshold for classifying a point as an inlier. A point is
            an inlier if its distance to the fitted circle is less than this value.
        relative: If True, `residual_thresh` is interpreted as a fraction of the
            circle's radius, making the threshold adaptive to the circle's size.
        random_state: A seed for the random number generator for reproducibility.

    Returns:
        A tuple (cx, cy, r, inlier_points) where (cx, cy, r) are the parameters of
        the best-fit circle and `inlier_points` is an array of the points that
        supported this fit.
    """
    rng = np.random.default_rng(random_state)
    best_mask = None
    best_c = (-1.0, -1.0, -1.0)
    n = len(points)
    if n < 3:
        return *best_c, np.empty((0,2))
    for _ in range(max_trials):
        i, j, k = rng.choice(n, 3, replace=False)
        tri = points[[i, j, k]]
        # Skip near-collinear samples
        area2 = abs(np.linalg.det(np.c_[tri, np.ones(3)]))
        if area2 < 1e-3:
            continue
        # Fit from 3 points
        x, y = tri[:,0], tri[:,1]
        A = np.c_[x, y, np.ones(3)]
        b = x*x + y*y
        c = np.linalg.lstsq(A, b, rcond=None)[0]
        cx, cy = c[0]/2, c[1]/2
        r = float(np.sqrt(max(1e-9, c[2] + cx*cx + cy*cy)))
        # Residuals
        d = np.sqrt((points[:,0]-cx)**2 + (points[:,1]-cy)**2)
        res = np.abs(d - r)
        thr = (residual_thresh*r if relative else residual_thresh)
        mask = res < thr
        if best_mask is None or mask.sum() > best_mask.sum():
            best_mask, best_c = mask, (float(cx), float(cy), r)
    if best_mask is None or best_mask.sum() < 3:
        return *best_c, np.empty((0,2))
    # Refit on inliers using a direct least-squares method for higher accuracy
    P = points[best_mask]
    x, y = P[:,0], P[:,1]
    A = np.c_[x, y, np.ones(len(P))]
    b = x*x + y*y
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    cx_refit, cy_refit = c[0]/2, c[1]/2
    r_refit = float(np.sqrt(max(1e-9, c[2] + cx_refit*cx_refit + cy_refit*cy_refit)))
    return cx_refit, cy_refit, r_refit, P

def fit_circles_for_components(selected_arcs: List[Dict], comp_pts_func: Callable[[int], np.ndarray], hub_xy: Tuple[float, float], img_shape: Tuple[int, int],
                               center_tol_frac: float = 0.15, rmin_frac: float = 0.1, rmax_frac: float = 0.8) -> List[Dict]:
    """Fits circles to arc components and filters them based on geometric constraints.

    This function iterates through a list of pre-filtered arc components, fits a
    circle to each one using the Pratt method, and then applies a series of
    sanity checks to discard poor fits. It filters based on radius limits and
    how closely the fitted circle's center aligns with the global `hub_xy`.

    Args:
        selected_arcs: A list of dictionaries, each representing a filtered arc component.
        comp_pts_func: A function that returns the (x, y) points for a given component label.
        hub_xy: The global (x, y) center coordinates to compare against.
        img_shape: The (height, width) of the image, used for scaling tolerances.
        center_tol_frac: The tolerance for how far a circle's center can deviate from
            the hub, as a fraction of the image's half-minimum dimension.
        rmin_frac: The minimum allowed radius, as a fraction.
        rmax_frac: The maximum allowed radius, as a fraction.

    Returns:
        A list of dictionaries, each representing a valid fitted circle with detailed
        parameters and statistics.
    """
    circles = []
    h, w = img_shape[:2]
    half_min = 0.5 * min(h, w)
    center_tol_px = half_min * center_tol_frac
    min_radius_px = half_min * rmin_frac
    max_radius_px = half_min * rmax_frac
    hub_cx, hub_cy = hub_xy

    for arc in selected_arcs:
        pts = comp_pts_func(arc["lbl"])
        if len(pts) < 10:
            continue

        cx, cy, r_pratt = pratt_circle(pts)

        distances_to_hub = np.sqrt((pts[:,0] - hub_cx)**2 + (pts[:,1] - hub_cy)**2)
        if distances_to_hub.size == 0:
            continue

        r_hub = float(np.median(distances_to_hub))
        if not np.isfinite(r_hub):
            continue

        if r_hub < min_radius_px or r_hub > max_radius_px:
            continue

        dist_to_hub = np.sqrt((cx - hub_cx)**2 + (cy - hub_cy)**2)
        if not np.isfinite(dist_to_hub):
            dist_to_hub = np.inf

        radius_residuals = np.abs(distances_to_hub - r_hub)
        residual_score = float(np.percentile(radius_residuals, 90))
        consistency_tol = max(3.0, 0.02 * r_hub)

        if dist_to_hub > center_tol_px and residual_score > consistency_tol:
            continue

        circles.append({"cx": float(hub_cx),
                        "cy": float(hub_cy),
                        "r": r_hub,
                        "lbl": arc["lbl"],
                        "n_points": int(len(pts)),
                        "residual_px": residual_score,
                        "fit_cx": float(cx),
                        "fit_cy": float(cy),
                        "fit_r": float(r_pratt)})

    return circles

# --- Ellipse Grouping and Refinement ---

def group_by_radius(circles: List[Dict], tol_px: float = 14.0) -> List[List[int]]:
    """Groups circles into clusters based on similar radii.

    This function uses a simple greedy clustering algorithm. It sorts circles by
    radius and iterates from largest to smallest, creating a new group for each
    unclaimed circle and adding all other nearby (within `tol_px`) circles to it.

    Args:
        circles: A list of circle dictionaries, each with an 'r' key for the radius.
        tol_px: The radius tolerance in pixels. Circles with radii within this
            distance of each other will be grouped together.

    Returns:
        A list of lists, where each inner list contains the indices of the circles
        belonging to that group.
    """
    if not circles:
        return []
    radii = np.array([c["r"] for c in circles], float)
    used = np.zeros(len(circles), bool)
    groups = []
    for i in np.argsort(-radii): # Iterate from largest to smallest radius
        if used[i]: continue
        ri = radii[i]
        # Find all unused circles within the tolerance
        idx = [j for j, rj in enumerate(radii) if not used[j] and abs(rj - ri) < tol_px]
        for j in idx: used[j] = True
        groups.append(idx)
    return groups

def _fit_ellipse_fitz_impl(pts: np.ndarray) -> Optional[Tuple[float, ...]]:
    """Core implementation of the Fitzgibbon ellipse fit."""
    x = pts[:,0].astype(np.float64); y = pts[:,1].astype(np.float64)
    # Design matrix
    D = np.vstack([x*x, x*y, y*y, x, y, np.ones_like(x)]).T
    # Scatter matrix
    S = D.T @ D
    # Constraint matrix
    C = np.zeros((6,6)); C[0,2] = C[2,0] = 2; C[1,1] = -1
    try:
        # Generalized eigenvalue problem
        eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(S) @ C)
    except np.linalg.LinAlgError:
        return None
    # Find eigenvector corresponding to the positive eigenvalue
    for i, val in enumerate(eigvals):
        if val > 0:
            return tuple(eigvecs[:,i].real)
    return None

def fit_ellipse_fitz(pts: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
    """Fits an ellipse to a set of points using the direct least-squares Fitzgibbon method.

    This method is fast and non-iterative. It solves a generalized eigenvalue problem
    to find the parameters of the ellipse that best fit the data in an algebraic sense.
    The implementation includes centering the data for improved numerical stability.

    Args:
        pts: An (N, 2) numpy array of (x, y) coordinates.

    Returns:
        An optional tuple (cx, cy, a, b, angle_deg) representing the center coordinates,
        major and minor axis lengths, and the rotation angle in degrees of the major axis.
        Returns None if the fit fails.
    """
    # Center the data for stability
    xm, ym = pts[:,0].mean(), pts[:,1].mean()
    x, y = pts[:,0] - xm, pts[:,1] - ym
    centered_pts = np.vstack([x, y]).T

    params = _fit_ellipse_fitz_impl(centered_pts)
    if params is None: return None
    a,b,c,d,e,f = params

    # Denormalize to get the final ellipse parameters
    angle_rad = 0.5 * np.arctan2(b, a - c)
    cx = (2*c*d - b*e) / (b*b - 4*a*c) + xm
    cy = (2*a*e - b*d) / (b*b - 4*a*c) + ym

    up = 2 * (a*e*e + c*d*d - b*d*e + (b*b - 4*a*c)*f)
    down1 = (b*b - 4*a*c) * ( (c-a)*np.sqrt(1+(b/(a-c))**2) - (c+a) )
    down2 = (b*b - 4*a*c) * ( (a-c)*np.sqrt(1+(b/(a-c))**2) - (c+a) )
    if down1 == 0 or down2 == 0: return None
    
    a_len = np.sqrt(abs(up/down1))
    b_len = np.sqrt(abs(up/down2))

    # Normalize angle to (-90, 90]
    angle_deg = (math.degrees(angle_rad) + 90.0) % 180.0 - 90.0

    # Ensure a_len is the major axis
    if a_len < b_len:
        a_len, b_len = b_len, a_len
        angle_deg = (angle_deg + 90) % 180 - 90

    return float(cx), float(cy), float(a_len), float(b_len), angle_deg

def refine_ellipses_from_groups(groups: List[List[int]], circles: List[Dict], comp_points: Callable[[int], np.ndarray]) -> List[Dict]:
    """Fits a single, refined ellipse to each group of circle/arc components.

    For each group of components believed to belong to the same ring, this function
    pools all of their constituent points and fits a single, high-quality ellipse
    to the entire point cloud. It includes subsampling for performance when dealing
    with a very large number of points.

    Args:
        groups: A list of groups, where each group is a list of indices into `circles`.
        circles: The list of circle dictionaries.
        comp_points: A function to retrieve the points for a given component label.

    Returns:
        A list of dictionaries, each representing a final, refined ellipse with its
        geometric parameters.
    """
    ellipses = []
    for gi, idxs in enumerate(groups):
        # Collect all points from the arcs in the group
        P = np.vstack([comp_points(circles[j]["lbl"]) for j in idxs])
        if P.shape[0] < 40:
            continue

        # Subsample for performance on very dense arcs
        if P.shape[0] > 4000:
            P = P[::4]
        elif P.shape[0] > 1000:
            P = P[::2]

        res = fit_ellipse_fitz(P)
        if res is None: continue
        cx, cy, a, b, ang = res
        ellipses.append(dict(group=gi+1, cx=cx, cy=cy, a=a, b=b, angle_deg=ang, n_points=int(P.shape[0])))
    return ellipses
