import numpy as np
from scipy.ndimage import sobel, gaussian_filter
from typing import Iterable, Tuple, Union, List

def fast_radial_symmetry_transform(
    image: np.ndarray,
    radii: np.ndarray,
    alpha: float,
    beta: float,
    std_dev: float,
    *,
    beta_as_quantile: bool = False,
    clamp_k: int = 1,
    normalize: bool = True,
    divide_by_radius: bool = False,
    sigma_mode: str = "fixed",
    return_per_radius: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Performs the Fast Radial Symmetry Transform (FRST) to find points of high symmetry.

    This transform is designed to find points that are centers of radial symmetry,
    such as the centers of circles or ellipses. It works by having pixels "vote"
    for their corresponding centers along the gradient direction. This implementation
    is highly vectorized and includes several enhancements over the basic algorithm.

    Args:
        image: The input 2D grayscale image. Float images in [0,1] are preferred,
            but integer types will be converted automatically.
        radii: An array of radii (in pixels) to test for symmetry.
        alpha: An exponent that controls the strictness of the orientation agreement.
            Higher values give more weight to pixels whose gradients point directly
            towards or away from a center. A value of 2 is common.
        beta: A threshold for gradient magnitude. Gradients below this value are ignored.
        std_dev: The standard deviation of the Gaussian filter applied to the symmetry map.
        beta_as_quantile: If True, `beta` is interpreted as a quantile (0-1) of the
            gradient magnitudes, making the threshold adaptive to image contrast.
        clamp_k: A clamping factor for the orientation accumulator. A value of 1 (default)
            treats all contributing gradients equally. Higher values can be explored.
        normalize: If True, the orientation and magnitude maps are normalized per radius,
            which helps to prevent larger radii from dominating the final result.
        divide_by_radius: If True, the final symmetry map for each radius is divided by
            the radius, further reducing bias towards large radii.
        sigma_mode: Determines how the Gaussian smoothing `std_dev` is applied.
            - "fixed": `std_dev` is used directly for all radii.
            - "proportional": `std_dev` is scaled by the current radius `r`.
        return_per_radius: If True, the function returns both the final combined symmetry
            map and a stack of the individual symmetry maps for each radius.

    Returns:
        If `return_per_radius` is False, returns a single 2D numpy array representing the
        final symmetry map.
        If `return_per_radius` is True, returns a tuple containing the final symmetry map
        and a 3D numpy array of the per-radius symmetry maps.
    """
    # --- dtype/range ---
    if not np.issubdtype(image.dtype, np.floating):
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32, copy=False)
        img = np.clip(img, 0.0, 1.0)

    h, w = img.shape[:2]

    # --- gradients ---
    gx = sobel(img, axis=1)
    gy = sobel(img, axis=0)
    g_mag = np.hypot(gx, gy)

    if beta_as_quantile:
        thr = float(np.quantile(g_mag, min(max(beta, 0.0), 1.0)))
    else:
        thr = float(beta)
    strong = g_mag > thr

    # unit gradients where strong
    gnx = np.zeros_like(gx, dtype=np.float32)
    gny = np.zeros_like(gy, dtype=np.float32)
    gnx[strong] = gx[strong] / g_mag[strong]
    gny[strong] = gy[strong] / g_mag[strong]

    x_coords, y_coords = np.meshgrid(np.arange(w, dtype=np.int32), np.arange(h, dtype=np.int32))

    S = np.zeros((h, w), dtype=np.float32)
    per_radius: List[np.ndarray] = []

    radii = np.atleast_1d(radii).astype(np.float32)
    for r in radii:
        if r <= 0:
            continue

        # orientation & magnitude accumulator for this radius
        O_n = np.zeros((h, w), dtype=np.float32)
        M_n = np.zeros((h, w), dtype=np.float32)

        # vote positions (± direction)
        px = np.rint(x_coords + r * gnx).astype(np.int32)
        py = np.rint(y_coords + r * gny).astype(np.int32)
        nx = np.rint(x_coords - r * gnx).astype(np.int32)
        ny = np.rint(y_coords - r * gny).astype(np.int32)

        pos_valid = strong & (px >= 0) & (px < w) & (py >= 0) & (py < h)
        neg_valid = strong & (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)

        # votes (orientation: ±1; magnitude: ±|∇I|)
        np.add.at(O_n, (py[pos_valid],  px[pos_valid]),  1.0)
        np.add.at(M_n, (py[pos_valid],  px[pos_valid]),  g_mag[pos_valid])
        np.add.at(O_n, (ny[neg_valid],  nx[neg_valid]), -1.0)
        np.add.at(M_n, (ny[neg_valid],  nx[neg_valid]), -g_mag[neg_valid])

        # clamp and normalize
        O_abs = np.abs(O_n)
        if clamp_k is not None and clamp_k > 0:
            O_abs = np.minimum(O_abs, float(clamp_k)) / float(clamp_k)

        if normalize:
            mmax = M_n.max()
            omax = O_abs.max()
            if mmax > 0:
                M_n = M_n / mmax
            if omax > 0:
                O_abs = O_abs / omax

        # per-radius symmetry
        S_r = M_n * (O_abs ** float(alpha))

        # smooth (fixed vs proportional to radius)
        if std_dev > 0:
            sigma = float(std_dev) * (float(r) if sigma_mode == "proportional" else 1.0)
            if sigma > 0:
                S_r = gaussian_filter(S_r, sigma=sigma)

        if divide_by_radius:
            S_r = S_r / max(1.0, float(r))

        S += S_r
        if return_per_radius:
            per_radius.append(S_r)

    if return_per_radius:
        return S, np.stack(per_radius, axis=0) if per_radius else np.zeros((0, h, w), dtype=np.float32)
    return S
