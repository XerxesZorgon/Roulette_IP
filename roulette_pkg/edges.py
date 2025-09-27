import numpy as np
from typing import Tuple
from skimage import feature, filters

def _is_float01(img: np.ndarray) -> bool:
    return np.issubdtype(img.dtype, np.floating) and np.nanmin(img) >= 0.0 and np.nanmax(img) <= 1.0

def canny_edges(gray: np.ndarray, low: float = 70, high: float = 160, blur: bool = True, *, as_uint8: bool = False) -> np.ndarray:
    """Performs Canny edge detection with dtype-aware thresholding.

    This function wraps `skimage.feature.canny` and provides a more intuitive
    thresholding behavior. If the input image is a float type in the [0,1] range,
    the thresholds are assumed to be in the same range. If the input is an integer
    type (like uint8), the thresholds are interpreted on a 0-255 scale, which is
    more common for integer images.

    Args:
        gray: The input 2D grayscale numpy array.
        low: The lower threshold for the hysteresis procedure.
        high: The upper threshold for the hysteresis procedure.
        blur: If True, a small Gaussian blur is applied before edge detection to
            improve stability.
        as_uint8: If True, the output boolean mask is converted to a uint8 image
            with values 0 and 255.

    Returns:
        A numpy array containing the binary edge map (boolean by default, or uint8
        if `as_uint8` is True).
    """
    img = gray.astype(float, copy=False)
    # sigma: small smoothing helps stability
    sigma = 1.4 if blur else 0.3

    if _is_float01(gray):
        low_t, high_t = float(low), float(high)
        # If user passed 0..255 inadvertently on float input, normalize:
        if high_t > 1.0 or low_t > 1.0:
            low_t, high_t = low_t / 255.0, high_t / 255.0
    else:
        # treat thresholds as 8-bit values
        low_t, high_t = low / 255.0, high / 255.0

    e = feature.canny(img, sigma=sigma, low_threshold=low_t, high_threshold=high_t)
    if as_uint8:
        return (e.astype(np.uint8) * 255)
    return e  # bool

def sobel_gradients(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the Sobel gradients and magnitude of a grayscale image.

    This is a convenience wrapper around `skimage.filters.sobel_h` and `sobel_v`.

    Args:
        gray: The input 2D grayscale numpy array.

    Returns:
        A tuple containing:
        - gx (np.ndarray): The horizontal gradient (float).
        - gy (np.ndarray): The vertical gradient (float).
        - magnitude (np.ndarray): The gradient magnitude (float).
    """
    g = gray.astype(float, copy=False)
    gx = filters.sobel_h(g)
    gy = filters.sobel_v(g)
    mag = np.hypot(gx, gy)
    return gx, gy, mag

def radial_gradient_mask(
    edges: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    center_xy: Tuple[float, float],
    *,
    cos_thresh: float = 0.6,
    rmin_frac: float = 0.12,
    rmax_frac: float = 0.95,
    return_uint8: bool = False,
) -> np.ndarray:
    """Filters an edge mask to keep only pixels with a radial gradient.

    This function is highly effective at removing spurious edges that are not part of
    concentric circles or ellipses. It works by calculating the cosine similarity
    between the gradient vector at each edge pixel and the vector from the center
    to that pixel. Only pixels where these two vectors are closely aligned (i.e.,
    the gradient is pointing towards or away from the center) are kept.

    Args:
        edges: A binary edge mask (boolean or integer type).
        gx: The horizontal gradient of the original image.
        gy: The vertical gradient of the original image.
        center_xy: The (x, y) coordinates of the center point.
        cos_thresh: The cosine similarity threshold. A higher value is stricter,
            keeping only more perfectly radial gradients.
        rmin_frac: The inner radius of a radial band-pass filter, as a fraction
            of the image's half-minimum dimension.
        rmax_frac: The outer radius of the radial band-pass filter.
        return_uint8: If True, the output boolean mask is converted to a uint8 image
            with values 0 and 255.

    Returns:
        A new binary mask containing only the radial edge pixels.
    """
    if edges.dtype != bool:
        e = edges.astype(bool)
    else:
        e = edges

    ys, xs = np.nonzero(e)
    if ys.size == 0:
        return (np.zeros_like(e, dtype=np.uint8) if return_uint8 else np.zeros_like(e, dtype=bool))

    cx, cy = center_xy  # x (col), y (row)

    # unit gradient vectors at edge pixels
    mags = np.hypot(gx[ys, xs], gy[ys, xs])
    mags = np.maximum(mags, 1e-12)
    ux, uy = gx[ys, xs] / mags, gy[ys, xs] / mags

    # unit center->pixel vectors
    dx, dy = xs - cx, ys - cy
    r = np.hypot(dx, dy)
    r = np.maximum(r, 1e-12)
    vx, vy = dx / r, dy / r

    # cosine similarity (abs → accept inward or outward)
    cosang = np.abs(ux * vx + uy * vy)

    h, w = e.shape[:2]
    half_min = 0.5 * min(h, w)
    keep = (cosang > cos_thresh) & (r > rmin_frac * half_min) & (r < rmax_frac * half_min)

    mask = np.zeros_like(e, dtype=bool)
    mask[ys[keep], xs[keep]] = True
    if return_uint8:
        return (mask.astype(np.uint8) * 255)
    return mask
