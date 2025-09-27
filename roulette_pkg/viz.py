import numpy as np
from typing import List, Tuple, Optional, Dict, Iterable
from skimage import draw, morphology

# -------------------- helpers --------------------

def _ensure_rgb(img: np.ndarray) -> np.ndarray:
    """Return an RGB image (drop alpha if present, stack if grayscale)."""
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    if img.ndim == 3 and img.shape[-1] == 4:
        return img[..., :3]
    return img

def _to_float01(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Convert to float [0,1] for blending; remember original dtype/range."""
    if np.issubdtype(img.dtype, np.floating):
        # assume already 0..1 or close; clip to be safe
        return np.clip(img.astype(float, copy=False), 0.0, 1.0), True
    # uint8 / other integer -> scale to 0..1
    return (img.astype(float) / 255.0), False

def _from_float01(imgf: np.ndarray, was_float01: bool, like: np.ndarray) -> np.ndarray:
    """Convert float [0,1] back to the source dtype/range."""
    imgf = np.clip(imgf, 0.0, 1.0)
    if was_float01:
        # keep float image
        return imgf.astype(like.dtype, copy=False)
    # return to uint8
    return (imgf * 255.0 + 0.5).astype(np.uint8)

def _color_to_float01(color: Tuple[int, int, int] | Tuple[float, float, float]) -> np.ndarray:
    """Accept (0..255) ints or (0..1) floats; return float [0,1]."""
    c = np.asarray(color, dtype=float)
    if c.max() > 1.0:
        c = c / 255.0
    return np.clip(c, 0.0, 1.0)

def _alpha_paint(dstf: np.ndarray, rr: np.ndarray, cc: np.ndarray,
                 colf: np.ndarray, alpha: float, weights: Optional[np.ndarray] = None):
    """Alpha-blend color at (rr,cc). If weights given (0..1), modulate per-pixel alpha."""
    h, w, _ = dstf.shape
    ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    rr, cc = rr[ok], cc[ok]
    if rr.size == 0:
        return
    if weights is None:
        a = alpha
        dstf[rr, cc, :] = (1 - a) * dstf[rr, cc, :] + a * colf
    else:
        a = np.clip(weights[ok] * alpha, 0.0, 1.0)[:, None]
        dstf[rr, cc, :] = (1 - a) * dstf[rr, cc, :] + a * colf

# -------------------- public API --------------------

def overlay_edges(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    *,
    alpha: float = 0.8,
    thickness: int = 1,
) -> np.ndarray:
    """Overlays a binary edge mask onto an RGB image with alpha blending.

    This function provides a visually appealing way to highlight edges by drawing them
    with a specified color and transparency. It supports both integer and float images.

    Args:
        rgb: The source RGB image.
        mask: The binary edge mask (boolean or integer type).
        color: The (R, G, B) color for the overlay.
        alpha: The opacity of the overlay, from 0.0 (transparent) to 1.0 (opaque).
        thickness: The thickness of the drawn edges in pixels.

    Returns:
        A new RGB image with the edges overlaid.
    """
    o = _ensure_rgb(rgb)
    of, was_float = _to_float01(o)
    colf = _color_to_float01(color)

    m = mask.astype(bool)
    if thickness > 1:
        m = morphology.binary_dilation(m, morphology.disk(max(1, thickness // 2)))

    rr, cc = np.nonzero(m)
    _alpha_paint(of, rr, cc, colf, alpha)
    return _from_float01(of, was_float, o)

def overlay_circles(
    rgb: np.ndarray,
    circles: List[Dict],
    hub: Optional[Tuple[float, float]] = None,
    color: Tuple[int, int, int] = (0, 255, 0),
    *,
    alpha: float = 0.9,
    thickness: int = 1,
    antialias: bool = True,
    hub_color: Tuple[int, int, int] = (255, 0, 255),
    hub_radius: int = 6,
) -> np.ndarray:
    """Draws circles on an image with anti-aliasing and alpha blending.

    This function can draw multiple circles, each defined by a dictionary. It also
    supports drawing a central 'hub' marker.

    Args:
        rgb: The source RGB image.
        circles: A list of dictionaries, where each dict must contain 'cx', 'cy', and 'r'
            keys for the center coordinates and radius.
        hub: An optional (x, y) tuple to mark the center of the coordinate system.
        color: The (R, G, B) color for the circle outlines.
        alpha: The opacity of the drawn circles.
        thickness: The thickness of the circle outlines in pixels.
        antialias: If True, uses anti-aliased drawing for smoother-looking circles.
        hub_color: The color for the central hub marker.
        hub_radius: The radius of the hub marker in pixels.

    Returns:
        A new RGB image with the circles overlaid.
    """
    o = _ensure_rgb(rgb)
    of, was_float = _to_float01(o)
    colf = _color_to_float01(color)

    for c in circles:
        cx, cy, r = float(c["cx"]), float(c["cy"]), float(c["r"])
        if antialias and hasattr(draw, "circle_perimeter_aa"):
            rr, cc, val = draw.circle_perimeter_aa(int(round(cy)), int(round(cx)), int(round(r)))
            _alpha_paint(of, rr, cc, colf, alpha, weights=val / 255.0 if val.max() > 1 else val)
            # thickness by concentric offsets
            for t in range(1, max(1, thickness) ):
                rr, cc, val = draw.circle_perimeter_aa(int(round(cy)), int(round(cx)), int(round(max(1, r - t))))
                _alpha_paint(of, rr, cc, colf, alpha, weights=val / 255.0 if val.max() > 1 else val)
        else:
            for t in range(thickness):
                rr, cc = draw.circle_perimeter(int(round(cy)), int(round(cx)), max(1, int(round(r - t))))
                _alpha_paint(of, rr, cc, colf, alpha)

    if hub is not None:
        hx, hy = hub
        rr, cc = draw.disk((int(round(hy)), int(round(hx))), hub_radius)
        _alpha_paint(of, rr, cc, _color_to_float01(hub_color), 1.0)

    return _from_float01(of, was_float, o)

def overlay_ellipses(
    rgb: np.ndarray,
    ell: List[Dict],
    hub: Optional[Tuple[float, float]] = None,
    color: Tuple[int, int, int] = (0, 255, 0),
    *,
    alpha: float = 0.9,
    thickness: int = 1,
    hub_color: Tuple[int, int, int] = (255, 0, 255),
    hub_radius: int = 6,
) -> np.ndarray:
    """Draws ellipses on an image with alpha blending.

    Note: `skimage.draw` does not currently offer an anti-aliased ellipse function,
    so the outlines may appear more jagged than circles.

    Args:
        rgb: The source RGB image.
        ell: A list of dictionaries, where each dict must contain 'cx', 'cy', 'a' (major
            axis), 'b' (minor axis), and 'angle_deg' keys.
        hub: An optional (x, y) tuple to mark the center of the coordinate system.
        color: The (R, G, B) color for the ellipse outlines.
        alpha: The opacity of the drawn ellipses.
        thickness: The thickness of the ellipse outlines in pixels.
        hub_color: The color for the central hub marker.
        hub_radius: The radius of the hub marker in pixels.

    Returns:
        A new RGB image with the ellipses overlaid.
    """
    o = _ensure_rgb(rgb)
    of, was_float = _to_float01(o)
    colf = _color_to_float01(color)

    for E in ell:
        cx, cy = float(E["cx"]), float(E["cy"])
        a, b = float(E["a"]), float(E["b"])
        ang = np.deg2rad(float(E["angle_deg"]))
        for t in range(thickness):
            rr, cc = draw.ellipse_perimeter(
                int(round(cy)), int(round(cx)),
                max(1, int(round(b - t))),
                max(1, int(round(a - t))),
                orientation=ang
            )
            _alpha_paint(of, rr, cc, colf, alpha)

    if hub is not None:
        hx, hy = hub
        rr, cc = draw.disk((int(round(hy)), int(round(hx))), hub_radius)
        _alpha_paint(of, rr, cc, _color_to_float01(hub_color), 1.0)

    return _from_float01(of, was_float, o)

def overlay_diamonds(
    rgb: np.ndarray,
    diamonds: Iterable[Dict],
    *,
    color: Tuple[int, int, int] = (255, 200, 0),
    alpha: float = 0.9,
    thickness: int = 1,
) -> np.ndarray:
    """Draws rotated diamond shapes on an image, often used to represent deflectors.

    Args:
        rgb: The source RGB image.
        diamonds: An iterable of dictionaries, each defining a diamond with 'cx', 'cy',
            'tip_to_tip' (the length of the long axis), and 'angle_deg' keys.
        color: The (R, G, B) color for the diamond outlines.
        alpha: The opacity of the drawn diamonds.
        thickness: The thickness of the outlines in pixels.

    Returns:
        A new RGB image with the diamonds overlaid.
    """
    o = _ensure_rgb(rgb)
    of, was_float = _to_float01(o)
    colf = _color_to_float01(color)

    for d in diamonds:
        cx, cy = float(d["cx"]), float(d["cy"])
        L = float(d.get("tip_to_tip", 12.0))
        ang = np.deg2rad(float(d.get("angle_deg", 0.0)))
        # diamond corners relative to center (long axis along angle)
        a = L / 2.0
        b = max(1.0, L / 4.0)  # short axis ~ quarter (tweak if you have calib)
        # unrotated corners (x,y)
        P = np.array([[ a, 0.0], [0.0,  b], [-a, 0.0], [0.0, -b]], float)
        R = np.array([[np.cos(ang), -np.sin(ang)],[np.sin(ang), np.cos(ang)]])
        Q = P @ R.T + np.array([cx, cy])
        rr, cc = draw.polygon_perimeter(Q[:,1].round().astype(int), Q[:,0].round().astype(int), shape=of.shape[:2], clip=True)
        for t in range(max(1, thickness)):
            _alpha_paint(of, rr, cc, colf, alpha)
            # expand outline slightly for thickness
            rr = np.clip(rr + (t % 2), 0, of.shape[0]-1)
            cc = np.clip(cc + (t % 2), 0, of.shape[1]-1)

    return _from_float01(of, was_float, o)

def overlay_labels(
    rgb: np.ndarray,
    labels: np.ndarray,
    *,
    alpha: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Overlays a label image onto an RGB image using pseudo-random colors.

    This is a powerful visualization tool for debugging segmentation or connected
    components results. Each unique integer label in the `labels` array is assigned
    a distinct, random color.

    Args:
        rgb: The source RGB image.
        labels: A 2D integer array where each value represents a component label.
            Label 0 is treated as the background and is not colored.
        alpha: The opacity of the colored labels.
        seed: A seed for the random number generator to ensure consistent colors
            across different runs.

    Returns:
        A new RGB image with the pseudo-colored labels overlaid.
    """
    o = _ensure_rgb(rgb)
    of, was_float = _to_float01(o)

    labs = labels.astype(int, copy=False)
    n = labs.max()
    if n <= 0:
        return _from_float01(of, was_float, o)

    rng = np.random.default_rng(seed)
    lut = np.vstack([np.zeros(3), rng.random((n,3))])  # 0 + n colors in [0,1]
    colored = lut[np.clip(labs, 0, n)]
    mask = labs > 0

    rr, cc = np.nonzero(mask)
    # flat colors by label
    _alpha_paint(of, rr, cc, colored[rr, cc], alpha)
    return _from_float01(of, was_float, o)