from typing import Tuple, Optional, Literal
import numpy as np
from skimage.transform import warp

def build_polar_coords(
    output_shape: Tuple[int, int],
    center: Tuple[float, float],
    radius: Tuple[float, float],
    *,
    scaling: Literal["linear","log"] = "linear",
    log_base: float = np.e,
):
    """Generates the coordinate map for a Cartesian-to-polar transformation.

    This function computes the source (x, y) coordinates in the Cartesian input image
    that correspond to each pixel in the desired polar output image. It is a helper
    for `warp_polar` and is not typically called directly.

    Args:
        output_shape: The (height, width) of the desired polar image.
        center: The (x, y) center of the polar transformation in the source image.
        radius: A tuple (min_r, max_r) specifying the radial range to unwrap.
        scaling: The radial scaling to use. "linear" creates evenly spaced radii.
            "log" creates logarithmically spaced radii, which gives more resolution
            to features closer to the center.
        log_base: The base of the logarithm to use if `scaling` is "log".

    Returns:
        A tuple containing:
        - coords (np.ndarray): A (2, H, W) array of source (row, col) coordinates.
        - r_coords (np.ndarray): A 1D array of the radial coordinate for each row.
        - angle (np.ndarray): A 1D array of the angular coordinate for each column.
    """
    h, w = output_shape
    min_r, max_r = radius
    angle = np.linspace(0.0, 2*np.pi, w, endpoint=False)
    if scaling == "log":
        if log_base == np.e:
            r_coords = np.exp(np.linspace(np.log(min_r), np.log(max_r), h))
        else:
            r_coords = log_base ** np.linspace(np.log(min_r)/np.log(log_base),
                                               np.log(max_r)/np.log(log_base), h)
    else:
        r_coords = np.linspace(min_r, max_r, h)
    ang_grid, r_grid = np.meshgrid(angle, r_coords)
    x = r_grid * np.cos(ang_grid) + center[0]
    y = r_grid * np.sin(ang_grid) + center[1]
    coords = np.array([y, x])  # (2, h, w), order=(row, col)
    return coords, r_coords, angle

def warp_polar(
    image: np.ndarray,
    center: Tuple[float, float],
    *,
    output_shape: Optional[Tuple[int, int]] = None,
    radius: Optional[Tuple[float, float]] = None,
    scaling: Literal["linear","log"] = "linear",
    log_base: float = np.e,
    mode: str = "constant",
    cval: float = 0.0,
):
    """Remaps an image from Cartesian to polar coordinates.

    This function "unwraps" a circular or ring-shaped region of an image into a
    rectangular, polar representation. The y-axis of the output image corresponds
    to the radius, and the x-axis corresponds to the angle.

    Args:
        image: The input image (2D or 3D).
        center: The (x, y) coordinates of the center for the polar transformation.
        output_shape: The desired (height, width) of the output polar image.
        radius: A tuple (min_r, max_r) specifying the start and end radii to unwrap.
        scaling: The radial scaling, either "linear" or "log".
        log_base: The base of the logarithm if `scaling` is "log".
        mode: The mode for handling pixels outside the input image boundaries.
            See `skimage.transform.warp`.
        cval: The value to use for pixels outside the boundaries if `mode` is "constant".

    Returns:
        A tuple containing:
        - warped (np.ndarray): The float-type polar-transformed image.
        - r_coords (np.ndarray): The radius (in pixels) corresponding to each row.
        - angle (np.ndarray): The angle (in radians) corresponding to each column.
    """
    H, W = image.shape[:2]
    if output_shape is None:
        output_shape = (H, W)
    if radius is None:
        radius = (1.0, 0.5 * min(H, W))

    coords, r_coords, angle = build_polar_coords(output_shape, center, radius, scaling=scaling, log_base=log_base)
    warped = warp(image, coords, output_shape=output_shape, mode=mode, cval=cval, preserve_range=True)
    return warped.astype(float, copy=False), r_coords, angle
