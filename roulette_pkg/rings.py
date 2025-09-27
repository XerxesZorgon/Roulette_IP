import numpy as np
from scipy.signal import find_peaks, savgol_filter
from typing import Tuple, Literal

def find_rings_from_polar_projection(
    polar_img: np.ndarray,
    r_range: Tuple[float, float],
    *,
    mapping: Literal["linear", "log"] = "linear",
    prominence: float = 0.08,
    width: float | int = 5,
    distance: int | None = None,
    smooth_window: int | None = 31,
    smooth_poly: int = 3,
    return_indices: bool = False,
):
    """Detects concentric rings by analyzing the projection of a polar-transformed image.

    This method works by first "unwrapping" the image into a polar coordinate system.
    It then sums the pixel intensities along the angle axis to create a 1D profile
    as a function of radius. The peaks in this profile correspond to the radii of
    bright concentric rings in the original image.

    Args:
        polar_img: The polar-transformed image, where rows correspond to radius and
            columns correspond to angle.
        r_range: A tuple (min_r, max_r) specifying the minimum and maximum radii
            (in pixels) used to generate the polar image.
        mapping: The scaling used to map radius to the rows of the polar image.
            Can be "linear" or "log". This is crucial for correctly converting
            peak indices back to pixel radii.
        prominence: The required prominence of the peaks in the radial profile.
            See `scipy.signal.find_peaks`.
        width: The required width of the peaks.
        distance: The minimum required horizontal distance between neighboring peaks.
        smooth_window: The window size for an optional Savitzky-Golay filter applied
            to the profile before peak finding. Must be an odd integer. Set to None
            to disable smoothing.
        smooth_poly: The polynomial order for the Savitzky-Golay filter.
        return_indices: If True, the function also returns the raw peak indices
            in the context of the 1D profile, which is useful for plotting.

    Returns:
        A tuple containing:
        - found_radii (np.ndarray): An array of the detected ring radii in pixels.
        - projection (np.ndarray): The 1D radial profile.
        - peaks (np.ndarray, optional): If `return_indices` is True, the indices of
          the peaks in the `projection` array.
    """
    # 1) Angle projection (sum over width → profile vs radius index)
    projection = np.sum(polar_img, axis=1).astype(float)

    # Normalize for threshold stability
    m = projection.max()
    if m > 0:
        projection /= m

    # Optional smoothing
    if smooth_window and smooth_window > 3 and smooth_window % 2 == 1 and projection.size >= smooth_window:
        projection = savgol_filter(projection, window_length=smooth_window, polyorder=smooth_poly)

    # 2) Peak picking
    peaks, _ = find_peaks(projection, prominence=prominence, width=width, distance=distance)

    # 3) Map indices → radii in original image pixels
    min_r, max_r = map(float, r_range)
    H = polar_img.shape[0]
    y = peaks.astype(float)

    if mapping == "log":
        log_min, log_max = np.log(min_r), np.log(max_r)
        found_radii = np.exp(log_min + (y / max(1, H - 1)) * (log_max - log_min))
    else:
        found_radii = min_r + (y / max(1, H - 1)) * (max_r - min_r)

    if return_indices:
        return found_radii, projection, peaks
    return found_radii, projection
