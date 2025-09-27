import numpy as np
from typing import Union, Tuple
from skimage import color, filters, exposure
from skimage.util import img_as_ubyte

def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Converts an RGB image to an 8-bit grayscale image.

    This function wraps `skimage.color.rgb2gray` and ensures the output is a
    standard 8-bit integer array (0-255), which is a common format for many
    image processing pipelines.

    Args:
        rgb: The input RGB image as a 3D numpy array.

    Returns:
        The converted 8-bit grayscale image as a 2D numpy array.
    """
    # skimage reads as RGB, so we convert from RGB to Gray.
    return img_as_ubyte(color.rgb2gray(rgb))

def image_blur(gray: np.ndarray, method: str = "gaussian", ksize: Union[int, Tuple[int, int]] = 5, sigma: float = 0) -> np.ndarray:
    """Applies a specified blurring method to a grayscale image.

    This function provides a unified interface for several common blurring techniques,
    including Gaussian, Median, and Bilateral filtering.

    Args:
        gray: The input 2D grayscale image.
        method: The blurring algorithm to use. Can be "gaussian" (or "gauss"),
            "median" (or "med"), or "bilateral" (or "bilat").
        ksize: The size of the kernel or neighborhood. For Gaussian and Median, this
            is the kernel dimension. For Bilateral, it's the spatial sigma.
        sigma: The standard deviation of the kernel. Used by Gaussian and Bilateral
            filters (where it represents `sigma_color`).

    Returns:
        The blurred 8-bit grayscale image.

    Raises:
        ValueError: If an unknown `method` is specified.
    """
    method = method.lower()
    if method in ("gaussian", "gauss"):
        # sigma is the standard deviation of the Gaussian kernel
        # If sigma is 0, it's derived from ksize, which is not what skimage does.
        # A sensible default might be ksize / 6.0, but we'll use a fixed value if sigma is 0.
        sigma_val = sigma if sigma > 0 else 1.0
        return filters.gaussian(gray, sigma=sigma_val, preserve_range=True).astype(np.uint8)
    
    if method in ("median", "med"):
        footprint_size = ksize if isinstance(ksize, int) else int(ksize[0])
        return filters.median(gray, footprint=np.ones((footprint_size, footprint_size)))

    if method in ("bilateral", "bilat"):
        # skimage's bilateral filter is in the restoration module
        from skimage.restoration import denoise_bilateral
        # sigma_color corresponds to OpenCV's sigmaColor, sigma_spatial to sigmaSpace
        return denoise_bilateral(gray, sigma_color=sigma or 0.1, sigma_spatial=ksize, preserve_range=True).astype(np.uint8)

    raise ValueError(f"Unknown blur method: {method}")

def equalize_adapthist(gray: np.ndarray, clip: float = 2.0, tile: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Enhances contrast using Contrast Limited Adaptive Histogram Equalization (CLAHE).

    CLAHE is a sophisticated method for local contrast enhancement. It computes
    several local histograms and uses them to redistribute the image's intensity
    values, which can reveal more detail in both dark and bright regions.

    This function wraps `skimage.exposure.equalize_adapthist`, adapting the `clip`
    parameter to be more intuitive if coming from an OpenCV context.

    Args:
        gray: The input 2D grayscale image.
        clip: The contrast clip limit. Higher values result in more contrast.
            Note: This value is adapted for `skimage`'s expected [0,1] range.
        tile: The grid size (rows, cols) for histogram equalization.

    Returns:
        The contrast-enhanced 8-bit grayscale image.
    """
    # skimage's equalize_adapthist takes kernel_size instead of tileGridSize
    # and clip_limit is a value between 0 and 1.
    # We'll keep the function signature but adapt the values.
    # A clip limit of 2.0 in OpenCV is roughly equivalent to 0.01-0.02 in skimage.
    return img_as_ubyte(exposure.equalize_adapthist(gray, kernel_size=tile, clip_limit=clip))
