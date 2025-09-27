from skimage import io
import numpy as np
from pathlib import Path
from skimage.util import img_as_ubyte

def read_img(path: str) -> np.ndarray:
    """Reads an image from a file path into a numpy array.

    This is a simple wrapper around `skimage.io.imread` that ensures the path is
    handled correctly.

    Args:
        path: The path to the image file.

    Returns:
        The loaded image as a numpy array.

    Raises:
        FileNotFoundError: If the file does not exist at the specified path.
    """
    # skimage.io.imread raises FileNotFoundError automatically if the file doesn't exist.
    img = io.imread(str(Path(path)))
    return img

def save_img(path: str, img: np.ndarray) -> str:
    """Saves a numpy array as an image file.

    This function ensures that the target directory exists before saving. It also
    handles the conversion of float images (in the range [0,1]) to a saveable
    8-bit integer format (uint8) automatically.

    Args:
        path: The destination file path for the image.
        img: The image data as a numpy array.

    Returns:
        The absolute path to which the image was saved.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Ensure image is in a saveable format (uint8)
    io.imsave(str(p), img_as_ubyte(img))
    return str(p)
