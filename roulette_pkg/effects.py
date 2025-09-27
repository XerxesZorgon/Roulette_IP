import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

def quantize_image(
    image: np.ndarray,
    k: int = 5,
    *,
    spacing: str = "even",
    use_minibatch_over: int = 900_000,
    random_state: int = 42,
) -> np.ndarray:
    """Reduces the number of intensity levels in a grayscale image using K-Means clustering.

    This function, often called posterization, groups similar pixel intensities into `k`
    clusters. It can then map these clusters to either their calculated centroids or to
    evenly spaced intensity levels. The function is safe to use with both float ([0,1])
    and uint8 ([0,255]) images, preserving the original data type and range.

    For large images, it automatically switches to `MiniBatchKMeans` for better performance.

    Args:
        image: The input 2D grayscale numpy array.
        k: The number of intensity levels (clusters) for the output image.
        spacing: The method for assigning new intensity values.
            - "centroid": Use the brightness of the calculated K-Means cluster centers.
            - "even": Use `k` evenly spaced intensity levels across the full range.
        use_minibatch_over: The pixel count threshold above which `MiniBatchKMeans` is used
            instead of `KMeans` to speed up clustering.
        random_state: The seed for the K-Means random number generator to ensure
            reproducible results.

    Returns:
        A new numpy array of the same shape and dtype as the input, containing the
        quantized image.

    Raises:
        ValueError: If the input image is not a 2D grayscale array.
    """
    if image.ndim != 2:
        raise ValueError("Input image must be grayscale (2D).")

    H, W = image.shape
    pixels = image.reshape(-1, 1)

    # Choose scaler & output space based on dtype
    if np.issubdtype(image.dtype, np.floating):
        in_is_float = True
        # keep pixels as-is (assume [0,1]); clip to be safe
        pixels = np.clip(pixels, 0.0, 1.0)
        even_levels = np.linspace(0.0, 1.0, k)
        out_dtype = image.dtype
    else:
        in_is_float = False
        # cast to uint8 domain for stable clustering
        pixels = pixels.astype(np.uint8)
        even_levels = np.linspace(0, 255, k)
        out_dtype = np.uint8

    # Pick estimator
    n = H * W
    Est = MiniBatchKMeans if n > use_minibatch_over else KMeans
    kmeans = Est(n_clusters=k, random_state=random_state, n_init=10)
    kmeans.fit(pixels)

    labels = kmeans.labels_
    if spacing == "centroid":
        # sort centroids by brightness and map to those values
        centers = np.squeeze(kmeans.cluster_centers_)
        order = np.argsort(centers)
        rank = np.empty_like(order)
        rank[order] = np.arange(k)
        mapped = centers[rank[labels]]
    else:
        # evenly spaced levels
        centers = np.squeeze(kmeans.cluster_centers_)
        order = np.argsort(centers)
        rank = np.empty_like(order)
        rank[order] = np.arange(k)
        mapped = even_levels[rank[labels]]

    quant = mapped.reshape(H, W)

    # Final type/clip
    if in_is_float:
        quant = np.clip(quant, 0.0, 1.0).astype(out_dtype, copy=False)
    else:
        quant = np.clip(np.rint(quant), 0, 255).astype(out_dtype, copy=False)

    return quant
